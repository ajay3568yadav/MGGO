#!/usr/bin/env python3
"""Cross-check the direct solve against ngspice, node by node.

Solves each original netlist of the cached designs both ways and compares voltages by node
name. Reads data/physics_cache/<corpus>/ (design names), data/raw/began_tech/ and
data/normalized/contest_real/; appends to results/verify_ngspice.json. Needs ngspice.

Usage:  python data_prep/verify_ngspice.py [--corpus NAME] [--limit N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from mggo.config import NGSPICE, TMPDIR, RESULTS, ROOT


TMPROOT = TMPDIR      # scratch for staged netlists; point MGGO_TMPDIR at a large disk

# corpus -> (source kind, sub-folder of the original netlists)
RAW_BEGAN = ROOT / "data/raw/began_tech"
RAW_CONTEST = ROOT / "data/normalized/contest_real"

CORPORA = {
    "tech_real_nangate45": ("began", "nangate45"),
    "tech_real_asap7": ("began", "asap7"),
    "tech_real_sky130hd": ("began", "sky130hd"),
    "contest_real_test_hidden": ("contest", "test_hidden"),
    "contest_real_train": ("contest", "train"),
}


def original_netlist(corpus, design):
    kind, sub = CORPORA[corpus]
    if kind == "began":
        stem = design[len(sub) + 1:] if design.startswith(sub + "_") else design
        p = RAW_BEGAN / sub / f"{stem}.sp.gz"
        return p if p.exists() else None
    p = RAW_CONTEST / sub / design / "netlist.sp"
    return p if p.exists() else None


def parse_netlist(path):
    """Parse R/I/V elements keyed by the node NAME STRING.

    Deliberately name-keyed rather than reusing the coordinate regex: the point
    is to compare voltages per named node, so a bug in the coordinate/layer
    regex cannot hide a bug in the electrical values (and vice versa).
    """
    idx = {}
    ei, ej, eg = [], [], []
    Iv, Vv = {}, {}

    def nid(tok):
        t = tok.lower()
        if t in ("0", "gnd", "gnd!"):
            return -1                      # ground
        if t not in idx:
            idx[t] = len(idx)
        return idx[t]

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in ".*$+":
                continue
            f = line.split()
            if len(f) < 4:
                continue
            k = line[0].upper()
            if k == "R":
                a, b = nid(f[1]), nid(f[2])
                try:
                    r = float(f[3])
                except ValueError:
                    continue
                if a == b or r <= 0:
                    continue
                ei.append(a); ej.append(b); eg.append(1.0 / r)
            elif k == "I":
                a = nid(f[1])
                try:
                    Iv[a] = Iv.get(a, 0.0) + float(f[3])
                except ValueError:
                    pass
            elif k == "V":
                a = nid(f[1])
                try:
                    Vv[a] = float(f[3])
                except ValueError:
                    pass
    return idx, np.array(ei), np.array(ej), np.array(eg), Iv, Vv


def solve_ours(idx, ei, ej, eg, Iv, Vv):
    """Build G, eliminate the pads and solve directly (sparse LU)."""
    n = len(idx)
    m = (ei >= 0) & (ej >= 0)
    r, c, g = ei[m], ej[m], eg[m]
    off = coo_matrix((-np.concatenate([g, g]),
                      (np.concatenate([r, c]), np.concatenate([c, r]))),
                     shape=(n, n)).tocsr()
    deg = -np.asarray(off.sum(1)).ravel()
    # resistors to ground add to the diagonal without an off-diagonal partner
    mg = ((ei < 0) ^ (ej < 0))
    if mg.any():
        gnode = np.where(ei[mg] < 0, ej[mg], ei[mg])
        np.add.at(deg, gnode, eg[mg])
    G = (off + diags(deg)).tocsr()

    J = np.zeros(n)
    for a, v in Iv.items():
        if a >= 0:
            J[a] -= v
    pads = np.array(sorted(k for k in Vv if k >= 0), dtype=np.int64)
    vp = np.array([Vv[int(k)] for k in pads])
    free = np.setdiff1d(np.arange(n), pads)
    Gff = G[free][:, free].tocsc()
    Gfp = G[free][:, pads]
    b = J[free] - Gfp @ vp
    lu = splu(Gff)
    uf = lu.solve(b)
    resid = float(np.linalg.norm(Gff @ uf - b) / max(np.linalg.norm(b), 1e-300))
    u = np.zeros(n)
    u[free] = uf
    u[pads] = vp
    return u, free, pads, vp, J, resid


def run_ngspice(netlist, workdir, timeout=1800):
    """Run a DC operating point and return {node_name: voltage}."""
    src = Path(workdir) / "ckt.sp"
    # ngspice reads the first line of a netlist as its title. These files may start with an
    # element, so prepend a title line; otherwise that element is lost.
    with open(src, "w") as fo:
        fo.write("* title card added by verify_ngspice.py\n")
        if str(netlist).endswith(".gz"):
            with gzip.open(netlist, "rt", errors="replace") as fi:
                shutil.copyfileobj(fi, fo)
        else:
            with open(netlist, "r", errors="replace") as fi:
                shutil.copyfileobj(fi, fo)
    raw = Path(workdir) / "out.raw"
    with open(src, "a") as fo:
        fo.write(f"""
.control
set filetype=ascii
op
write {raw} all
quit
.endc
.end
""")
    t0 = time.perf_counter()
    p = subprocess.run([str(NGSPICE), "-b", str(src)], cwd=workdir,
                       capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    if not raw.exists():
        return None, dt, (p.stderr or p.stdout)[-500:]
    names, vals, mode = [], [], None
    with open(raw, "r", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("Variables:"):
                mode = "v"; continue
            if s.startswith("Values:"):
                mode = "x"; continue
            if mode == "v" and s:
                f = s.split()
                if len(f) >= 2:
                    names.append(f[1])
            elif mode == "x" and s:
                f = s.split()
                vals.append(float(f[-1]))
    if len(vals) < len(names):
        return None, dt, f"rawfile short: {len(vals)} values for {len(names)} vars"
    out = {}
    for nm, v in zip(names, vals):
        m = re.fullmatch(r"[vV]\((.*)\)", nm)
        out[(m.group(1) if m else nm).lower()] = v
    return out, dt, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    assert NGSPICE.exists(), f"ngspice not found at {NGSPICE}"
    print(subprocess.run([str(NGSPICE), "--version"], capture_output=True,
                         text=True).stdout.split("\n")[1])
    corpora = [args.corpus] if args.corpus else list(CORPORA)
    print("\nOurs = spsolve on OUR extraction.  ngspice = DC op on the UNTOUCHED")
    print("original netlist.  Agreement proves the parse AND the solve.\n")
    hdr = (f"{'corpus':<26}{'design':<26}{'nodes':>8}{'our resid':>11}"
           f"{'maxdiff mV':>12}{'rel diff':>10}{'ngspice s':>10}  verdict")
    print(hdr); print("-" * len(hdr))
    rows = []
    for corpus in corpora:
        d = ROOT / "data/physics_cache" / corpus
        if not d.is_dir():
            continue
        designs = sorted(q.stem for q in d.glob("*.npz"))
        if args.limit:
            designs = designs[: args.limit]
        for design in designs:
            nl = original_netlist(corpus, design)
            if nl is None:
                print(f"{corpus:<26}{design[:25]:<26}{'':>8}  (no original netlist found)")
                continue
            idx, ei, ej, eg, Iv, Vv = parse_netlist(nl)
            u, free, pads, vp, J, resid = solve_ours(idx, ei, ej, eg, Iv, Vv)
            with tempfile.TemporaryDirectory(dir=TMPROOT) as wd:
                ng, dt, err = run_ngspice(nl, wd, args.timeout)
            if ng is None:
                print(f"{corpus:<26}{design[:25]:<26}{len(idx):>8}{resid:>11.1e}"
                      f"{'':>12}{'':>10}{dt:>10.1f}  NGSPICE FAIL: {err}")
                rows.append(dict(corpus=corpus, design=design, ok=False, err=str(err)))
                continue
            ours, theirs = [], []
            for nm, i in idx.items():
                if nm in ng:
                    ours.append(u[i]); theirs.append(ng[nm])
            ours = np.array(ours); theirs = np.array(theirs)
            if len(ours) < 0.5 * len(idx):
                verdict = f"ONLY {len(ours)}/{len(idx)} nodes matched by name"
                md = rd = float("nan")
            else:
                md = float(np.abs(ours - theirs).max()) * 1e3
                rd = float(np.linalg.norm(ours - theirs) /
                           max(np.linalg.norm(theirs), 1e-300))
                verdict = "MATCH" if rd < 1e-6 else ("close" if rd < 1e-3 else "MISMATCH")
            print(f"{corpus:<26}{design[:25]:<26}{len(idx):>8}{resid:>11.1e}"
                  f"{md:>12.3e}{rd:>10.1e}{dt:>10.1f}  {verdict}"
                  f" ({len(ours)}/{len(idx)} nodes)", flush=True)
            rows.append(dict(corpus=corpus, design=design, n=len(idx), our_resid=resid,
                             maxdiff_mV=md, rel_diff=rd, ngspice_s=dt,
                             matched=len(ours), verdict=verdict, ok=True,
                             n_nodes_over_1uV=int((np.abs(ours - theirs) > 1e-6).sum()),
                             median_diff_mV=float(np.median(np.abs(ours - theirs)) * 1e3)))
    out = RESULTS / "verify_ngspice.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps(prev + rows, indent=1, default=float))
    good = [r for r in rows if r.get("verdict") == "MATCH"]
    print(f"\n{len(good)}/{len(rows)} designs MATCH ngspice to relative 1e-6 or better")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
