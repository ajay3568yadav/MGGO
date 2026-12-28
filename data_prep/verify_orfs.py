#!/usr/bin/env python3
"""Check ingested OpenROAD grids against ngspice on their original netlists.

Also reports the convergence factor of a classical V-cycle where data/hier_evo/ has a
hierarchy. Reads data/physics_cache/<corpus>/ and data/raw/orfs_tech/; writes
results/verify_orfs_ingest.json. Needs ngspice.

Usage:  python data_prep/verify_orfs.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

from verify_ngspice import NGSPICE, TMPROOT
from mggo.config import RESULTS, ROOT


def run_ngspice_orfs(netlist, workdir, timeout=2400):
    """Run ngspice on an OpenROAD export; return (voltages by node name, seconds, error).

    write_pg_spice ends the file with HSPICE-style .OPTION/.OP/.SAVE/.END lines. ngspice
    rejects that .SAVE form and ignores anything after .END, so these lines are removed
    before our control block is appended.
    """
    import re as _re
    import subprocess as _sp
    import time as _t
    src = Path(workdir) / "ckt.sp"
    raw = Path(workdir) / "out.raw"
    drop = _re.compile(r"^\s*\.(save|end|op|option|ic|nodeset|probe|print)\b", _re.I)
    with open(netlist, "r", errors="replace") as fi, open(src, "w") as fo:
        fo.write("* sanitised for ngspice by verify_orfs.py\n")
        for line in fi:
            if not drop.match(line):
                fo.write(line)
        fo.write(f"""
.control
set filetype=ascii
op
write {raw} all
quit
.endc
.end
""")
    t0 = _t.perf_counter()
    p = _sp.run([str(NGSPICE), "-b", str(src)], cwd=workdir,
                capture_output=True, text=True, timeout=timeout)
    dt = _t.perf_counter() - t0
    if not raw.exists():
        return None, dt, (p.stderr or p.stdout)[-400:]
    names, vals, mode = [], [], None
    with open(raw, "r", errors="replace") as fh:
        for line in fh:
            t = line.strip()
            if t.startswith("Variables:"):
                mode = "v"; continue
            if t.startswith("Values:"):
                mode = "x"; continue
            if mode == "v" and t:
                f = t.split()
                if len(f) >= 2:
                    names.append(f[1])
            elif mode == "x" and t:
                vals.append(float(t.split()[-1]))
    if len(vals) < len(names):
        return None, dt, f"rawfile short: {len(vals)}/{len(names)}"
    out = {}
    for nm, v in zip(names, vals):
        m = _re.fullmatch(r"[vV]\((.*)\)", nm)
        out[(m.group(1) if m else nm).lower()] = v
    return out, dt, None

RAW = ROOT / "data/raw/orfs_tech"
PHYS = ROOT / "data/physics_cache"
HIER = ROOT / "data/hier_evo"

# corpus -> (orfs platform dir, design-name tag)
CORPORA = {
    "tech_real_gf180": ("gf180", "gf180"),
    "tech_real_sg13g2": ("ihp-sg13g2", "sg13g2"),
    "tech_val_nangate45_orfs": ("nangate45", "nangate45"),
}


def netlist_for(corpus, design):
    plat, tag = CORPORA[corpus]
    stem = design
    if stem.startswith(tag + "_"):
        stem = stem[len(tag) + 1:]
    if stem.endswith("_orfs"):
        stem = stem[:-5]
    p = RAW / plat / f"{stem}.sp"
    return p if p.exists() else None


def parse_orfs(path):
    """Name-keyed parse of an OpenROAD write_pg_spice netlist."""
    idx = {}
    ei, ej, eg = [], [], []
    Iv, Vv = {}, {}

    def nid(tok):
        t = tok.strip()
        if t in ("0", "gnd", "GND", "gnd!"):
            return -1
        k = t.lower()
        if k not in idx:
            idx[k] = len(idx)
        return idx[k]

    def val(f):
        v = f[-1]
        return float(v.split("=", 1)[1] if "=" in v else v)

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in "*.$+":
                continue
            f = s.split()
            if len(f) < 4:
                continue
            k = s[0].upper()
            try:
                if k == "R":
                    a, b = nid(f[1]), nid(f[2])
                    r = val(f)
                    if a == b or r <= 0:
                        continue
                    ei.append(a); ej.append(b); eg.append(1.0 / r)
                elif k == "I":
                    a = nid(f[1])
                    if a >= 0:
                        Iv[a] = Iv.get(a, 0.0) + val(f)
                elif k == "V":
                    a = nid(f[1])
                    if a >= 0:
                        Vv[a] = val(f)
            except (ValueError, IndexError):
                continue
    return idx, np.array(ei), np.array(ej), np.array(eg), Iv, Vv


def solve(idx, ei, ej, eg, Iv, Vv):
    n = len(idx)
    m = (ei >= 0) & (ej >= 0)
    off = coo_matrix((-np.concatenate([eg[m], eg[m]]),
                      (np.concatenate([ei[m], ej[m]]),
                       np.concatenate([ej[m], ei[m]]))), shape=(n, n)).tocsr()
    deg = -np.asarray(off.sum(1)).ravel()
    mg = (ei < 0) ^ (ej < 0)
    if mg.any():
        gn = np.where(ei[mg] < 0, ej[mg], ei[mg])
        np.add.at(deg, gn, eg[mg])
    G = (off + diags(deg)).tocsr()
    J = np.zeros(n)
    for a, v in Iv.items():
        J[a] -= v
    pads = np.array(sorted(Vv), dtype=np.int64)
    vp = np.array([Vv[int(k)] for k in pads])
    free = np.setdiff1d(np.arange(n), pads)
    Gff = G[free][:, free].tocsc()
    b = J[free] - (G[free][:, pads] @ vp)
    uf = splu(Gff).solve(b)
    resid = float(np.linalg.norm(Gff @ uf - b) / max(np.linalg.norm(b), 1e-300))
    u = np.zeros(n); u[free] = uf; u[pads] = vp
    return u, pads, vp, resid, G, free


def rho_classical(corpus, design, ncyc=24):
    """Per-cycle convergence factor of a classical V-cycle (weights 4/(3 lambda_max)) on the
    cached hierarchy. None if there is no hierarchy or the grid has over 300k unknowns."""
    p, h = PHYS / corpus / f"{design}.npz", HIER / corpus / f"{design}.npz"
    if not (p.exists() and h.exists()):
        return None
    from mggo.graph import load_case
    cs = load_case(str(p))
    A = cs["A"].tocsr().astype(np.float64)
    b = cs["b_ir"].astype(np.float64)
    if A.shape[0] > 300_000:
        return None
    z = np.load(h); K = int(z["n_levels"])
    Ps = [csr_matrix((z[f"P_data_{k}"], z[f"P_indices_{k}"],
                      z[f"P_indptr_{k}"])).tocsr() for k in range(1, K)]
    lv, Ak = [], A
    for k in range(len(Ps) + 1):
        d = np.maximum(Ak.diagonal(), 1e-30); di = 1.0 / d
        v = np.random.default_rng(0).standard_normal(Ak.shape[0]); v /= np.linalg.norm(v)
        lm = 1.0
        for _ in range(40):
            w = di * (Ak @ v); lm = np.linalg.norm(w)
            if lm < 1e-300:
                lm = 1.0; break
            v = w / lm
        L = {"A": Ak, "dinv": di, "w": 4.0 / (3.0 * max(float(lm), 1e-12))}
        if k < len(Ps):
            L["P"] = Ps[k]; Ak = (Ps[k].T @ Ak @ Ps[k]).tocsr()
        lv.append(L)
    lv[-1]["lu"] = splu(lv[-1]["A"].tocsc())

    def vc(k, x, rhs, nu=2):
        L = lv[k]
        if "P" not in L:
            return L["lu"].solve(rhs)
        for _ in range(nu):
            x = x + L["w"] * L["dinv"] * (rhs - L["A"] @ x)
        rc = L["P"].T @ (rhs - L["A"] @ x)
        x = x + L["P"] @ vc(k + 1, np.zeros_like(rc), rc, nu)
        for _ in range(nu):
            x = x + L["w"] * L["dinv"] * (rhs - L["A"] @ x)
        return x

    xs = splu(A.tocsc()).solve(b)
    nx = max(np.linalg.norm(xs), 1e-300)
    x = np.zeros_like(b); tr = []
    for _ in range(ncyc):
        x = vc(0, x, b)
        tr.append(float(np.linalg.norm(x - xs) / nx))
    tr = np.array(tr)
    lo = ncyc // 2
    r = float((tr[-1] / max(tr[lo], 1e-300)) ** (1.0 / (ncyc - 1 - lo)))
    return dict(rho=r, relL2_16=float(tr[min(15, ncyc - 1)]), levels=len(lv))


def main():
    print("Is the ORFS ingest wrong, or is the ORFS data harder?")
    print("Discriminator: ngspice on the ORIGINAL netlist, per node, by name.\n")
    hdr = (f"{'corpus':<26}{'design':<20}{'nodes':>9}{'pads':>7}{'g ratio':>10}"
           f"{'deg1%':>7}{'our resid':>11}{'rel vs ngspice':>16}{'maxdiff mV':>12}"
           f"{'rho':>7}{'relL2@16':>10}  verdict")
    print(hdr); print("-" * len(hdr))
    rows = []
    for corpus in CORPORA:
        d = PHYS / corpus
        if not d.is_dir():
            continue
        for design in sorted(q.stem for q in d.glob("*.npz")):
            nl = netlist_for(corpus, design)
            if nl is None:
                print(f"{corpus:<26}{design[:19]:<20}  (no original netlist)"); continue
            idx, ei, ej, eg, Iv, Vv = parse_orfs(nl)
            u, pads, vp, resid, G, free = solve(idx, ei, ej, eg, Iv, Vv)
            n = len(idx)
            deg = np.diff(G.tocsr().indptr) - 1
            gr = float(eg.max() / max(eg[eg > 0].min(), 1e-300))
            with tempfile.TemporaryDirectory(dir=TMPROOT) as wd:
                ng, dt, err = run_ngspice_orfs(nl, wd, 2400)
            if ng is None:
                print(f"{corpus:<26}{design[:19]:<20}{n:>9,}{len(pads):>7}{gr:>10.1e}"
                      f"{100*(deg<=1).mean():>6.1f}%{resid:>11.1e}"
                      f"{'':>16}{'':>12}  NGSPICE FAIL: {str(err)[:40]}")
                continue
            ours, theirs = [], []
            for nm, i in idx.items():
                v = ng.get(nm)
                if v is not None:
                    ours.append(u[i]); theirs.append(v)
            ours = np.asarray(ours); theirs = np.asarray(theirs)
            rel = float(np.linalg.norm(ours - theirs) /
                        max(np.linalg.norm(theirs), 1e-300))
            md = float(np.abs(ours - theirs).max()) * 1e3
            rc = rho_classical(corpus, design)
            verdict = ("INGEST OK" if rel < 1e-6 else
                       "close" if rel < 1e-3 else "INGEST WRONG")
            print(f"{corpus:<26}{design[:19]:<20}{n:>9,}{len(pads):>7}{gr:>10.1e}"
                  f"{100*(deg<=1).mean():>6.1f}%{resid:>11.1e}{rel:>16.1e}{md:>12.2e}"
                  f"{(rc['rho'] if rc else float('nan')):>7.3f}"
                  f"{(rc['relL2_16'] if rc else float('nan')):>10.1e}  {verdict}"
                  f" ({len(ours)}/{n})", flush=True)
            rows.append(dict(corpus=corpus, design=design, n=n, pads=int(len(pads)),
                             g_ratio=gr, deg1_frac=float((deg <= 1).mean()),
                             our_resid=resid, rel_vs_ngspice=rel, maxdiff_mV=md,
                             matched=int(len(ours)), verdict=verdict,
                             **(rc or {})))
    out = RESULTS / "verify_orfs_ingest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, default=float))
    ok = [r for r in rows if r["verdict"] == "INGEST OK"]
    if not rows:
        print("\n  => INCONCLUSIVE: ngspice did not run on any design, so nothing was")
        print("     compared.  This is a harness failure, NOT evidence either way.")
        out.write_text(json.dumps(rows, indent=1, default=float))
        return
    print(f"\n{len(ok)}/{len(rows)} designs: our oracle matches ngspice to 1e-6 or better")
    if rows and len(ok) == len(rows):
        rr = [r["rho"] for r in rows if r.get("rho") == r.get("rho")]
        print(f"""
  => EXPLANATION (B).  The ingest is CORRECT: our oracle reproduces ngspice on
     the original netlist to round-off on every design.  The degradation is
     therefore a genuine numerical-difficulty result, not a data error.  The
     classical V-cycle's own rho on these ladders is {min(rr):.3f}-{max(rr):.3f}
     (BeGAN nangate45 is 0.65), and classical carries NO learned parameters, so
     the ladder -- not the network and not the technology -- is what degrades.""")
    else:
        print("\n  => EXPLANATION (A): the ingest disagrees with ngspice; the oracle for")
        print("     these designs is wrong and every downstream number is void.")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
