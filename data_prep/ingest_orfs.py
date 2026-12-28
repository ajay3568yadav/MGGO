#!/usr/bin/env python3
"""Ingest OpenROAD power-grid exports (GF180MCU, IHP SG13G2; NanGate45 for validation).

Reads data/raw/orfs_tech/<platform>/*.sp (from orfs_flow.py) and results/orfs_flow.json if
present; writes data/physics_cache/<corpus>/<tag>_<design>_orfs.npz and
results/orfs_ingest.json.

Usage:  python data_prep/ingest_orfs.py --platforms gf180 ihp-sg13g2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from orfs_flow import PLATFORMS      # layer maps, single source
from mggo.config import RESULTS, ROOT

RAW = ROOT / "data/raw/orfs_tech"
PHYS = ROOT / "data/physics_cache"

# <prefix>Node_<layer>_<x>_<y>; prefix is Node/ITermNode/BPinNode
NODE_RE = re.compile(r"^[A-Za-z]*Node_([A-Za-z][A-Za-z0-9]*)_(-?\d+)_(-?\d+)$")

# platform -> corpus and file tag. NanGate45 only validates the pipeline and is kept apart
# from the BeGAN corpus tech_real_nangate45.
CORPUS = {
    "gf180": "tech_real_gf180",
    "ihp-sg13g2": "tech_real_sg13g2",
    "nangate45": "tech_val_nangate45_orfs",
}
NODE_TAG = {"gf180": "gf180", "ihp-sg13g2": "sg13g2",
            "nangate45": "nangate45"}


def parse(path: Path, layer_num: dict):
    """Return (case dict, diagnostics) with a dense 0-based node index."""
    idx, coords, layer = {}, [], []
    bad_names, bad_layers = set(), set()

    def nid(tok):
        if tok in idx:
            return idx[tok]
        m = NODE_RE.match(tok)
        if not m:
            bad_names.add(tok)
            return None
        lay = m.group(1)
        if lay not in layer_num:
            bad_layers.add(lay)
            return None
        idx[tok] = len(coords)
        coords.append((float(m.group(2)), float(m.group(3))))
        layer.append(layer_num[lay])
        return idx[tok]

    ei, ej, eg = [], [], []
    shorts = []
    Iv, Vv = {}, {}
    n_selfloop = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "*.$":
                continue
            f = line.split()
            k = line[0].upper()
            if k == "R" and len(f) >= 4:
                # value arrives as "R=1.0e-03"
                r = float(f[3].split("=")[-1])
                a, b = nid(f[1]), nid(f[2])
                if a is None or b is None:
                    continue
                if a == b:
                    n_selfloop += 1
                    continue
                if not (r > 0):
                    # R=0 is an ideal short: contract it, since dropping it would
                    # disconnect the grid
                    shorts.append((a, b))
                    continue
                ei.append(a)
                ej.append(b)
                eg.append(1.0 / r)
            elif k == "I" and len(f) >= 5:
                a = nid(f[1])                      # "I0 node 0 DC <amps>"
                if a is not None:
                    Iv[a] = Iv.get(a, 0.0) + float(f[4])
            elif k == "V" and len(f) >= 5:
                a = nid(f[1])                      # "V0 node 0 DC <volts>"
                if a is not None:
                    Vv[a] = float(f[4])

    N = len(coords)
    coords = np.asarray(coords, np.float64)
    layer = np.asarray(layer, np.int64)
    ei = np.asarray(ei, np.int64)
    ej = np.asarray(ej, np.int64)
    eg = np.asarray(eg, np.float64)
    J = np.zeros(N)
    for a, v in Iv.items():
        J[a] -= v                        # drawn current is negative
    n_merged = 0
    if shorts:
        rep = _contract(N, shorts)
        keep = np.unique(rep)
        dense = np.full(N, -1, np.int64)
        dense[keep] = np.arange(keep.size)
        new = dense[rep]
        n_merged = N - keep.size
        # a merged node takes the lowest metal layer among its members
        nlay = np.full(keep.size, np.iinfo(np.int64).max, np.int64)
        np.minimum.at(nlay, new, layer)
        ncoords = np.zeros((keep.size, 2))
        ncoords[new] = coords            # any member's position, deterministic
        nJ = np.zeros(keep.size)
        np.add.at(nJ, new, J)
        nVv = {}
        for a, v in Vv.items():
            nVv[int(new[a])] = v
        ei, ej, J, coords, layer, N = new[ei], new[ej], nJ, ncoords, nlay, keep.size
        Vv = nVv
        good = ei != ej                  # contraction can create self-loops
        ei, ej, eg = ei[good], ej[good], eg[good]

    pad_idx = np.array(sorted(Vv), dtype=np.int64)
    pad_v = np.array([Vv[int(k)] for k in pad_idx], dtype=np.float64)
    case = dict(N=np.int64(N), ei=ei, ej=ej, eg=eg, J=J,
                pad_idx=pad_idx, pad_v=pad_v,
                coords=coords, layer=layer)
    diag = dict(n_unparsed_names=len(bad_names),
                unknown_layers=sorted(bad_layers),
                n_selfloops=n_selfloop,
                n_zero_resistance_cards=len(shorts),
                n_nodes_merged_by_shorts=int(n_merged),
                n_current_nodes=len(Iv))
    return case, diag


def _contract(n: int, pairs) -> np.ndarray:
    """Union-find over ideal shorts; returns each node's representative."""
    parent = np.arange(n, dtype=np.int64)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:          # path compression
            parent[x], x = root, parent[x]
        return root

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def solve_peak(c):
    """Solve for the IR drop, eliminating pads as ingest_began.solve_peak does.

    Returns peak and mean drop (mV), the solve residual, A, u, the free-node set and the
    share of current on nodes that no pad reaches.
    """
    N = int(c["N"])
    ei, ej, eg = c["ei"], c["ej"], c["eg"]
    deg = (np.bincount(ei, weights=eg, minlength=N)
           + np.bincount(ej, weights=eg, minlength=N))
    G = coo_matrix((np.concatenate([-eg, -eg, deg]),
                    (np.concatenate([ei, ej, np.arange(N)]),
                     np.concatenate([ej, ei, np.arange(N)]))),
                   shape=(N, N)).tocsr()
    adj = coo_matrix((np.ones_like(eg), (ei, ej)), shape=(N, N))
    ncomp, comp = connected_components(adj, directed=False)
    grounded = np.zeros(comp.max() + 1, bool)
    grounded[comp[c["pad_idx"]]] = True
    is_pad = np.zeros(N, bool)
    is_pad[c["pad_idx"]] = True
    free = np.flatnonzero(grounded[comp] & ~is_pad & (deg > 0))
    A = G[free][:, free].tocsr()
    b = -c["J"][free]
    u = spsolve(A.tocsc(), b)
    resid = float(np.linalg.norm(A @ u - b) / max(np.linalg.norm(b), 1e-300))
    # current that lands on ungrounded (floating) parts of the graph -- should
    # be zero; if it is not, part of the design is not fed by any pad
    floating = np.flatnonzero(~grounded[comp])
    return dict(peak_mV=float(np.max(u)) * 1e3,
                mean_mV=float(np.mean(u)) * 1e3,
                n_free=int(free.size), n_comp=int(ncomp),
                resid=resid, A=A, u=u, free=free,
                n_floating_nodes=int(floating.size),
                floating_current_frac=float(
                    abs(c["J"][floating].sum()) / max(abs(c["J"].sum()), 1e-300)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-drop-frac", type=float, default=0.25,
                    help="reject a case whose peak drop exceeds this fraction of VDD")
    ap.add_argument("--max-floating-current", type=float, default=1e-9,
                    help="reject a case where more than this fraction of the"
                         " drawn current sits on nodes no pad can reach")
    ap.add_argument("--platforms", nargs="*", default=list(CORPUS))
    args = ap.parse_args()

    flow_log = RESULTS / "orfs_flow.json"
    flow = json.loads(flow_log.read_text()) if flow_log.exists() else {}

    manifest = {}
    print(f"{'node':<12}{'design':<14}{'free n':>9}{'edges':>9}{'VDD':>6}"
          f"{'layers':>20}{'peak mV':>10}{'drop/VDD':>9}{'PSM mV':>10}"
          f"{'d%':>7}  verdict")
    print("-" * 122)
    for plat in args.platforms:
        d = RAW / plat
        if not d.is_dir():
            continue
        layer_num = PLATFORMS[plat]["layer_num"]
        tag = NODE_TAG[plat]
        out = PHYS / CORPUS[plat]
        for p in sorted(d.glob("*.sp")):
            case, diag = parse(p, layer_num)
            if case["pad_idx"].size == 0:
                print(f"{tag:<12}{p.stem:<14}  no V card -> skip")
                continue
            vdd = float(np.median(case["pad_v"]))
            s = solve_peak(case)
            frac = s["peak_mV"] / (vdd * 1e3)
            lays = sorted(set(case["layer"].tolist()))

            # reject the case on any of three defects
            reasons = []
            if frac > args.max_drop_frac:
                reasons.append(f"peak drop is {frac*100:.0f}% of VDD")
            # current that reaches no pad is left out of the solve
            if s["floating_current_frac"] > args.max_floating_current:
                reasons.append(f"{s['floating_current_frac']:.1%} of current is"
                               f" on nodes no pad reaches")
            # a non-positive peak means the current signs came out backwards
            if s["peak_mV"] <= 0:
                reasons.append(f"peak drop {s['peak_mV']:.3g} mV is not positive")
            ok = not reasons

            # independent reference: OpenROAD's own PSM solve on this design
            psm = flow.get(f"{plat}/{p.stem}", {}).get("psm_worst_drop_mV")
            dev = (abs(s["peak_mV"] - psm) / psm * 100) if psm else float("nan")
            verdict = "OK" if ok else "REJECT " + "; ".join(reasons)
            if psm and dev > 2.0:
                verdict += f"  PSM MISMATCH {dev:.1f}%"
            if diag["unknown_layers"]:
                verdict += f"  unknown layers {diag['unknown_layers']}"
            if diag["n_unparsed_names"]:
                verdict += f"  ({diag['n_unparsed_names']} unparsed names)"
            if s["n_floating_nodes"]:
                verdict += (f"  {s['n_floating_nodes']} floating nodes"
                            f" ({s['floating_current_frac']:.1%} of current)")
            print(f"{tag:<12}{p.stem:<14}{s['n_free']:>9,}"
                  f"{case['ei'].size:>9,}{vdd:>6.2f}{str(lays):>20}"
                  f"{s['peak_mV']:>10.3f}{frac:>8.2%}"
                  f"{(psm if psm else float('nan')):>10.3f}{dev:>6.2f}%"
                  f"  {verdict}", flush=True)

            manifest[f"{plat}/{p.stem}"] = dict(
                node=tag, platform=plat, corpus=CORPUS[plat], vdd=vdd,
                layers=lays, n_nodes=int(case["N"]), n_free=s["n_free"],
                n_edges=int(case["ei"].size), n_components=s["n_comp"],
                peak_mV=s["peak_mV"], mean_mV=s["mean_mV"],
                drop_frac_of_vdd=frac, solve_residual=s["resid"],
                psm_worst_drop_mV=psm, psm_deviation_pct=dev,
                total_current_A=float(-case["J"].sum()),
                n_floating_nodes=s["n_floating_nodes"],
                floating_current_frac=s["floating_current_frac"],
                accepted=bool(ok), reject_reasons=reasons, **diag)
            if ok:
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out / f"{tag}_{p.stem}_orfs.npz",
                    N=case["N"], ei=case["ei"].astype(np.int32),
                    ej=case["ej"].astype(np.int32),
                    eg=case["eg"].astype(np.float32),
                    J=case["J"].astype(np.float32),
                    pad_idx=case["pad_idx"].astype(np.int32),
                    pad_v=case["pad_v"].astype(np.float32),
                    coords=case["coords"].astype(np.float32),
                    layer=case["layer"].astype(np.int8))

    j = RESULTS / "orfs_ingest.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text(json.dumps(manifest, indent=1))
    acc = sum(1 for v in manifest.values() if v["accepted"])
    print(f"\naccepted {acc}/{len(manifest)}")
    for plat in args.platforms:
        vs = [v for v in manifest.values()
              if v["platform"] == plat and v["accepted"]]
        if vs:
            print(f"  {NODE_TAG[plat]:<10} {len(vs)} cases  VDD {vs[0]['vdd']} V"
                  f"  layers {vs[0]['layers']}"
                  f"  peak {min(v['peak_mV'] for v in vs):.2f}-"
                  f"{max(v['peak_mV'] for v in vs):.2f} mV"
                  f"  -> data/physics_cache/{CORPUS[plat]}/")
    print(f"\n-> {j}")


if __name__ == "__main__":
    main()
