#!/usr/bin/env python3
"""Ingest the BeGAN NanGate45, ASAP7 and SkyWater130HD grids.

Reads data/raw/began_tech/<node>/*.sp.gz; writes accepted cases to
data/physics_cache/<out-prefix>_<node>/ and a summary to results/began_ingest.json. A case
is rejected if its peak drop exceeds --max-drop-frac of VDD.

Usage:  python data_prep/ingest_began.py --max-drop-frac 0.25 --out-prefix tech_real
"""
from __future__ import annotations

import argparse
import gzip
import json
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from mggo.config import RESULTS, ROOT

RAW = ROOT / "data/raw/began_tech"
PHYS = ROOT / "data/physics_cache"

# layer token is the SECOND field of the node name and may be m1 / M2 / met1
NODE_RE = re.compile(r"^n\d+_(?:m|M|met|MET)(\d+)_(-?\d+)_(-?\d+)$")

VDD_EXPECT = {"asap7": 0.7, "nangate45": 1.1, "sky130hd": 1.8}


def parse(path):
    """Return (edges, currents, pads, coords, layer) with a dense node index."""
    idx, coords, layer = {}, [], []
    bad_names = set()

    def nid(tok):
        if tok in idx:
            return idx[tok]
        m = NODE_RE.match(tok)
        if not m:
            bad_names.add(tok)
            return None
        lay, x, y = int(m.group(1)), float(m.group(2)), float(m.group(3))
        idx[tok] = len(coords)
        coords.append((x, y))
        layer.append(lay)
        return idx[tok]

    ei, ej, eg = [], [], []
    Iv, Vv = {}, {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in ".*$":
                continue
            f = line.split()
            k = line[0].upper()
            if k == "R" and len(f) >= 4:
                a, b = nid(f[1]), nid(f[2])
                r = float(f[3])
                if a is None or b is None or a == b or r <= 0:
                    continue
                ei.append(a); ej.append(b); eg.append(1.0 / r)
            elif k == "I" and len(f) >= 4:
                a = nid(f[1])
                if a is not None:
                    Iv[a] = Iv.get(a, 0.0) + float(f[3])
            elif k == "V" and len(f) >= 4:
                a = nid(f[1])
                if a is not None:
                    Vv[a] = float(f[3])

    N = len(coords)
    J = np.zeros(N)
    for a, v in Iv.items():
        J[a] -= v                     # drawn current is negative, as in physics_cache
    pad_idx = np.array(sorted(Vv), dtype=np.int64)
    pad_v = np.array([Vv[int(k)] for k in pad_idx], dtype=np.float64)
    return dict(N=np.int64(N),
                ei=np.asarray(ei, np.int64), ej=np.asarray(ej, np.int64),
                eg=np.asarray(eg, np.float64), J=J,
                pad_idx=pad_idx, pad_v=pad_v,
                coords=np.asarray(coords, np.float64),
                layer=np.asarray(layer, np.int64)), bad_names


def solve_peak(c):
    """Return (peak IR drop in mV, free-node count, A). Pads are eliminated and pad-less
    components dropped, as in mggo.graph.load_case."""
    N = int(c["N"])
    ei, ej, eg = c["ei"], c["ej"], c["eg"]
    deg = (np.bincount(ei, weights=eg, minlength=N)
           + np.bincount(ej, weights=eg, minlength=N))
    G = coo_matrix((np.concatenate([-eg, -eg, deg]),
                    (np.concatenate([ei, ej, np.arange(N)]),
                     np.concatenate([ej, ei, np.arange(N)]))), shape=(N, N)).tocsr()
    adj = coo_matrix((np.ones_like(eg), (ei, ej)), shape=(N, N))
    _, comp = connected_components(adj, directed=False)
    grounded = np.zeros(comp.max() + 1, bool)
    grounded[comp[c["pad_idx"]]] = True
    is_pad = np.zeros(N, bool)
    is_pad[c["pad_idx"]] = True
    free = np.flatnonzero(grounded[comp] & ~is_pad & (deg > 0))
    A = G[free][:, free].tocsr()
    u = spsolve(A.tocsc(), -c["J"][free])
    return float(np.max(u)) * 1e3, len(free), A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-drop-frac", type=float, default=0.25,
                    help="reject a case whose peak drop exceeds this fraction of VDD")
    ap.add_argument("--out-prefix", default="tech_real")
    args = ap.parse_args()

    manifest = {}
    print(f"{'node':<11}{'design':<22}{'free n':>9}{'VDD':>6}{'layers':>22}"
          f"{'peak mV':>10}{'drop/VDD':>10}  verdict")
    print("-" * 108)
    for node in ("nangate45", "asap7", "sky130hd"):
        d = RAW / node
        if not d.is_dir():
            continue
        out = PHYS / f"{args.out_prefix}_{node}"
        out.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.glob("*.sp.gz")):
            case, bad = parse(p)
            if case["pad_idx"].size == 0:
                print(f"{node:<11}{p.name:<22}{'':>9}  no V card -> skip")
                continue
            vdd = float(np.median(case["pad_v"]))
            peak, nfree, A = solve_peak(case)
            frac = peak / (vdd * 1e3)
            lays = sorted(set(case["layer"].tolist()))
            ok = frac <= args.max_drop_frac
            verdict = "OK" if ok else f"REJECT drop is {frac*100:.0f}% of VDD"
            if bad:
                verdict += f"  ({len(bad)} unparsed node names)"
            print(f"{node:<11}{p.stem.replace('.sp',''):<22}{nfree:>9,}{vdd:>6.2f}"
                  f"{str(lays):>22}{peak:>10.2f}{frac:>9.1%}  {verdict}")
            manifest[f"{node}/{p.stem}"] = {
                "node": node, "vdd": vdd, "layers": lays, "n_free": nfree,
                "peak_mV": peak, "drop_frac_of_vdd": frac, "accepted": ok,
                "n_unparsed_names": len(bad),
            }
            if ok:
                np.savez_compressed(
                    out / f"{node}_{p.stem.replace('.sp','')}.npz",
                    N=case["N"], ei=case["ei"].astype(np.int32),
                    ej=case["ej"].astype(np.int32),
                    eg=case["eg"].astype(np.float32),
                    J=case["J"].astype(np.float32),
                    pad_idx=case["pad_idx"].astype(np.int32),
                    pad_v=case["pad_v"].astype(np.float32),
                    coords=case["coords"].astype(np.float32),
                    layer=case["layer"].astype(np.int8))

    j = RESULTS / "began_ingest.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text(json.dumps(manifest, indent=1))
    acc = sum(1 for v in manifest.values() if v["accepted"])
    print(f"\naccepted {acc}/{len(manifest)}  ->  "
          f"data/physics_cache/{args.out_prefix}_<node>/")
    for node in ("nangate45", "asap7", "sky130hd"):
        vs = [v for v in manifest.values() if v["node"] == node and v["accepted"]]
        if vs:
            print(f"  {node:<11} {len(vs)} cases  VDD {vs[0]['vdd']} V  "
                  f"layers {vs[0]['layers']}  peak "
                  f"{min(v['peak_mV'] for v in vs):.2f}-"
                  f"{max(v['peak_mV'] for v in vs):.2f} mV")
    print(f"\n-> {j}")


if __name__ == "__main__":
    main()
