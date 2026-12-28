#!/usr/bin/env python3
"""Ingest the IBM power-grid benchmarks, one system per supply net.

Reads data/raw/ibmpg_bench/<case>.spice[.bz2] and, if present, <case>.solution for
comparison. Zero-ohm resistors and 0 V sources between nodes are contracted. Writes
<case>_vdd.npz, <case>_gnd.npz and _combined_<case>.npz to data/physics_cache/tech_real_ibmpg/,
and results/ibmpg_ingest.json. --max-nodes limits the merged node count of the whole file.

Usage:  python data_prep/ingest_ibmpg.py --cases ibmpg1 ibmpg2 ibmpg3 ibmpg4 ibmpg5 ibmpg6 --max-nodes 2000000
"""
from __future__ import annotations

import argparse
import bz2
import json
import re

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from mggo.config import RESULTS, ROOT


RAW = ROOT / "data/raw/ibmpg_bench"
OUT = ROOT / "data/physics_cache/tech_real_ibmpg"

NODE_RE = re.compile(r"^(_X_)?n(\d+)_(-?\d+)_(-?\d+)$")


def opener(p):
    return bz2.open(p, "rt", errors="replace") if str(p).endswith(".bz2") \
        else open(p, "r", errors="replace")


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def parse(path):
    """Two passes: first collect names and shorts, then build with merged nodes."""
    names = {}
    coords, layers = [], []

    def nid(tok):
        t = tok.strip()
        if t == "0":
            return -1
        if t in names:
            return names[t]
        m = NODE_RE.match(t)
        if m:
            lay = int(m.group(2)); x = float(m.group(3)); y = float(m.group(4))
        else:
            lay, x, y = 0, 0.0, 0.0
        names[t] = len(coords)
        coords.append((x, y)); layers.append(lay)
        return names[t]

    R, I, V = [], [], []
    with opener(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in "*.$":
                continue
            f = s.split()
            if len(f) < 4:
                continue
            k = s[0].upper()
            try:
                v = float(f[3])
            except ValueError:
                continue
            a, b = nid(f[1]), nid(f[2])
            if k == "R":
                R.append((a, b, v))
            elif k == "I":
                I.append((a, b, v))
            elif k == "V":
                V.append((a, b, v))

    n0 = len(coords)
    uf = UF(n0)
    # zero-valued resistors are shorts -> contract.  Zero-valued V sources between
    # two REAL nodes are also shorts; a zero V source to ground is a 0 V pad.
    for a, b, v in R:
        if v == 0.0 and a >= 0 and b >= 0:
            uf.union(a, b)
    for a, b, v in V:
        if v == 0.0 and a >= 0 and b >= 0:
            uf.union(a, b)
    root = np.array([uf.find(i) for i in range(n0)])
    uniq, new = np.unique(root, return_inverse=True)
    M = len(uniq)
    crd = np.zeros((M, 2)); lay = np.zeros(M, np.int64)
    co = np.asarray(coords); ly = np.asarray(layers)
    crd[new] = co; lay[new] = ly            # representative geometry per merged node

    ei, ej, eg = [], [], []
    for a, b, v in R:
        if v <= 0.0:
            continue
        na = new[a] if a >= 0 else -1
        nb = new[b] if b >= 0 else -1
        if na == nb:
            continue
        ei.append(na); ej.append(nb); eg.append(1.0 / v)

    J = np.zeros(M)
    for a, b, v in I:
        # current flows a -> (source) -> b, i.e. leaves a and enters b
        if a >= 0:
            J[new[a]] -= v
        if b >= 0:
            J[new[b]] += v

    pads = {}
    for a, b, v in V:
        if a >= 0 and b < 0:
            pads[new[a]] = v
        elif b >= 0 and a < 0:
            pads[new[b]] = -v
    pad_idx = np.array(sorted(pads), dtype=np.int64)
    pad_v = np.array([pads[int(k)] for k in pad_idx], dtype=np.float64)
    return dict(N=np.int64(M), ei=np.asarray(ei, np.int64), ej=np.asarray(ej, np.int64),
                eg=np.asarray(eg, np.float64), J=J, pad_idx=pad_idx, pad_v=pad_v,
                coords=crd, layer=lay), names, new, n0


def solve_full(c):
    """Absolute node voltages, so they can be compared to IBM's solution file."""
    n = int(c["N"])
    ei, ej, eg = c["ei"], c["ej"], c["eg"]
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
    pads, vp = c["pad_idx"], c["pad_v"]
    free = np.setdiff1d(np.arange(n), pads)
    Gff = G[free][:, free].tocsc()
    b = c["J"][free] - (G[free][:, pads] @ vp)
    uf_ = splu(Gff).solve(b)
    resid = float(np.linalg.norm(Gff @ uf_ - b) / max(np.linalg.norm(b), 1e-300))
    u = np.zeros(n); u[free] = uf_; u[pads] = vp
    return u, free, resid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["ibmpg1", "ibmpg2", "ibmpg3"])
    ap.add_argument("--max-nodes", type=int, default=400_000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'case':<10}{'raw n':>10}{'merged n':>10}{'edges':>10}{'pads':>8}"
          f"{'VDD set':>16}{'resid':>10}{'vs IBM .solution':>18}{'maxdiff mV':>12}  verdict")
    print("-" * 118)
    meta = []
    for case in args.cases:
        sp_ = RAW / f"{case}.spice"
        if not sp_.exists():
            sp_ = RAW / f"{case}.spice.bz2"
        if not sp_.exists():
            print(f"{case:<10}  (no netlist)"); continue
        c, names, new, n0 = parse(sp_)
        if int(c["N"]) > args.max_nodes:
            print(f"{case:<10}{n0:>10,}{int(c['N']):>10,}  SKIP (> {args.max_nodes:,} nodes)")
            continue
        u, free, resid = solve_full(c)
        vset = sorted(set(np.round(c["pad_v"], 6).tolist()))
        # compare with the published .solution file
        solf = RAW / f"{case}.solution"
        rel = md = float("nan"); nmatch = 0
        if solf.exists():
            ours, theirs = [], []
            with open(solf, errors="replace") as fh:
                for line in fh:
                    p = line.split()
                    if len(p) < 2:
                        continue
                    nm = p[0]
                    if nm in names:
                        ours.append(u[new[names[nm]]]); theirs.append(float(p[1]))
            if ours:
                ours = np.asarray(ours); theirs = np.asarray(theirs)
                nmatch = len(ours)
                rel = float(np.linalg.norm(ours - theirs) /
                            max(np.linalg.norm(theirs), 1e-300))
                md = float(np.abs(ours - theirs).max()) * 1e3
        verdict = ("no .solution file" if not nmatch else
                   "MATCHES IBM" if rel < 1e-5 else
                   "close" if rel < 1e-3 else "MISMATCH")
        print(f"{case:<10}{n0:>10,}{int(c['N']):>10,}{len(c['eg']):>10,}"
              f"{len(c['pad_idx']):>8}{str(vset)[:15]:>16}{resid:>10.1e}"
              f"{rel:>18.2e}{md:>12.3e}  {verdict} ({nmatch:,} nodes)", flush=True)
        meta.append(dict(case=case, n_raw=n0, n=int(c["N"]), edges=int(len(c["eg"])),
                         pads=int(len(c["pad_idx"])), vdd_set=vset, resid=resid,
                         rel_vs_ibm=rel, maxdiff_mV=md, matched=nmatch,
                         verdict=verdict))
        # Split into the power and ground networks, which are separate connected
        # components, and save each as its own design.
        import scipy.sparse as _sp
        Nn = int(c["N"])
        _Ao = _sp.coo_matrix((np.ones(len(c["ei"])), (c["ei"], c["ej"])),
                             shape=(Nn, Nn))
        _Ao = (_Ao + _Ao.T).tocsr()
        _nc, _lab = _sp.csgraph.connected_components(_Ao, directed=False)
        for _tag, _sel in (("vdd", c["pad_v"] > 0), ("gnd", c["pad_v"] == 0)):
            _comps = set(_lab[c["pad_idx"][_sel]].tolist())
            _keep = np.array([i for i in range(Nn) if _lab[i] in _comps], dtype=np.int64)
            if len(_keep) < 64:
                continue
            _remap = -np.ones(Nn, np.int64); _remap[_keep] = np.arange(len(_keep))
            _em = np.isin(c["ei"], _keep) & np.isin(c["ej"], _keep)
            _pm = np.isin(c["pad_idx"], _keep)
            _pv = c["pad_v"][_pm]
            # A power net sags below VDD while a ground net rises above 0 V. Negate J on
            # the ground net so that both use the positive-drop convention (the system is
            # linear, so relative errors are unchanged).
            _J = c["J"][_keep].astype(np.float64)
            if _tag == "gnd":
                _J = -_J
            np.savez_compressed(OUT / f"{case}_{_tag}.npz",
                                N=np.int64(len(_keep)),
                                ei=_remap[c["ei"][_em]].astype(np.int32),
                                ej=_remap[c["ej"][_em]].astype(np.int32),
                                eg=c["eg"][_em].astype(np.float32),
                                J=_J.astype(np.float32),
                                pad_idx=_remap[c["pad_idx"][_pm]].astype(np.int32),
                                pad_v=_pv.astype(np.float32),
                                coords=c["coords"][_keep].astype(np.float32),
                                layer=c["layer"][_keep].astype(np.int8))
            print(f"           -> {case}_{_tag}: {len(_keep):,} nodes, "
                  f"{int(_em.sum()):,} edges, {int(_pm.sum())} pads @ "
                  f"{sorted(set(np.round(_pv,3).tolist()))}", flush=True)
        np.savez_compressed(OUT / f"_combined_{case}.npz",
                            N=c["N"], ei=c["ei"].astype(np.int32),
                            ej=c["ej"].astype(np.int32),
                            eg=c["eg"].astype(np.float32),
                            J=c["J"].astype(np.float32),
                            pad_idx=c["pad_idx"].astype(np.int32),
                            pad_v=c["pad_v"].astype(np.float32),
                            coords=c["coords"].astype(np.float32),
                            layer=c["layer"].astype(np.int8))
    j = RESULTS / "ibmpg_ingest.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text(json.dumps(meta, indent=1, default=float))
    print(f"\n-> {j}  and data/physics_cache/tech_real_ibmpg/")


if __name__ == "__main__":
    main()
