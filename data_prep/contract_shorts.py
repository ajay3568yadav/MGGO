#!/usr/bin/env python3
"""Contract the placeholder near-short resistors of OpenROAD exports.

Nodes joined by 500 S or more (2 mOhm or less) are merged and the result is compared with
ngspice on the original netlist; designs within 0.01 mV are written to
data/physics_cache/<corpus>_ct/. Reads data/physics_cache/<corpus>/ and data/raw/orfs_tech/;
writes results/orfs_contract.json. Needs ngspice.

Usage:  python data_prep/contract_shorts.py
"""
from __future__ import annotations

import json
import tempfile

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from verify_orfs import (CORPORA, netlist_for, parse_orfs,
                               run_ngspice_orfs)
from verify_ngspice import TMPROOT
from mggo.config import RESULTS, ROOT

PHYS = ROOT / "data/physics_cache"
SHORT_G = 500.0            # g >= 500 S  <=>  R <= 2 mOhm
NODE_RE_LAYERS = {}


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


# Assemble the network with node i mapped to new[i] (-1 is ground) and solve it.
def build(ei, ej, eg, Iv, Vv, n, new=None, M=None):
    if new is None:
        new = np.arange(n); M = n
    ni = np.where(ei >= 0, new[np.maximum(ei, 0)], -1)
    nj = np.where(ej >= 0, new[np.maximum(ej, 0)], -1)
    keep = (ni != nj)
    m = keep & (ni >= 0) & (nj >= 0)
    off = coo_matrix((-np.concatenate([eg[m], eg[m]]),
                      (np.concatenate([ni[m], nj[m]]),
                       np.concatenate([nj[m], ni[m]]))), shape=(M, M)).tocsr()
    deg = -np.asarray(off.sum(1)).ravel()
    mg = keep & ((ni < 0) ^ (nj < 0))
    if mg.any():
        gn = np.where(ni[mg] < 0, nj[mg], ni[mg])
        np.add.at(deg, gn, eg[mg])
    G = (off + diags(deg)).tocsr()
    J = np.zeros(M)
    for a, v in Iv.items():
        if a >= 0:
            J[new[a]] -= v
    pads = {}
    for a, v in Vv.items():
        if a >= 0:
            pads[int(new[a])] = v
    pi = np.array(sorted(pads), dtype=np.int64)
    pv = np.array([pads[int(k)] for k in pi])
    free = np.setdiff1d(np.arange(M), pi)
    Gff = G[free][:, free].tocsc()
    b = J[free] - (G[free][:, pi] @ pv)
    u = np.zeros(M)
    u[free] = splu(Gff).solve(b)
    u[pi] = pv
    return u, G, J, pi, pv, free, ni, nj, keep


def main():
    print("ORFS re-ingest with near-short contraction (g >= "
          f"{SHORT_G:.0f} S, i.e. R <= {1/SHORT_G*1e3:.0f} mOhm).")
    print("Loss-lessness is proven against ngspice on the UNCONTRACTED original.\n")
    hdr = (f"{'corpus':<26}{'design':<20}{'n orig':>9}{'n merged':>10}{'merged %':>10}"
           f"{'max err vs ngspice':>20}{'rel':>10}  verdict")
    print(hdr); print("-" * len(hdr))
    rows = []
    for corpus in CORPORA:
        d = PHYS / corpus
        if not d.is_dir():
            continue
        for design in sorted(q.stem for q in d.glob("*.npz")):
            nl = netlist_for(corpus, design)
            if nl is None:
                continue
            idx, ei, ej, eg, Iv, Vv = parse_orfs(nl)
            n = len(idx)
            uf = UF(n)
            for a, b_, g in zip(ei, ej, eg):
                if g >= SHORT_G and a >= 0 and b_ >= 0:
                    uf.union(a, b_)
            root = np.array([uf.find(i) for i in range(n)])
            uniq, new = np.unique(root, return_inverse=True)
            M = len(uniq)
            uc, G, J, pi, pv, free, ni, nj, keep = build(ei, ej, eg, Iv, Vv, n, new, M)

            with tempfile.TemporaryDirectory(dir=TMPROOT) as wd:
                ng, dt, err = run_ngspice_orfs(nl, wd, 2400)
            if ng is None:
                print(f"{corpus:<26}{design[:19]:<20}{n:>9,}{M:>10,}"
                      f"{100*(n-M)/n:>9.1f}%  NGSPICE FAIL {str(err)[:30]}")
                continue
            ours, theirs = [], []
            for nm, i in idx.items():
                v = ng.get(nm)
                if v is not None:
                    ours.append(uc[new[i]]); theirs.append(v)
            ours = np.asarray(ours); theirs = np.asarray(theirs)
            md = float(np.abs(ours - theirs).max()) * 1e3
            rel = float(np.linalg.norm(ours - theirs) /
                        max(np.linalg.norm(theirs), 1e-300))
            ok = md < 0.01                     # 10x margin under the 0.1 mV bar
            verdict = "LOSS-FREE" if ok else ("marginal" if md < 0.1 else "REJECT")
            print(f"{corpus:<26}{design[:19]:<20}{n:>9,}{M:>10,}{100*(n-M)/n:>9.1f}%"
                  f"{md:>20.3e}{rel:>10.1e}  {verdict}", flush=True)
            rows.append(dict(corpus=corpus, design=design, n_orig=n, n_merged=M,
                             merged_frac=float((n - M) / n), maxerr_mV=md,
                             rel=rel, loss_free=bool(ok)))
            if not ok:
                continue
            # geometry/layer for the merged nodes, taken from a representative
            src = np.load(PHYS / corpus / f"{design}.npz")
            # re-derive coords/layer by name so the mapping is unambiguous
            import re as _re
            R = _re.compile(r"^(?:\w*?)node_([a-z0-9]+)_(-?\d+)_(-?\d+)$", _re.I)
            crd = np.zeros((M, 2)); lay_tok = [None] * M
            for nm, i in idx.items():
                m = R.match(nm)
                if m:
                    crd[new[i]] = (float(m.group(2)), float(m.group(3)))
                    lay_tok[new[i]] = m.group(1).lower()
            toks = sorted({t for t in lay_tok if t},
                          key=lambda t: (1 if t.startswith("top") else 0,
                                         int(_re.sub(r"\D", "", t) or 0), t))
            lmap = {t: k + 1 for k, t in enumerate(toks)}
            lay = np.array([lmap.get(t, 1) for t in lay_tok], np.int64)
            out = PHYS / f"{corpus}_ct"
            out.mkdir(parents=True, exist_ok=True)
            m2 = keep & (ni >= 0) & (nj >= 0)
            np.savez_compressed(out / f"{design}.npz",
                                N=np.int64(M), ei=ni[m2].astype(np.int32),
                                ej=nj[m2].astype(np.int32),
                                eg=eg[m2].astype(np.float32),
                                J=J.astype(np.float32),
                                pad_idx=pi.astype(np.int32),
                                pad_v=pv.astype(np.float32),
                                coords=crd.astype(np.float32),
                                layer=lay.astype(np.int8))
    j = RESULTS / "orfs_contract.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text(json.dumps(rows, indent=1, default=float))
    good = [r for r in rows if r["loss_free"]]
    print(f"\n{len(good)}/{len(rows)} designs contract LOSS-FREE (max err < 0.01 mV)")
    if rows:
        print(f"worst contraction error across all: "
              f"{max(r['maxerr_mV'] for r in rows):.3e} mV "
              f"(signoff bar is 0.1 mV)")
    print(f"-> {j}")


if __name__ == "__main__":
    main()
