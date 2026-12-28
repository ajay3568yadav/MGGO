#!/usr/bin/env python3
"""SuperLU (SciPy `splu`) factorisation and solve time on the 49-design panel. CPU only.

Usage:  python experiments/exact_superlu.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from mggo.config import RESULTS
from mggo.graph import load_case
from mggo.panel import PHYS, SUITES


def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    out = Path(arg("--out", str(RESULTS / "superlu.json")))

    rows = []
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            cs = load_case(str(PHYS / corpus / f"{nm}.npz"))
            A = sp.csc_matrix(sp.csr_matrix(cs["A"]).astype(np.float64))
            b = np.asarray(cs["b_ir"], float).ravel()

            t0 = time.perf_counter()
            lu = spl.splu(A)
            setup = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            lu.solve(b)
            solve = (time.perf_counter() - t0) * 1e3

            rows.append(dict(suite=label, case=nm, n=int(A.shape[0]),
                             setup_ms=setup, solve_ms=solve))
            print(f"{label:<18}{nm[:24]:<26}{A.shape[0]:>9,}"
                  f"  setup {setup:>8.1f} ms  solve {solve:>7.2f} ms", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
