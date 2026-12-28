#!/usr/bin/env python3
"""Write every panel system in AmgX's MatrixMarket dialect (matrix plus right-hand side).

Usage:  python data_prep/export_amgx.py
The output folder is AMGX_MTX (see mggo/config.py).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from mggo.config import AMGX_MTX
from mggo.graph import load_case
from mggo.panel import PHYS, SUITES


def main():
    AMGX_MTX.mkdir(parents=True, exist_ok=True)
    for _label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            cs = load_case(str(PHYS / corpus / f"{nm}.npz"))
            A = sp.coo_matrix(sp.csr_matrix(cs["A"]).astype(np.float64))
            b = np.asarray(cs["b_ir"], dtype=np.float64).ravel()
            with open(AMGX_MTX / f"{nm}.mtx", "w") as fh:
                fh.write("%%MatrixMarket matrix coordinate real general\n")
                fh.write("%%NVAMG 1 1 rhs\n")
                fh.write(f"{A.shape[0]} {A.shape[1]} {A.nnz}\n")
                np.savetxt(fh, np.column_stack([A.row + 1, A.col + 1, A.data]),
                           fmt="%d %d %.17g")
                fh.write(f"{b.size}\n")
                np.savetxt(fh, b, fmt="%.17g")
            print(f"{nm:<28} n={A.shape[0]:>8,}  nnz={A.nnz:>10,}", flush=True)
    print(f"-> {AMGX_MTX}")


if __name__ == "__main__":
    main()
