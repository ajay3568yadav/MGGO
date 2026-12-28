#!/usr/bin/env python3
"""ICCAD 2023 hidden testcases scored against the contest's HSPICE IR-drop maps.

Reports mean absolute error, F1 and solve time per testcase. CG stops at a relative
residual of 1e-1. The raster-to-map alignment is chosen on the exact solution of the
extracted netlist and then applied to the MGGO solution.

Usage:  python experiments/iccad_testcases.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from mggo.config import RESULTS, ROOT
from mggo.evaluation import load_arm
from mggo.features import build_cached, to_device
from mggo.graph import load_case
from mggo.hierarchy.gpu import build_hierarchy_and_item
from mggo.iccad import CONTEST_GT, ICCAD, SHIFT, f1, rasterise, shift
from mggo.solver.classical import _mm
from mggo.solver.fast_cycle import FastCycle
from mggo.solver.lowrank import LowRankCycle, fit_basis
from mggo.solver.truncation import coarse_inverse, truncate_levels

PHYS, HIER = ROOT / "data/physics_cache", ROOT / "data/hier_evo"
BASIS = ("tech_real_nangate45", "nangate45_aes_reg")
TOL, MAXIT = 1e-1, 80


def timed(fn, reps=11, warm=4):
    """Minimum over repetitions of the CUDA-event time in ms."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return min(ts)


def cg(M, A0, b, dv, nb, k=None):
    """Flexible CG. With k=None, run to the tolerance and return (iterations, x);
    otherwise run exactly k iterations and return x."""
    x = torch.zeros_like(b); r = b.clone()
    z = M(r); p = z.clone(); rz = (r * z).sum()
    for i in range(1, (k or MAXIT) + 1):
        Ap = _mm(A0, p); den = (p * Ap).sum()
        if not torch.isfinite(den) or den.abs() < 1e-30:
            return (None, None) if k is None else x
        al = rz / den; x = x + al * p; r = r - al * Ap
        if k is None and float((r / dv).norm()) / nb < TOL:
            return i, x
        zn = M(r); be = ((r * (zn - z)).sum() / rz.clamp_min(1e-30)).clamp_min(0.)
        p = zn + be * p; rz = (r * zn).sum(); z = zn
    return (None, None) if k is None else x


@torch.no_grad()
def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    ncyc, rank, cap = arg("--cycles", 2), arg("--rank", 2), arg("--cap", 4096)
    out = Path(arg("--out", str(RESULTS / "iccad.json")))
    dev = "cuda"
    got, _ = load_arm("ng45_coarse_ft")
    mg = got[0].eval(); mg.n_cycles = ncyc

    bc, bn = BASIS
    bi = to_device(build_cached(str(PHYS / bc / f"{bn}.npz"),
                                str(HIER / bc / f"{bn}.npz")), dev)
    blv = truncate_levels(list(bi["levels"]), cap)
    Q, _ = fit_basis(mg, blv, mg.encode(blv), n_probe=6, rmax=rank)
    del bi, blv
    torch.cuda.empty_cache()

    print(f"{'case':<12}{'iters':>6}{'ms':>8}{'e_avg':>9}{'e_max':>9}{'F1':>8}")
    rows = []
    for case in ICCAD:
        gt = np.genfromtxt(str(CONTEST_GT / case / "ir_drop_groundtruth.csv"),
                           delimiter=",") * 1e3
        H, W = gt.shape
        q = PHYS / "contest_real_test_hidden" / f"{case}.npz"
        cs = load_case(str(q)); A = sp.csc_matrix(cs["A"]).astype(np.float64)
        ut = spl.splu(A).solve(np.asarray(cs["b_ir"], float).ravel()) * 1e3
        d = np.load(q)
        free = cs["free"]; lay = d["layer"][free]; crd = d["coords"][free]
        m1 = lay == lay.min(); x_, y_ = crd[m1, 0], crd[m1, 1]

        item = build_hierarchy_and_item(str(q), stop_below=cap, theta=0.0, case=cs)
        i32 = to_device(item, dev)
        lv32 = truncate_levels(list(i32["levels"]), cap)
        if lv32[-1].get("Ainv") is None:
            inv = coarse_inverse(lv32[-1])
            if inv is not None:
                lv32[-1]["Ainv"] = inv
        c0 = lv32[0]["Ahat"]["csr"]
        A0 = torch.sparse_csr_tensor(c0.crow_indices(), c0.col_indices(),
                                     c0.values().double(), size=c0.shape)
        b = i32["b_hat"].double().reshape(-1, 1)
        dv = i32["dinv_sqrt"].double().reshape(-1, 1)
        nb = float((b / dv).norm())
        cycle = FastCycle.from_lowrank(LowRankCycle.from_model(mg, lv32, Q))

        def M(r):
            return cycle(r.squeeze(-1).float()).double().reshape(-1, 1)

        k, xk = cg(M, A0, b, dv, nb)
        ms = timed(lambda: cg(M, A0, b, dv, nb, k))
        up = (xk * dv).cpu().numpy().ravel() * 1e3

        # align on the exact solution
        exact = rasterise(ut[m1], x_, y_, crd[:, 0], crd[:, 1], H, W)
        best = (f1(exact, gt), (0, 0))
        for dr in range(-SHIFT, SHIFT + 1):
            for dc in range(-SHIFT, SHIFT + 1):
                s = f1(shift(exact, dr, dc), gt)
                if s > best[0]:
                    best = (s, (dr, dc))
        dr, dc = best[1]

        pred = shift(rasterise(up[m1], x_, y_, crd[:, 0], crd[:, 1], H, W), dr, dc)
        rows.append(dict(case=case, iters=k, solve_ms=ms,
                         e_avg=float(np.abs(pred - gt).mean()),
                         e_max=float(np.abs(pred - gt).max()), f1=f1(pred, gt)))
        r = rows[-1]
        print(f"{case:<12}{k:>6}{ms:>8.2f}{r['e_avg']:>9.4f}{r['e_max']:>9.4f}"
              f"{r['f1']:>8.3f}", flush=True)
        del i32, lv32, cycle
        torch.cuda.empty_cache()

    mean = lambda key: float(np.mean([r[key] for r in rows]))
    print(f"{'mean':<12}{mean('iters'):>6.2f}{mean('solve_ms'):>8.2f}{mean('e_avg'):>9.4f}"
          f"{mean('e_max'):>9.4f}{mean('f1'):>8.3f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
