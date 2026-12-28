#!/usr/bin/env python3
"""Ablations: (learned | classical) cycle x (CG | stationary), and channel width,
fold rank and cycle depth.

All four arms share one hierarchy per design. Each arm stops at the first iterate
with hotspot F1 >= 0.9 against a float64 SuperLU solve, and is then timed for
exactly that many iterations.

Usage:  python experiments/ablation.py --out results/ablation_c64_2cyc_r2.json
        python experiments/ablation.py --ckpt ng45_c4ch32 --cycles 4 --rank 8 --sell 1 \
                                       --out results/ablation_c32_4cyc_r8.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from mggo.config import CHECKPOINTS, RESULTS, ROOT
from mggo.evaluation import load_arm
from mggo.features import build_cached, to_device
from mggo.graph import load_case
from mggo.hierarchy.gpu import build_hierarchy_and_item
from mggo.panel import SUITES
from mggo.raster import RasterScorer
from mggo.solver.classical import CODA, _mm, cast_levels
from mggo.solver.lowrank import LowRankCycle, fit_basis
from mggo.solver.sell_cycle import SellCycle
from mggo.solver.truncation import coarse_inverse, truncate_levels

PHYS, HIER = ROOT / "data/physics_cache", ROOT / "data/hier_evo"
BASIS = ("tech_real_nangate45", "nangate45_aes_reg")
F1BAR = 0.9
MAXIT_CG, MAXIT_STAT = 300, 500
ARMS = ("AMG", "MGGO", "MG-PCG", "MGGO-PCG")
STATIONARY = {"AMG", "MGGO"}


def timed(fn, reps=7, warm=3):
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


def _coarse(levels):
    """Attach the dense inverse of the coarsest level."""
    L = levels[-1]
    if L.get("Ainv") is None:
        inv = coarse_inverse(L)
        if inv is not None:
            L["Ainv"] = inv
    return levels


def make_solvers(M, A0, b):
    """Generator and fixed-length driver for each of the two wrappers.

    The generator yields the iterate after every step so one pass produces the whole
    trajectory -- restarting the solve to test each candidate k would cost O(k^2)
    applications. The fixed-length form carries no convergence test at all and is what
    goes under the timer: an F1 evaluation needs the iterate on the host, and a host
    sync inside the timed loop would measure the scorer rather than the solver.
    """
    def stat_iter(budget=MAXIT_STAT):
        x = torch.zeros_like(b)
        for _ in range(budget):
            x = x + M(b - _mm(A0, x))
            if not torch.isfinite(x).all():
                return
            yield x

    def stat(k):
        x = torch.zeros_like(b)
        for _ in range(k):
            x = x + M(b - _mm(A0, x))
        return x

    def fcg_iter(budget=MAXIT_CG):
        x = torch.zeros_like(b); r = b.clone()
        z = M(r); p = z.clone(); rz = (r * z).sum()
        for _ in range(budget):
            Ap = _mm(A0, p); den = (p * Ap).sum()
            if not torch.isfinite(den) or den.abs() < 1e-30:
                return
            al = rz / den; x = x + al * p; r = r - al * Ap
            yield x
            zn = M(r)
            be = ((r * (zn - z)).sum() / rz.clamp_min(1e-30)).clamp_min(0.)
            p = zn + be * p; rz = (r * zn).sum(); z = zn

    def fcg(k):
        """k iterations with exactly k preconditioner applications."""
        x = torch.zeros_like(b); r = b.clone()
        z = M(r); p = z.clone(); rz = (r * z).sum()
        for i in range(k):
            Ap = _mm(A0, p); den = (p * Ap).sum()
            if not torch.isfinite(den) or den.abs() < 1e-30:
                return x
            al = rz / den; x = x + al * p; r = r - al * Ap
            if i == k - 1:
                break
            zn = M(r)
            be = ((r * (zn - z)).sum() / rz.clamp_min(1e-30)).clamp_min(0.)
            p = zn + be * p; rz = (r * zn).sum(); z = zn
        return x

    return (stat_iter, stat), (fcg_iter, fcg)


def first_hit(gen, dv, ut, mask, scorer):
    """Iterations to F1 >= 0.9 and the accuracy there, or (None, None)."""
    for k, x in enumerate(gen, start=1):
        u = (x * dv).cpu().numpy().ravel() * 1e3
        if not np.isfinite(u).all():
            break
        f1 = scorer.f1(u[mask])
        if f1 >= F1BAR:
            return k, dict(f1=float(f1), mae=float(np.abs(u - ut).mean()),
                           emax=float(np.abs(u - ut).max()))
    return None, None


@torch.no_grad()
def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    CAP = arg("--cap", 4096)
    RANK = arg("--rank", 2)
    NCYC = arg("--cycles", 2)
    NSM = arg("--smooth", 2)
    CKPT = arg("--ckpt", "ng45_coarse_ft")
    SELL = bool(arg("--sell", 0))        # sliced-ELL kernels on the levels plain ELL rejects
    OUT = Path(arg("--out", str(RESULTS / "ablation_c64_2cyc_r2.json")))
    dev = "cuda"

    got, why = load_arm(CKPT)
    if got is None:
        print(f"cannot load {CKPT}: {why}")
        return 1
    mg, mck = got; mg = mg.eval(); mg.n_cycles, mg.n_smooth = NCYC, NSM
    C = int(mck["args"]["channels"])

    ck = torch.load(CHECKPOINTS / "classical_vcycle.pt", map_location=dev, weights_only=False)
    cd = CODA(in_dim=ck["in_dim"], n_smooth=ck["ns"], learn=True).to(dev).double().eval()
    cd.load_state_dict(ck["state"])

    # channel basis: fitted once on a NanGate45 training design, reused everywhere
    bi = to_device(build_cached(str(PHYS / BASIS[0] / f"{BASIS[1]}.npz"),
                                str(HIER / BASIS[0] / f"{BASIS[1]}.npz")), dev)
    blv = _coarse(truncate_levels(list(bi["levels"]), CAP))
    Q, _ = fit_basis(mg, blv, mg.encode(blv), n_probe=6, rmax=max(RANK, 4))
    Q = Q[:, :RANK]
    del bi, blv; torch.cuda.empty_cache()

    # warm the context so the first design is not charged for one-time init
    wq = PHYS / SUITES[0][1] / f"{SUITES[0][5][0]}.npz"
    wc = load_case(str(wq))
    for _ in range(2):
        wi = build_hierarchy_and_item(str(wq), stop_below=CAP, case=wc)
        wd = to_device(wi, dev)
        LowRankCycle.from_model(mg, _coarse(truncate_levels(list(wd["levels"]), CAP)), Q)
    del wc, wi, wd; torch.cuda.empty_cache()

    print(f"checkpoint {CKPT}, C={C}, cycles={NCYC}, rank={RANK}, stop at F1 >= {F1BAR}\n")
    print(f"{'case':<24}{'n':>9} | " + "".join(f"{a:>18}" for a in ARMS))
    print(f"{'':<33} | " + "".join(f"{'iters':>8}{'ms':>10}" for _ in ARMS))

    rows = []
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            q = PHYS / corpus / f"{nm}.npz"
            cs = load_case(str(q))
            A = sp.csc_matrix(cs["A"]).astype(np.float64)
            n = int(A.shape[0])
            ut = spl.splu(A).solve(np.asarray(cs["b_ir"], float).ravel()) * 1e3

            zf = np.load(q)
            free = cs["free"]
            lay = zf["layer"][free]; crd = zf["coords"][free]
            mask = lay == lay.min()
            try:
                scorer = RasterScorer(ut[mask], crd[mask, 0], crd[mask, 1])
                item = build_hierarchy_and_item(str(q), stop_below=CAP, case=cs)
                if item is None:
                    raise RuntimeError("hierarchy build failed")
                i64 = cast_levels(to_device(item, dev), torch.float64)
                i32 = to_device(item, dev)
                lv64 = _coarse(truncate_levels(list(i64["levels"]), CAP))
                lv32 = _coarse(truncate_levels(list(i32["levels"]), CAP))

                A0 = lv64[0]["Ahat"]["csr"]
                b = i64["b_hat"].reshape(-1, 1)
                dv = i64["dinv_sqrt"].reshape(-1, 1)

                st = cd.steps(lv64)                      # classical Chebyshev cycle
                lrc = LowRankCycle.from_model(mg, lv32, Q)
                if SELL:
                    lrc = SellCycle.from_lowrank(lrc)

                def V(r):
                    return cd.vcycle(lv64, 0, r.reshape(-1, 1), st).reshape(-1, 1)

                def M(r):
                    return lrc(r.squeeze(-1).float()).double().reshape(-1, 1)

                statV, fcgV = make_solvers(V, A0, b)
                statM, fcgM = make_solvers(M, A0, b)
                drivers = {"AMG": statV, "MG-PCG": fcgV, "MGGO": statM, "MGGO-PCG": fcgM}

                rec = dict(suite=label, case=nm, n=n, arms={})
                line = f"{nm[:22]:<24}{n:>9,} | "
                for a in ARMS:
                    gen, fixed = drivers[a]
                    budget = MAXIT_STAT if a in STATIONARY else MAXIT_CG
                    k, score = first_hit(gen(budget), dv, ut, mask, scorer)
                    if k is None:
                        rec["arms"][a] = dict(it=None)
                        line += f"{'-':>8}{'-':>10}"
                    else:
                        ms = float(timed(lambda _k=k, _f=fixed: _f(_k)))
                        rec["arms"][a] = dict(it=k, ms=ms, **score)
                        line += f"{k:>8}{ms:>10.2f}"
                rows.append(rec)
                print(line, flush=True)
                del i64, i32, lv64, lv32, lrc
            except Exception as exc:
                print(f"{nm[:22]:<24}{n:>9,} | !! {type(exc).__name__}: "
                      f"{str(exc)[:60]}", flush=True)
            torch.cuda.empty_cache()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"config": dict(cap=CAP, rank=RANK, cycles=NCYC, smooth=NSM, f1bar=F1BAR,
                        ckpt=CKPT, channels=C),
         "rows": rows}, indent=1))

    print(f"\n{'arm':<10}{'conv':>8}{'iters':>8}{'solve ms':>10}{'F1':>8}{'MAE':>8}{'e_max':>8}")
    for a in ARMS:
        v = [r["arms"][a] for r in rows if r["arms"][a]["it"]]
        if not v:
            continue
        mean = lambda key: float(np.mean([x[key] for x in v]))
        print(f"{a:<10}{f'{len(v)}/{len(rows)}':>8}{mean('it'):>8.2f}{mean('ms'):>10.2f}"
              f"{mean('f1'):>8.3f}{mean('mae'):>8.3f}{max(x['emax'] for x in v):>8.1f}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
