#!/usr/bin/env python3
"""Iterative solvers on the evaluation panel, all stopped at one relative residual.

Arms: MGGO-PCG, AmgX, IC(0)-PCG, PyAMG smoothed aggregation (stationary, capped at MAXCYC
cycles) and PyAMG-PCG. Reads data/physics_cache/, the basis design's hierarchy in
data/hier_evo/, the MGGO checkpoint and, for AmgX, the files from data_prep/export_amgx.py.
Writes per-design results to results/residual_<tol>.json and prints geometric means.

Usage:  python experiments/iterative_solvers.py --eps 2.0 --tol 1e-6 --arms mggo,amgx,iccg,pyamg_sa,pyamg_pcg
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from mggo.graph import load_case
from mggo.panel import SUITES, PHYS
from mggo.evaluation import _metrics
from mggo.solver.ic0 import ic0
from mggo.config import AMGX_CFG, AMGX_MTX, AMGX_ROOT, AMGX_WORK, ROOT, RESULTS

HIER = ROOT / "data/hier_evo"
AMGX, MTX, WORK, CFG = AMGX_ROOT, AMGX_MTX, AMGX_WORK, AMGX_CFG

BASIS = ("tech_real_nangate45", "nangate45_aes_reg")
CAP, NC, NS, RANK = 4096, 2, 2, 2          # MGGO: direct-solve cap, cycles, sweeps, rank
MAXIT_GPU, MAXIT_CPU, MAXCYC = 200, 20000, 500
ALL_ARMS = ["iccg", "pyamg_sa", "pyamg_pcg", "amgx", "mggo"]

# Evolution strength-of-connection epsilon of the multigrid hierarchy, the same for every
# suite. Set by --eps.
EPS = [2.0]


def _patch_epsilon():
    """build_hierarchy_and_item hard-codes the strength epsilon, so wrap the strength
    function to substitute EPS[0]."""
    from mggo.hierarchy import gpu as gh
    orig = gh.evolution_strength_gpu
    if getattr(orig, "_eps_patched", False):
        return
    def wrapped(A_t, epsilon=4.0, k=2, **kw):
        return orig(A_t, epsilon=EPS[0], k=k, **kw)
    wrapped._eps_patched = True
    gh.evolution_strength_gpu = wrapped


# ── the common criterion ─────────────────────────────────────────────────────
def relres(A, b, x, nb):
    """||b - A x|| / ||b||, float64, on the original system."""
    return float(np.linalg.norm(b - A @ x) / nb)


# ── CPU arms ─────────────────────────────────────────────────────────────────
def pcg_to_resid(A, b, Mop, tol, nb, maxit=MAXIT_CPU):
    """PCG that stops once both the recursive and the true relative residual are below tol.

    Returns (iters, x), with iters None on breakdown or after maxit iterations.
    """
    n = A.shape[0]
    x = np.zeros(n)
    r = b.copy()
    z = Mop(r)
    p = z.copy()
    rz = float(r @ z)
    for i in range(1, maxit + 1):
        Ap = A @ p
        den = float(p @ Ap)
        if not np.isfinite(den) or abs(den) < 1e-300:
            return None, x
        al = rz / den
        x += al * p
        r -= al * Ap
        if np.linalg.norm(r) / nb < tol and relres(A, b, x, nb) < tol:
            return i, x
        z = Mop(r)
        rzn = float(r @ z)
        p = z + (rzn / rz) * p
        rz = rzn
    return None, x


def stationary_to_resid(A, b, Mop, tol, nb, maxcyc=MAXCYC):
    """Stationary iteration x <- x + M(b - A x). Returns (iters, x), iters None if the
    tolerance is not reached."""
    x = np.zeros(A.shape[0])
    i = 0
    for i in range(1, maxcyc + 1):
        res = b - A @ x
        if np.linalg.norm(res) / nb < tol:
            return i - 1, x
        x = x + Mop(res)
    return (i, x) if relres(A, b, x, nb) < tol else (None, x)


# ── AmgX ─────────────────────────────────────────────────────────────────────
def amgx_run(base, tol, mtx, sol, reps):
    """Run amgx_capi with the config's tolerance set to `tol`.

    Returns (iters, setup_ms, solve_ms, x). The caller checks the true residual of x and
    retries with a tighter tolerance if needed.
    """
    txt = re.sub(r'"tolerance"\s*:\s*[\deE.+-]+', f'"tolerance" : {tol}', base)
    txt = re.sub(r'"max_iters"\s*:\s*\d+(?=[^}]*"scope"\s*:\s*"main")',
                 '"max_iters": 1000', txt)
    WORK.mkdir(parents=True, exist_ok=True)
    cf = WORK / f"resid_{tol}.json"
    cf.write_text(txt)
    if sol.exists():
        sol.unlink()
    r = subprocess.run(
        [str(AMGX / "examples/amgx_capi"), "-m", str(mtx), "-c", str(cf),
         "-r", str(reps), "-sol", str(sol)],
        capture_output=True, text=True, timeout=3600,
        env=dict(os.environ, LD_LIBRARY_PATH=str(AMGX),
                 CUDA_VISIBLE_DEVICES=os.environ.get("AMGX_GPU", "0")))
    m = re.search(r"AMGXRESULT iters=(\d+)", r.stdout)
    st = re.findall(r"^setup:\s+([\d.eE+-]+) s", r.stdout, re.M)
    sv = re.findall(r"^solve:\s+([\d.eE+-]+) s", r.stdout, re.M)
    if not (m and st and sv and sol.exists()):
        raise RuntimeError(f"unparsable amgx output: {(r.stderr or r.stdout)[-200:]}")
    # the LAST repetition is the warm one
    return (int(m.group(1)), float(st[-1]) * 1e3, float(sv[-1]) * 1e3,
            np.loadtxt(sol))


# ── MGGO ─────────────────────────────────────────────────────────────────────
class MggoArm:
    """The deployed cycle as an fp32 preconditioner inside float64 flexible CG."""

    def __init__(self, dev="cuda"):
        import torch
        from mggo.features import build_cached, to_device
        from mggo.evaluation import load_arm
        from mggo.solver.truncation import truncate_levels
        from mggo.solver.lowrank import fit_basis
        _patch_epsilon()
        self.torch, self.dev = torch, dev
        got, why = load_arm("ng45_coarse_ft")
        if got is None:
            raise RuntimeError(f"checkpoint: {why}")
        self.mg = got[0].eval()
        self.mg.n_cycles, self.mg.n_smooth = NC, NS
        bi = to_device(build_cached(str(PHYS / BASIS[0] / f"{BASIS[1]}.npz"),
                                    str(HIER / BASIS[0] / f"{BASIS[1]}.npz")), dev)
        blv = truncate_levels(list(bi["levels"]), CAP)
        self.Q = fit_basis(self.mg, blv, self.mg.encode(blv),
                           n_probe=6, rmax=RANK)[0][:, :RANK]
        del bi, blv
        torch.cuda.empty_cache()

    def setup(self, src, case):
        """Hierarchy + encode + fold + capture: everything paid once per design."""
        from mggo.features import to_device
        from mggo.solver.truncation import truncate_levels, coarse_inverse
        from mggo.solver.lowrank import LowRankCycle
        from mggo.solver.graph_capture import GraphedCycle
        from mggo.solver.fast_cycle import FastCycle
        from mggo.hierarchy.gpu import build_hierarchy_and_item
        t = self.torch
        t.cuda.synchronize()
        t0 = time.perf_counter()
        item = build_hierarchy_and_item(src, stop_below=CAP, case=case)
        lv = truncate_levels(list(to_device(item, self.dev)["levels"]), CAP)
        if lv[-1].get("Ainv") is None:
            inv = coarse_inverse(lv[-1])
            if inv is not None:
                lv[-1]["Ainv"] = inv
        cyc = GraphedCycle(FastCycle.from_lowrank(
            LowRankCycle.from_model(self.mg, lv, self.Q)), item["n"], self.dev)
        t.cuda.synchronize()
        self._lv, self._cyc = lv, cyc
        return (time.perf_counter() - t0) * 1e3

    def solve(self, A, b, tol, nb):
        """Returns (iters, x, solve_ms, solve_ms_true, solve_ms_bare): timed with the
        recursive residual test, with the true residual test and with no test."""
        t = self.torch
        dev = self.dev
        At = t.sparse_csr_tensor(t.from_numpy(A.indptr.astype(np.int64)),
                                 t.from_numpy(A.indices.astype(np.int64)),
                                 t.from_numpy(A.data), size=A.shape).to(dev)
        bt = t.from_numpy(b).to(dev).reshape(-1, 1)
        dv = (1.0 / t.sqrt(t.from_numpy(A.diagonal()).to(dev).clamp_min(1e-30))
              ).reshape(-1, 1)
        nbt = bt.norm()
        cyc = self._cyc
        mm = lambda X: t.sparse.mm(At, X)
        M = lambda r: dv * cyc((dv * r).squeeze(-1).float()).double().reshape(-1, 1)

        def cg(k=None, test="true"):
            """`test` selects the convergence check: "true" recomputes ||b - A x|| each
            iteration (one extra float64 SpMV), "recursive" tests CG's own residual
            recurrence, "none" runs k iterations without a test."""
            x = t.zeros_like(bt)
            r = bt.clone()
            z = M(r)
            p = z.clone()
            rz = (r * z).sum()
            for i in range(1, (k or MAXIT_GPU) + 1):
                Ap = mm(p)
                den = (p * Ap).sum()
                if not t.isfinite(den) or den.abs() < 1e-30:
                    return None, x
                al = rz / den
                x = x + al * p
                r = r - al * Ap
                if test == "true":
                    if float((bt - mm(x)).norm() / nbt) < tol:
                        return i, x
                elif test == "recursive":
                    if float(r.norm() / nbt) < tol:
                        return i, x
                zn = M(r)
                be = ((r * (zn - z)).sum() / rz.clamp_min(1e-30)).clamp_min(0.)
                p = zn + be * p
                rz = (r * zn).sum()
                z = zn
            return None, x

        # the iteration count always comes from the true residual
        k, xk = cg()
        if k is None:
            x = xk.cpu().numpy().ravel()
            del At
            t.cuda.empty_cache()
            return None, x, float("nan"), float("nan"), float("nan")
        ms_true = _evt(lambda: cg(k, "true"))
        ms_rec = _evt(lambda: cg(k, "recursive"))
        ms_bare = _evt(lambda: cg(k, "none"))
        x = xk.cpu().numpy().ravel()
        del At
        t.cuda.empty_cache()
        return k, x, ms_rec, ms_true, ms_bare

    def free(self):
        self._lv = self._cyc = None
        self.torch.cuda.empty_cache()


def _evt(f, reps=7, warm=3):
    import torch
    for _ in range(warm):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); f(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return min(ts)


# ── driver ───────────────────────────────────────────────────────────────────
def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    tol = arg("--tol", 1e-6)
    arms = [a for a in arg("--arms", ",".join(ALL_ARMS)).split(",") if a in ALL_ARMS]
    maxn = arg("--maxn", 10 ** 9)
    only = set(arg("--only", "").split(",")) - {""}
    outp = ROOT / arg("--out", str(RESULTS / f"residual_{tol:.0e}.json"))
    reps = arg("--reps", 10)
    EPS[0] = arg("--eps", EPS[0])

    mggo = MggoArm() if "mggo" in arms else None
    base = CFG.read_text() if "amgx" in arms else ""
    if "pyamg_sa" in arms or "pyamg_pcg" in arms:
        import pyamg
        print(f"pyamg {pyamg.__version__}")

    print(f"Common stopping rule: ||b - A u|| / ||b|| < {tol:.0e}, float64, on the "
          f"original system.\nNo arm sees a reference solution. arms: {arms}\n")
    hdr = f"{'suite':<17}{'case':<24}{'n':>9} |"
    for a in arms:
        hdr += f"{a:>10}{'ms':>9}{'F1':>7}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            if only and nm not in only:
                continue
            q = PHYS / corpus / f"{nm}.npz"
            if not q.exists():
                continue
            cs = load_case(str(q))
            A = sp.csr_matrix(cs["A"]).astype(np.float64)
            A.sort_indices()
            n = A.shape[0]
            if n > maxn:
                continue
            b = np.asarray(cs["b_ir"], float).ravel()
            nb = float(np.linalg.norm(b))
            ut = spl.splu(sp.csc_matrix(A)).solve(b) * 1e3     # reference (mV) for e_max, F1

            rec = {"suite": label, "case": nm, "n": int(n), "nnz": int(A.nnz),
                   "tol": tol}
            cells = ""
            for a in arms:
                try:
                    if a == "iccg":
                        t0 = time.perf_counter(); Mop = ic0(A).matvec
                        ts = (time.perf_counter() - t0) * 1e3
                        t0 = time.perf_counter()
                        k, x = pcg_to_resid(A, b, Mop, tol, nb)
                        tv = tv_bare = (time.perf_counter() - t0) * 1e3
                    elif a in ("pyamg_sa", "pyamg_pcg"):
                        import pyamg
                        t0 = time.perf_counter()
                        ml = pyamg.smoothed_aggregation_solver(sp.csc_matrix(A))
                        Mop = ml.aspreconditioner(cycle="V").matvec
                        ts = (time.perf_counter() - t0) * 1e3
                        t0 = time.perf_counter()
                        k, x = (stationary_to_resid(A, b, Mop, tol, nb)
                                if a == "pyamg_sa"
                                else pcg_to_resid(A, b, Mop, tol, nb))
                        tv = tv_bare = (time.perf_counter() - t0) * 1e3
                    elif a == "amgx":
                        mtx = MTX / f"{nm}.mtx"
                        if not mtx.exists():
                            raise FileNotFoundError("no .mtx export")
                        sol = WORK / f"resid_{nm}.sol"
                        k = x = None
                        for tt in (tol, tol * 1e-2, tol * 1e-4):
                            k, ts, tv, x = amgx_run(base, tt, mtx, sol, reps)
                            if x.shape[0] == n and relres(A, b, x, nb) < tol:
                                rec.setdefault("amgx_tol_used", tt)
                                break
                            k = None
                        tv_bare = tv
                    else:                                        # mggo
                        ts = mggo.setup(str(q), cs)
                        k, x, tv, tv_true, tv_bare = mggo.solve(A, b, tol, nb)
                        rec.setdefault("mggo_ms_true", tv_true)
                        mggo.free()
                except Exception as exc:
                    rec[a] = {"error": f"{type(exc).__name__}: {str(exc)[:90]}"}
                    cells += f"{'ERR':>10}{'-':>9}{'-':>7}"
                    continue
                if k is None:
                    rec[a] = {"iters": None, "setup_ms": ts,
                              "resid": relres(A, b, x, nb) if x is not None else None}
                    cells += f"{'>cap':>10}{'-':>9}{'-':>7}"
                    continue
                res = relres(A, b, x, nb)
                emax = float(np.abs(x * 1e3 - ut).max())
                try:
                    f1 = _metrics(nm, n, x * 1e3, ut, q, cs, float("nan"))["f1_raster"]
                except Exception:
                    f1 = float("nan")
                rec[a] = {"iters": k, "setup_ms": ts, "solve_ms": tv,
                          "solve_ms_true": rec.pop("mggo_ms_true", tv),
                          "solve_ms_bare": tv_bare, "resid": res, "emax": emax,
                          "f1": f1}
                cells += f"{k:>10}{tv:>9.1f}{f1:>7.3f}"
            rows.append(rec)
            print(f"{label:<17}{nm[:22]:<24}{n:>9,} | {cells}", flush=True)

    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=1))
    summarise(rows, arms, tol)
    print(f"\nwrote {outp}")
    return 0


def gmean(v):
    v = [x for x in v if x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def summarise(rows, arms, tol):
    """Print geometric means of iterations and solve time per arm (arithmetic means
    alongside), then per-design ratios against MGGO-PCG."""
    ok = rows
    print("\n" + "=" * 104)
    print(f"{len(ok)} designs, all arms stopped at ||b-Au||/||b|| < {tol:.0e}, "
          f"hierarchy epsilon = {EPS[0]:g}\n")
    print(f"{'arm':<12}{'conv':>8}{'Iters (GM)':>12}{'Solve ms (GM)':>15}"
          f"{'F1 mean':>9}  |{'AM iters':>10}{'AM ms':>10}{'worst ms':>10}"
          f"{'setup ms':>10}")
    for a in arms:
        got = [r[a] for r in ok if a in r and r[a].get("iters")]
        if not got:
            print(f"{a:<12}{'0/' + str(len(ok)):>8}")
            continue
        g = lambda k: [x[k] for x in got if isinstance(x.get(k), (int, float))
                       and x[k] == x[k]]
        f1s = g("f1")
        print(f"{a:<12}{f'{len(got)}/{len(ok)}':>8}{gmean(g('iters')):>12.2f}"
              f"{gmean(g('solve_ms')):>15.2f}"
              + (f"{np.mean(f1s):>9.3f}" if f1s else f"{'-':>9}")
              + f"  |{np.mean(g('iters')):>10.2f}{np.mean(g('solve_ms')):>10.2f}"
              f"{max(g('solve_ms')):>10.2f}{np.mean(g('setup_ms')):>10.1f}")

    # paired per-design ratios against MGGO-PCG
    mine = {r["case"]: r["mggo"] for r in ok if r.get("mggo", {}).get("iters")}
    if mine and len(arms) > 1:
        print(f"\n{'vs MGGO-PCG':<14}{'n':>4}{'GM speedup':>12}{'GM iter ratio':>15}"
              f"{'we are faster on':>18}")
        for a in arms:
            if a == "mggo":
                continue
            pair = [(r[a], mine[r["case"]]) for r in ok
                    if a in r and r[a].get("iters") and r["case"] in mine]
            if not pair:
                continue
            sp = [x["solve_ms"] / y["solve_ms"] for x, y in pair]
            ir = [x["iters"] / y["iters"] for x, y in pair]
            print(f"{a:<14}{len(pair):>4}{gmean(sp):>11.2f}x{gmean(ir):>14.2f}x"
                  f"{sum(s > 1 for s in sp):>13}/{len(pair)}")
    print("\nF1 is the rasterised hotspot metric against a float64 SuperLU reference. "
          "Every arm that\nreaches this bar has solved the system, so F1 saturates and "
          "the table separates arms on cost.")


if __name__ == "__main__":
    sys.exit(main() or 0)
