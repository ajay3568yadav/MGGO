#!/usr/bin/env python3
"""MGGO-PCG setup and solve time on the 49-design panel.

Gives the zero-shot transfer table and the MGGO rows of the exact-solver table.
Solve stops when max |u - u_ref| < 0.1 mV, where u_ref is a float64 SuperLU solve.

    MGGO_STAB=0 MGGO_CUDA_GRAPH=0 python experiments/setup_solve.py     # "single" columns
    MGGO_STAB=0 MGGO_CUDA_GRAPH=1 python experiments/setup_solve.py     # "captured" columns
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, torch

from mggo.features import build_cached, to_device
from mggo.graph import load_case
from mggo.panel import SUITES
from mggo.solver.classical import _mm
from mggo.evaluation import load_arm, _metrics
from mggo.solver.truncation import truncate_levels, coarse_inverse
from mggo.solver.lowrank import fit_basis, LowRankCycle
from mggo.hierarchy.gpu import build_hierarchy_and_item
from mggo.solver.graph_capture import maybe_graph
from mggo.solver.fast_cycle import FastCycle
from mggo.config import RESULTS, ROOT

PHYS, HIER = ROOT / "data/physics_cache", ROOT / "data/hier_evo"
BASIS = ("tech_real_nangate45", "nangate45_aes_reg")
BAR, MAXIT = 0.1, 200


def evt(f, reps=7, warm=3):
    for _ in range(warm): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); f(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return min(ts)


def _coarse(levels):
    """Attach the dense inverse of the coarsest level."""
    L = levels[-1]
    if L.get("Ainv") is None:
        inv = coarse_inverse(L)
        if inv is not None: L["Ainv"] = inv
    return levels


@torch.no_grad()
def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    CAP = arg("--cap", 4096)                 # largest level solved directly
    NCYC = arg("--cycles", 2); RANK = arg("--rank", 2)
    NSM = arg("--smooth", 2)
    FAST = bool(arg("--fast", 1))            # k-major sliced-ELL kernels
    captured = os.environ.get("MGGO_CUDA_GRAPH", "0") not in ("0", "false", "")
    name = "setup_solve_captured.json" if captured else "setup_solve_single.json"
    out = Path(arg("--out", str(RESULTS / name)))
    dev = "cuda"

    got, _ = load_arm("ng45_coarse_ft"); mg = got[0].eval()
    mg.n_cycles = NCYC; mg.n_smooth = NSM
    bi = to_device(build_cached(str(PHYS/BASIS[0]/f"{BASIS[1]}.npz"),
                                str(HIER/BASIS[0]/f"{BASIS[1]}.npz")), dev)
    blv = truncate_levels(list(bi["levels"]), CAP)
    Q, _ = fit_basis(mg, blv, mg.encode(blv), n_probe=6, rmax=RANK)
    del bi, blv; torch.cuda.empty_cache()

    # warm the context so the first design is not charged for one-time init
    wq = PHYS / SUITES[0][1] / f"{SUITES[0][5][0]}.npz"
    wc = load_case(str(wq))
    for _ in range(2):
        wi = build_hierarchy_and_item(str(wq), stop_below=CAP, case=wc)
        wd = to_device(wi, dev)
        LowRankCycle.from_model(mg, _coarse(truncate_levels(list(wd["levels"]), CAP)),
                                Q[:, :RANK])
    del wc, wi, wd; torch.cuda.empty_cache()

    per_suite, rows = {}, []
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            q = PHYS / corpus / f"{nm}.npz"
            cs = load_case(str(q)); A = sp.csc_matrix(cs["A"]).astype(np.float64)
            n = A.shape[0]
            ut = spl.splu(A).solve(np.asarray(cs["b_ir"], float).ravel()) * 1e3
            try:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                item = build_hierarchy_and_item(str(q), stop_below=CAP, case=cs)
                if item is None: raise RuntimeError("hierarchy build failed")
                # CG needs float64 only for the finest operator, the right-hand side
                # and the Jacobi scaling; the hierarchy stays in float32.
                i32 = to_device(item, dev)
                lv32 = _coarse(truncate_levels(list(i32["levels"]), CAP))
                _c0 = lv32[0]["Ahat"]["csr"]
                A0_64 = torch.sparse_csr_tensor(
                    _c0.crow_indices(), _c0.col_indices(),
                    _c0.values().double(), size=_c0.shape)
                b64 = i32["b_hat"].double()
                dv64 = i32["dinv_sqrt"].double()
                lrc = LowRankCycle.from_model(mg, lv32, Q[:, :RANK])
                if FAST:
                    lrc = FastCycle.from_lowrank(lrc)
                lrc, _graphed = maybe_graph(lrc, lv32[0]["n"], dev)
                torch.cuda.synchronize()
                setup = (time.perf_counter() - t0) * 1e3

                A0 = A0_64
                b = b64.reshape(-1, 1); dv = dv64.reshape(-1, 1)
                M = lambda r: lrc(r.squeeze(-1).float()).double().reshape(-1, 1)
                def cg(k=None):
                    x = torch.zeros_like(b); r = b.clone()
                    z = M(r); p = z.clone(); rz = (r*z).sum()
                    for i in range(1, (k or MAXIT)+1):
                        Ap = _mm(A0, p); den = (p*Ap).sum()
                        if not torch.isfinite(den) or den.abs() < 1e-30: return None, x
                        al = rz/den; x = x+al*p; r = r-al*Ap
                        if k is None:
                            u = (x*dv).cpu().numpy().ravel()*1e3
                            if not np.isfinite(u).all(): return None, x
                            if np.abs(u-ut).max() < BAR: return i, x
                        zn = M(r); be = ((r*(zn-z)).sum()/rz.clamp_min(1e-30)).clamp_min(0.)
                        p = zn+be*p; rz = (r*zn).sum(); z = zn
                    return None, x
                k, xk = cg()
                solve = evt(lambda: cg(k)) if k else float("nan")
                up = (xk*dv).cpu().numpy().ravel()*1e3
                emax = float(np.abs(up-ut).max())
                try: f1 = _metrics(nm, n, up, ut, q, cs, float("nan"))["f1_raster"]
                except Exception: f1 = float("nan")
                del i32, lv32, lrc, A0_64, b64, dv64
            except Exception as exc:
                print(f"  !! {nm}: {type(exc).__name__}: {str(exc)[:70]}", flush=True)
                torch.cuda.empty_cache(); continue
            torch.cuda.empty_cache()
            rows.append(dict(suite=label, case=nm, n=int(n), m_setup=setup,
                             m_solve=solve, it=k, emax=emax, f1=f1))
            print(f"  . {nm[:26]:<28}{n:>9,}  setup {setup:>8.1f}  solve {solve:>7.2f}",
                  flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    done = [r["it"] for r in rows if r["it"]]
    print(f"\n{len(done)}/{len(rows)} converged; mean setup {mean('m_setup'):.1f} ms, "
          f"mean solve {mean('m_solve'):.2f} ms, mean F1 {mean('f1'):.3f}, "
          f"mean iterations {np.mean(done):.2f}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
