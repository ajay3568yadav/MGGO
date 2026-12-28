#!/usr/bin/env python3
"""MGGO-PCG iterations and time at the 0.1 mV accuracy bar.

For each configuration in CONFIGS, counts the iterations until max |u - u_ref| < 0.1 mV
(u_ref: float64 SuperLU) and times that many iterations. Reads data/physics_cache/, the basis
design's hierarchy in data/hier_evo/ and the checkpoint; writes results/accuracy_bar_mggo.json.

Usage:  python experiments/accuracy_bar_mggo.py --cap 4096
"""
from __future__ import annotations
import json, sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, torch

from mggo.features import build_cached, to_device
from mggo.graph import load_case
from mggo.panel import SUITES
from mggo.solver.classical import cast_levels
from mggo.solver.classical import _mm
from mggo.evaluation import load_arm, _metrics
from mggo.solver.truncation import truncate_levels, coarse_inverse
from mggo.solver.lowrank import fit_basis, LowRankCycle
from mggo.solver.graph_capture import GraphedCycle
from mggo.solver.fast_cycle import FastCycle
from mggo.hierarchy.gpu import build_hierarchy_and_item
from mggo.config import RESULTS, ROOT

PHYS, HIER = ROOT / "data/physics_cache", ROOT / "data/hier_evo"
BASIS = ("tech_real_nangate45", "nangate45_aes_reg")
BAR, MAXIT = 0.1, 200
CONFIGS = [(2, 2, 2)]                     # (n_cycles, n_smooth, rank), the deployed one


def evt(f, reps=7, warm=3):
    for _ in range(warm): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); f(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return min(ts)


@torch.no_grad()
def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    CAP = arg("--cap", 4096)
    dev = "cuda"
    got, _ = load_arm("ng45_coarse_ft"); mg = got[0].eval()

    # channel basis, one per configuration (it depends on the cycle's slot usage)
    QB = {}
    for (nc, ns, R) in CONFIGS:
        mg.n_cycles, mg.n_smooth = nc, ns
        bi = to_device(build_cached(str(PHYS/BASIS[0]/f"{BASIS[1]}.npz"),
                                    str(HIER/BASIS[0]/f"{BASIS[1]}.npz")), dev)
        blv = truncate_levels(list(bi["levels"]), CAP)
        QB[(nc, ns, R)] = fit_basis(mg, blv, mg.encode(blv), n_probe=6, rmax=R)[0]
        del bi, blv; torch.cuda.empty_cache()

    print(f"MGGO solve on the 49-design panel, optimised path, cap={CAP}")
    print(f"stopping rule: e_max < {BAR} mV against a float64 SuperLU reference\n")
    rows = {c: [] for c in CONFIGS}
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            q = PHYS / corpus / f"{nm}.npz"
            cs = load_case(str(q)); A = sp.csc_matrix(cs["A"]).astype(np.float64)
            n = A.shape[0]
            ut = spl.splu(A).solve(np.asarray(cs["b_ir"], float).ravel()) * 1e3
            item = build_hierarchy_and_item(str(q), stop_below=CAP, case=cs)
            i64 = cast_levels(to_device(item, dev), torch.float64)
            i32 = to_device(item, dev)
            lv64 = truncate_levels(list(i64["levels"]), CAP)
            lv32 = truncate_levels(list(i32["levels"]), CAP)
            for L in (lv64, lv32):
                if L[-1].get("Ainv") is None:
                    inv = coarse_inverse(L[-1])
                    if inv is not None: L[-1]["Ainv"] = inv
            A0 = lv64[0]["Ahat"]["csr"]
            b = i64["b_hat"].reshape(-1, 1); dv = i64["dinv_sqrt"].reshape(-1, 1)
            ut_g = torch.as_tensor(ut, device=dev, dtype=torch.float64).reshape(-1, 1)
            line = f"  {nm[:26]:<28}{n:>9,}"
            for cfg in CONFIGS:
                nc, ns, R = cfg
                mg.n_cycles, mg.n_smooth = nc, ns
                try:
                    # k-major sliced-ELL kernels, the path setup_solve.py uses by default
                    cyc = GraphedCycle(
                        FastCycle.from_lowrank(
                            LowRankCycle.from_model(mg, lv32, QB[cfg][:, :R])), n, dev)
                    M = lambda r: cyc(r.squeeze(-1).float()).double().reshape(-1, 1)
                    # With k given, run k iterations without the error test (this is timed).
                    def cg(k=None):
                        x = torch.zeros_like(b); r = b.clone()
                        z = M(r); p = z.clone(); rz = (r*z).sum()
                        for i in range(1, (k or MAXIT)+1):
                            Ap = _mm(A0, p); den = (p*Ap).sum()
                            if not torch.isfinite(den) or den.abs() < 1e-30: return None, x
                            al = rz/den; x = x+al*p; r = r-al*Ap
                            if k is None and float(((x*dv)*1e3-ut_g).abs().max()) < BAR:
                                return i, x
                            zn = M(r); be = ((r*(zn-z)).sum()/rz.clamp_min(1e-30)).clamp_min(0.)
                            p = zn+be*p; rz = (r*zn).sum(); z = zn
                        return None, x
                    k, xk = cg()
                    if k is None:
                        rows[cfg].append(dict(suite=label, case=nm, n=int(n), it=None,
                                              ms=float("nan"), f1=0.0, emax=float("inf")))
                        line += "   diverged"; del cyc; continue
                    ms = evt(lambda: cg(k))
                    up = (xk*dv).cpu().numpy().ravel()*1e3
                    emax = float(np.abs(up-ut).max())
                    try: f1 = _metrics(nm, n, up, ut, q, cs, float("nan"))["f1_raster"]
                    except Exception: f1 = float("nan")
                    rows[cfg].append(dict(suite=label, case=nm, n=int(n), it=k, ms=ms,
                                          f1=f1, emax=emax))
                    line += f"  |{k:>3}it{ms:>7.2f}ms"
                    del cyc
                except Exception as exc:
                    rows[cfg].append(dict(suite=label, case=nm, n=int(n), it=None,
                                          ms=float("nan"), f1=0.0, emax=float("inf")))
                    line += f"   ERR {type(exc).__name__}"
                torch.cuda.empty_cache()
            print(line, flush=True)
            del i64, i32, lv64, lv32; torch.cuda.empty_cache()

    print("\n" + "=" * 86)
    for cfg in CONFIGS:
        v = [r for r in rows[cfg] if r["it"]]
        nc, ns, R = cfg
        print(f"\nconfiguration: {nc} cycles, {ns} smooth, rank {R}   "
              f"({len(v)}/{len(rows[cfg])} converged)")
        print(f"  {'suite':<20}{'#':>4}{'iters':>8}{'solve ms':>10}{'F1 mean':>9}{'F1 min':>8}")
        for label, _c, _t, _vv, _r, _n in SUITES:
            d = [r for r in v if r["suite"] == label]
            if not d: continue
            f = lambda k: float(np.mean([r[k] for r in d]))
            print(f"  {label:<20}{len(d):>4}{f('it'):>8.2f}{f('ms'):>10.2f}"
                  f"{f('f1'):>9.3f}{min(r['f1'] for r in d):>8.3f}")
        f = lambda k: float(np.mean([r[k] for r in v]))
        print(f"  {'-'*57}")
        print(f"  {'All':<20}{len(v):>4}{f('it'):>8.2f}{f('ms'):>10.2f}"
              f"{f('f1'):>9.3f}{min(r['f1'] for r in v):>8.3f}")
        print(f"  worst e_max {max(r['emax'] for r in v):.4f} mV")
        gm = lambda k: float(np.exp(np.mean(np.log([r[k] for r in v]))))
        print(f"  geometric means: {gm('it'):.2f} iterations, {gm('ms'):.2f} ms solve")
    (RESULTS / "accuracy_bar_mggo.json").write_text(
        json.dumps({f"{c[0]}c{c[1]}s_r{c[2]}": rows[c] for c in CONFIGS}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
