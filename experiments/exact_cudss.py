#!/usr/bin/env python3
"""NVIDIA cuDSS on the evaluation panel: analysis, factorisation and solve times.

Each phase is the minimum over --reps runs; error and F1 are measured against a float64
SuperLU solve. Reads data/physics_cache/; writes results/cudss.json. Needs cuDSS and the
nvmath package.

Usage:  python experiments/exact_cudss.py --reps 7
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from mggo.graph import load_case
from mggo.panel import SUITES, PHYS
from mggo.evaluation import _metrics

from nvmath.sparse.advanced import DirectSolver, DirectSolverOptions
from mggo.config import RESULTS

# shipped inside the nvidia-cudss-cu12 wheel
_MT_CANDIDATES = [
    Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu12/lib"
    / "libcudss_mtlayer_gomp.so.0",
]
BAR = 0.1


def mt_lib():
    for p in _MT_CANDIDATES:
        if p.exists():
            return str(p)
    import glob
    hits = glob.glob(str(Path(sys.prefix) / "**/libcudss_mtlayer_gomp.so*"),
                     recursive=True)
    return hits[0] if hits else None


def to_gpu_csr(A, dev="cuda"):
    A = sp.csr_matrix(A).astype(np.float64)
    A.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(A.indptr.astype(np.int32), device=dev),
        torch.as_tensor(A.indices.astype(np.int32), device=dev),
        torch.as_tensor(A.data, device=dev), size=A.shape)


def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    reps = arg("--reps", 7)
    only = set(arg("--only", "").split(",")) - {""}
    outp = Path(arg("--out", str(RESULTS / "cudss.json")))
    dev = "cuda"

    mt = None if "--no-mt" in sys.argv else mt_lib()
    opts = DirectSolverOptions(multithreading_lib=mt) if mt else None
    print("NVIDIA cuDSS on the 49-design panel, phases separated.")
    print(f"multithreading layer: {mt or 'NONE (host work will be single-threaded)'}")
    print(f"min of {reps} reps per phase, explicit sync around each; float64.\n")
    hdr = (f"{'suite':<18}{'case':<24}{'n':>9} | {'analysis':>10}{'factor':>9}"
           f"{'setup':>9}{'solve':>8} | {'e_max mV':>10}{'F1':>7}")
    print(hdr); print("-" * len(hdr))

    rows = []
    for label, corpus, _tech, _v, _ref, names in SUITES:
        for nm in names:
            if only and nm not in only:
                continue
            q = PHYS / corpus / f"{nm}.npz"
            cs = load_case(str(q))
            A = sp.csr_matrix(cs["A"]).astype(np.float64)
            b = np.asarray(cs["b_ir"], float).ravel()
            n = A.shape[0]
            ut = spl.splu(sp.csc_matrix(A)).solve(b) * 1e3   # float64 reference

            At = to_gpu_csr(A, dev)
            bt = torch.as_tensor(b, device=dev)

            t_an = t_fa = t_so = float("nan")
            emax = f1 = float("nan")
            try:
                # ---- analysis: fresh solver each rep (a plan cannot be redone)
                ts = []
                for _ in range(reps):
                    s = DirectSolver(At, bt, options=opts)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    s.plan()
                    torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
                    if ts[-1] == min(ts):
                        keep, s = s, None
                        solver = keep
                    else:
                        s.free()
                t_an = min(ts) * 1e3

                # ---- factorisation and solve on the kept plan, warmed then min-of-N
                solver.factorize()
                x = solver.solve()
                torch.cuda.synchronize()

                ts = []
                for _ in range(reps):
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    solver.factorize()
                    torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
                t_fa = min(ts) * 1e3

                ts = []
                for _ in range(reps):
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    x = solver.solve()
                    torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
                t_so = min(ts) * 1e3

                xn = (x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)).ravel()
                xn = xn * 1e3
                emax = float(np.abs(xn - ut).max())
                try:
                    f1 = _metrics(nm, n, xn, ut, q, cs, float("nan"))["f1_raster"]
                except Exception:
                    f1 = float("nan")
                solver.free()
            except Exception as exc:
                print(f"{label:<18}{nm[:22]:<24}{n:>9,} |  FAILED  "
                      f"{type(exc).__name__}: {str(exc)[:60]}", flush=True)
                del At, bt
                torch.cuda.empty_cache()
                continue

            setup = t_an + t_fa
            rows.append({"suite": label, "case": nm, "n": int(n),
                         "analysis_ms": t_an, "factor_ms": t_fa,
                         "setup_ms": setup, "solve_ms": t_so,
                         "emax_mV": emax, "f1": f1})
            print(f"{label:<18}{nm[:22]:<24}{n:>9,} | {t_an:>10.1f}{t_fa:>9.1f}"
                  f"{setup:>9.1f}{t_so:>8.2f} | {emax:>10.2e}{f1:>7.3f}", flush=True)
            del At, bt
            torch.cuda.empty_cache()

    if not rows:
        print("no successful measurements"); return 1

    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=1))

    print("\n" + "=" * len(hdr))
    print(f"{'suite':<18}{'#':>4}{'analysis':>11}{'factor':>9}{'setup':>9}"
          f"{'solve':>8}{'F1':>8}   (means, ms)")
    for label, _c, _t, _v, _r, _n in SUITES:
        d = [r for r in rows if r["suite"] == label]
        if not d:
            continue
        print(f"{label:<18}{len(d):>4}{np.mean([r['analysis_ms'] for r in d]):>11.1f}"
              f"{np.mean([r['factor_ms'] for r in d]):>9.1f}"
              f"{np.mean([r['setup_ms'] for r in d]):>9.1f}"
              f"{np.mean([r['solve_ms'] for r in d]):>8.2f}"
              f"{np.nanmean([r['f1'] for r in d]):>8.3f}")
    print("-" * 68)
    print(f"{'All':<18}{len(rows):>4}{np.mean([r['analysis_ms'] for r in rows]):>11.1f}"
          f"{np.mean([r['factor_ms'] for r in rows]):>9.1f}"
          f"{np.mean([r['setup_ms'] for r in rows]):>9.1f}"
          f"{np.mean([r['solve_ms'] for r in rows]):>8.2f}"
          f"{np.nanmean([r['f1'] for r in rows]):>8.3f}")
    an = np.mean([r["analysis_ms"] for r in rows])
    se = np.mean([r["setup_ms"] for r in rows])
    print(f"\nanalysis is {an:.1f} ms of the {se:.1f} ms setup mean "
          f"({100*an/se:.1f}%); it depends only on the sparsity pattern, so an ECO that "
          f"changes\nresistances but not topology pays only "
          f"{np.mean([r['factor_ms'] for r in rows]):.1f} ms of refactorisation plus "
          f"{np.mean([r['solve_ms'] for r in rows]):.2f} ms of solve.")
    print(f"worst-case e_max {max(r['emax_mV'] for r in rows):.2e} mV "
          f"(bar is {BAR} mV)")
    print(f"\n-> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
