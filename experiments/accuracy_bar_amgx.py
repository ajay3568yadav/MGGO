#!/usr/bin/env python3
"""AmgX iterations and time at the 0.1 mV accuracy bar.

For each panel design, tries the tolerances in TOLS from loosest to tightest and
keeps the first solution within 0.1 mV of a float64 SuperLU solve. Needs the patched
amgx_capi (third_party/amgx_capi.patch) and the files from data_prep/export_amgx.py; reads
data/physics_cache/ and writes results/accuracy_bar_amgx.json.

Usage:  python experiments/accuracy_bar_amgx.py --reps 10
"""
from __future__ import annotations
import json, os, re, subprocess, sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl

from mggo.graph import load_case
from mggo.panel import SUITES, PHYS
from mggo.evaluation import _metrics
from mggo.config import AMGX_CFG, AMGX_MTX, AMGX_ROOT, AMGX_WORK, RESULTS

AMGX, MTX, WORK, CFG = AMGX_ROOT, AMGX_MTX, AMGX_WORK, AMGX_CFG
WORK.mkdir(parents=True, exist_ok=True)
TOLS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)          # loosest first
BAR = 0.1                                      # mV, on max |u - u_ref|


def run(cf, mtx, sol, reps):
    r = subprocess.run(
        [str(AMGX / "examples/amgx_capi"), "-m", str(mtx), "-c", str(cf),
         "-r", str(reps), "-sol", str(sol)],
        capture_output=True, text=True, timeout=1800,
        env=dict(os.environ, LD_LIBRARY_PATH=str(AMGX),
                 CUDA_VISIBLE_DEVICES=os.environ.get("AMGX_GPU", "0")))
    o = r.stdout
    m = re.search(r"AMGXRESULT iters=(\d+)", o)
    st = re.findall(r"^setup:\s+([\d.eE+-]+) s", o, re.M)
    sv = re.findall(r"^solve:\s+([\d.eE+-]+) s", o, re.M)
    if not (m and st and sv):
        raise RuntimeError("unparsable amgx output")
    # the LAST repetition is the warm one
    return int(m.group(1)), float(st[-1]) * 1e3, float(sv[-1]) * 1e3


def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    reps = arg("--reps", 10)
    base = CFG.read_text()
    print("AmgX, warm timing and stopped at the 0.1 mV physical bar.\n")
    hdr = (f"{'suite':<18}{'case':<24}{'n':>9} | {'tol':>8}{'it':>4}{'setup':>8}"
           f"{'solve':>8}{'F1':>7}{'e_max':>10}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            mtx = MTX / f"{nm}.mtx"
            q = PHYS / corpus / f"{nm}.npz"
            if not mtx.exists(): continue
            cs = load_case(str(q)); A = sp.csc_matrix(cs["A"]).astype(np.float64)
            ut = spl.splu(A).solve(np.asarray(cs["b_ir"], float).ravel()) * 1e3
            got = None
            for tol in TOLS:
                txt = re.sub(r'"tolerance"\s*:\s*[\deE.+-]+', f'"tolerance" : {tol}', base)
                txt = re.sub(r'"max_iters"\s*:\s*\d+(?=[^}]*"scope"\s*:\s*"main")',
                             '"max_iters": 500', txt)
                cf = WORK / f"fair_{tol}.json"; cf.write_text(txt)
                sol = WORK / f"fair_{nm}.sol"
                try:
                    it, st, sv = run(cf, mtx, sol, reps)
                except Exception:
                    continue
                if not sol.exists(): continue
                x = np.loadtxt(sol) * 1e3
                if x.shape[0] != ut.shape[0]: continue
                emax = float(np.abs(x - ut).max())
                if emax < BAR:
                    try: f1 = _metrics(nm, A.shape[0], x, ut, q, cs, float("nan"))["f1_raster"]
                    except Exception: f1 = float("nan")
                    got = dict(suite=label, case=nm, n=int(A.shape[0]), tol=tol,
                               iters=it, setup_ms=st, solve_ms=sv, f1=f1, emax=emax)
                    break
            if got is None:
                print(f"{label:<18}{nm[:22]:<24}{A.shape[0]:>9,} |  none reached the bar")
                continue
            rows.append(got)
            print(f"{label:<18}{nm[:22]:<24}{got['n']:>9,} | {got['tol']:>8.0e}"
                  f"{got['iters']:>4}{got['setup_ms']:>8.1f}{got['solve_ms']:>8.2f}"
                  f"{got['f1']:>7.3f}{got['emax']:>10.4f}", flush=True)
    if not rows: return 1
    (RESULTS / "accuracy_bar_amgx.json").write_text(json.dumps(rows, indent=1))
    print("\n" + "=" * len(hdr))
    print(f"{'suite':<18}{'#':>4}{'iters':>8}{'setup ms':>10}{'solve ms':>10}{'F1':>8}")
    for label, _c, _t, _v, _r, _n in SUITES:
        d = [r for r in rows if r["suite"] == label]
        if not d: continue
        f = lambda k: float(np.mean([r[k] for r in d]))
        print(f"{label:<18}{len(d):>4}{f('iters'):>8.2f}{f('setup_ms'):>10.1f}"
              f"{f('solve_ms'):>10.2f}{f('f1'):>8.3f}")
    f = lambda k: float(np.mean([r[k] for r in rows]))
    print("-" * 58)
    print(f"{'All':<18}{len(rows):>4}{f('iters'):>8.2f}{f('setup_ms'):>10.1f}"
          f"{f('solve_ms'):>10.2f}{f('f1'):>8.3f}")
    print(f"\nreached the bar on {len(rows)}/49; worst e_max "
          f"{max(r['emax'] for r in rows):.4f} mV; worst F1 "
          f"{min(r['f1'] for r in rows):.3f}")
    gm = lambda k: float(np.exp(np.mean(np.log([r[k] for r in rows]))))
    print(f"geometric means: {gm('iters'):.2f} iterations, {gm('solve_ms'):.2f} ms solve")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
