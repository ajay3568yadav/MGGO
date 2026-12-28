#!/usr/bin/env python3
"""Build the paper's tables from the per-design result files.

Usage:  python experiments/make_tables.py                               # your runs (results/)
        python experiments/make_tables.py --results results/reference   # reference runs
A table is skipped when its result files are absent.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from mggo.config import RESULTS, ROOT

SUITES = ["ICCAD'23 hidden", "Topology holdout", "ASAP7", "SkyWater130HD", "IBM PG",
          "GF180MCU", "IHP SG13G2"]


def mean(v):
    return float(np.mean(v))


def gmean(v):
    return float(np.exp(np.mean(np.log(v))))


def exponent(n, t):
    """alpha of the power law t = c n^alpha, fitted in log-log space."""
    return float(np.polyfit(np.log(n), np.log(t), 1)[0])


def transfer(single, captured):
    print("\nZero-shot technology transfer (times in ms, arithmetic means)")
    print(f"{'Suite':<20}{'#':>3} | {'single setup':>13}{'solve':>7} |"
          f"{'captured setup':>15}{'solve':>7} |{'F1':>7}")
    for suite in SUITES + ["Mean"]:
        s = [r for r in single if suite in ("Mean", r["suite"])]
        c = [r for r in captured if suite in ("Mean", r["suite"])]
        print(f"{suite:<20}{len(s):>3} | {mean([r['m_setup'] for r in s]):>13.1f}"
              f"{mean([r['m_solve'] for r in s]):>7.2f} |"
              f"{mean([r['m_setup'] for r in c]):>15.1f}{mean([r['m_solve'] for r in c]):>7.2f} |"
              f"{mean([r['f1'] for r in s]):>7.3f}")


def exact(data):
    print("\nExact solvers versus MGGO (geometric means, ms; alpha: t ~ n^alpha)")
    print(f"{'Method':<16}{'Setup':>9}{'Solve':>9}{'alpha setup':>13}{'alpha solve':>13}")

    def row(name, rows, setup, solve, solved=None):
        solved = solved if solved is not None else rows
        n = [r["n"] for r in rows]
        s = f"{gmean([r[setup] for r in rows]):>9.1f}" if setup else f"{'--':>9}"
        a = f"{exponent(n, [r[setup] for r in rows]):>13.2f}" if setup else f"{'--':>13}"
        print(f"{name:<16}{s}{gmean([r[solve] for r in solved]):>9.2f}{a}"
              f"{exponent(n, [r[solve] for r in rows]):>13.2f}")

    if "ngspice" in data:
        # mean over the designs ngspice finishes; the fit uses all, unfinished at the limit
        done = [r for r in data["ngspice"] if r["completed"]]
        row(f"ngspice ({len(done)})", data["ngspice"], None, "solve_ms", done)
    for name, key, setup, solve in [("cuDSS", "cudss", "setup_ms", "solve_ms"),
                                    ("SuperLU", "superlu", "setup_ms", "solve_ms"),
                                    ("MGGO single", "setup_solve_single", "m_setup", "m_solve"),
                                    ("MGGO captured", "setup_solve_captured", "m_setup", "m_solve")]:
        if key in data:
            row(name, data[key], setup, solve)


def iterative(rows):
    print("\nIterative solvers at relative residual 1e-6 (geometric means over converged designs)")
    print(f"{'Method':<12}{'designs':>9}{'Iters':>9}{'Solve ms':>11}{'F1 mean':>9}")
    for name, key in [("ICCG", "iccg"), ("PyAMG-SA", "pyamg_sa"), ("PyAMG-PCG", "pyamg_pcg"),
                      ("AmgX", "amgx"), ("MGGO", "mggo")]:
        v = [r[key] for r in rows if r.get(key, {}).get("iters")]
        if v:
            print(f"{name:<12}{len(v):>9}{gmean([x['iters'] for x in v]):>9.2f}"
                  f"{gmean([x['solve_ms'] for x in v]):>11.2f}{mean([x['f1'] for x in v]):>9.3f}")


def accuracy_bar(mggo, amgx):
    ours = mggo["2c2s_r2"]
    print("\nMGGO versus AmgX at a 0.1 mV accuracy bar (geometric means)")
    for name, v, it, ms in [("MGGO", ours, "it", "ms"), ("AmgX", amgx, "iters", "solve_ms")]:
        print(f"{name:<12}iterations {gmean([r[it] for r in v]):>5.1f}   "
              f"solve {gmean([r[ms] for r in v]):>5.2f} ms")


def ablation(files):
    runs = []
    for f in files:
        d = json.loads(f.read_text())
        runs.append(((d["config"]["channels"], d["config"]["cycles"], d["config"]["rank"]),
                     d["rows"]))

    def stats(rows, arm):
        v = [r["arms"][arm] for r in rows if r["arms"].get(arm, {}).get("it")]
        return (mean([x["it"] for x in v]), mean([x["ms"] for x in v]),
                mean([x["f1"] for x in v]), mean([x["mae"] for x in v]),
                max(x["emax"] for x in v))

    deployed = [rows for key, rows in runs if key == (64, 2, 2)]
    if deployed:
        print("\nDissection at C=64, 2 cycles, rank 2 (solve ms; MAE and e_max in mV)")
        print(f"{'Arm':<10}{'Iters':>7}{'Solve':>7}{'F1':>7}{'MAE':>7}{'e_max':>7}")
        for arm in ("AMG", "MGGO", "MG-PCG", "MGGO-PCG"):
            it, ms, f1, mae, emax = stats(deployed[0], arm)
            print(f"{arm:<10}{it:>7.2f}{ms:>7.2f}{f1:>7.3f}{mae:>7.3f}{emax:>7.1f}")
    print("\nChannel width, fold rank and cycle depth (MGGO-PCG)")
    print(f"{'C / cyc / r':<14}{'Iters':>7}{'Solve':>7}{'F1':>7}{'MAE':>7}")
    for (c, cyc, r), rows in sorted(runs, key=lambda x: (-x[0][0], x[0][1], x[0][2])):
        it, ms, f1, mae, _ = stats(rows, "MGGO-PCG")
        print(f"{f'{c} / {cyc} / {r}':<14}{it:>7.2f}{ms:>7.2f}{f1:>7.3f}{mae:>7.3f}")


def iccad(rows):
    print("\nICCAD 2023 hidden testcases (e_avg in mV, RT in s, solve only)")
    print(f"{'Testcase':<12}{'e_avg':>9}{'F1':>7}{'RT':>8}")
    for r in rows:
        print(f"{r['case']:<12}{r['e_avg']:>9.4f}{r['f1']:>7.3f}{r['solve_ms'] / 1e3:>8.3f}")
    print(f"{'Mean':<12}{mean([r['e_avg'] for r in rows]):>9.4f}"
          f"{mean([r['f1'] for r in rows]):>7.3f}{mean([r['solve_ms'] for r in rows]) / 1e3:>8.3f}")


def main():
    args = sys.argv[1:]
    folder = ROOT / args[args.index("--results") + 1] if "--results" in args else RESULTS
    data = {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")
            if not p.stem.startswith("ablation_")}
    ablations = sorted(folder.glob("ablation_*.json"))
    if not data and not ablations:
        print(f"no result files in {folder}")
        return 1

    if "iccad" in data:
        iccad(data["iccad"])
    if "setup_solve_single" in data and "setup_solve_captured" in data:
        transfer(data["setup_solve_single"], data["setup_solve_captured"])
    if any(k in data for k in ("ngspice", "cudss", "superlu")):
        exact(data)
    if "residual_1e-06" in data:
        iterative(data["residual_1e-06"])
    if "accuracy_bar_mggo" in data and "accuracy_bar_amgx" in data:
        accuracy_bar(data["accuracy_bar_mggo"], data["accuracy_bar_amgx"])
    if ablations:
        ablation(ablations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
