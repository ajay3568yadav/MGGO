#!/usr/bin/env python3
"""Lay out the ICCAD 2023 contest cases under data/normalized/.

Copies each real case's netlist and maps to contest_real/{train,test_hidden}/<case>/ and
each synthetic netlist to contest_synthetic/<case>/. The hidden cases hold the golden
IR-drop maps that the testcase experiment scores against.

Usage:  python data_prep/normalize_contest.py [--src <contest benchmarks folder>]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from mggo.config import ROOT

SRC = ROOT / "data/raw/iccad2023_contest_source/benchmarks"
OUT = ROOT / "data/normalized/contest_real"
SYNTHETIC = ROOT / "data/normalized/contest_synthetic"

# split -> (source folder, cases)
SPLITS = {
    "test_hidden": ("hidden-real-circuit-data", [7, 8, 9, 10, 13, 14, 15, 16, 19, 20]),
    "train": ("real-circuit-data", [1, 2, 3, 4, 5, 6, 11, 12, 17, 18]),
}
FILES = {  # source name -> name under data/normalized/
    "netlist.sp": "netlist.sp",
    "ir_drop_map.csv": "ir_drop_groundtruth.csv",
    "current_map.csv": "current_map.csv",
    "eff_dist_map.csv": "eff_dist_map.csv",
    "pdn_density.csv": "pdn_density_map.csv",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC, help="contest benchmarks folder")
    args = ap.parse_args()

    missing = []
    for split, (folder, numbers) in SPLITS.items():
        for k in numbers:
            src = args.src / folder / f"testcase{k}"
            dst = OUT / split / f"testcase{k}"
            if not src.is_dir():
                missing.append(str(src))
                continue
            dst.mkdir(parents=True, exist_ok=True)
            for name, new_name in FILES.items():
                if (src / name).exists():
                    shutil.copy2(src / name, dst / new_name)
                else:
                    missing.append(str(src / name))
        print(f"{split}: {len(list((OUT / split).glob('testcase*')))}/{len(numbers)} cases "
              f"-> {OUT / split}")
    netlists = sorted((args.src / "fake-circuit-data").glob("*.sp"))
    for sp in netlists:
        (SYNTHETIC / sp.stem).mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, SYNTHETIC / sp.stem / "netlist.sp")
    print(f"synthetic: {len(netlists)} cases -> {SYNTHETIC}")
    for m in missing:
        print(f"missing: {m}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
