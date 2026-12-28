#!/usr/bin/env python3
"""Parse SPICE netlists into the physics cache (resistors, currents, pads, coordinates, layers).

Reads data/raw/BeGAN-ver0{1,2}.zip and data/normalized/{contest_synthetic,contest_real/*};
writes data/physics_cache/<set>/<case>.npz. Missing inputs and existing outputs are skipped.

Usage:  python data_prep/build_physics_cache.py all        # or: disk | zip
"""
import sys
import time
import zipfile
import numpy as np
from pathlib import Path

from physics_oracle import parse_netlist_fast
from mggo.config import ROOT

RAW = ROOT / "data/raw"
NORM = ROOT / "data/normalized"
OUT = ROOT / "data/physics_cache"

ZIPS = {
    "began_nangate45_set1": (RAW / "BeGAN-ver01.zip", "BeGAN-ver01"),
    "began_nangate45_set2": (RAW / "BeGAN-ver02.zip", "BeGAN-ver02"),
}
DISK_SETS = {
    "contest_synthetic": NORM / "contest_synthetic",
    "contest_real_train": NORM / "contest_real/train",
    "contest_real_test_hidden": NORM / "contest_real/test_hidden",
}


def save_case(out_path, p):
    np.savez_compressed(
        out_path,
        ei=p["edges"][0].astype(np.int32),
        ej=p["edges"][1].astype(np.int32),
        eg=p["edges"][2].astype(np.float32),
        J=p["J"].astype(np.float32),
        pad_idx=p["pad_idx"].astype(np.int32),
        pad_v=p["pad_v"].astype(np.float32),
        coords=p["coords"].astype(np.float32),
        layer=p["layer"].astype(np.int8),
        N=np.int64(p["N"]),
    )


def build_from_zip(set_name, zip_path, inner_dir):
    out_dir = OUT / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"[skip] {set_name}: {zip_path} missing")
        return
    with zipfile.ZipFile(str(zip_path)) as zf:
        sp_names = sorted(n for n in zf.namelist() if n.endswith(".sp") and "/" in n)
        print(f"[{set_name}] {len(sp_names)} netlists in zip")
        t0 = time.time()
        done = 0
        for k, name in enumerate(sp_names):
            case = Path(name).stem
            out_path = out_dir / f"{case}.npz"
            if out_path.exists():
                done += 1
                continue
            try:
                text = zf.read(name).decode("utf-8", "ignore")
                p = parse_netlist_fast(text)
                save_case(out_path, p)
                done += 1
            except Exception as e:
                print(f"  [err] {case}: {e}")
            if (k + 1) % 100 == 0 or (k + 1) == len(sp_names):
                el = time.time() - t0
                rate = (k + 1) / el
                eta = (len(sp_names) - (k + 1)) / max(rate, 1e-9)
                print(f"  [{set_name}] {k+1}/{len(sp_names)} done={done} "
                      f"({rate:.1f}/s, ETA {eta/60:.1f}m)", flush=True)


def build_from_disk(set_name, base):
    out_dir = OUT / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not base.exists():
        print(f"[skip] {set_name}: {base} missing")
        return
    cases = sorted(d for d in base.iterdir() if (d / "netlist.sp").exists())
    print(f"[{set_name}] {len(cases)} netlists on disk")
    for k, cdir in enumerate(cases):
        out_path = out_dir / f"{cdir.name}.npz"
        if out_path.exists():
            continue
        try:
            text = (cdir / "netlist.sp").read_text(errors="ignore")
            p = parse_netlist_fast(text)
            save_case(out_path, p)
        except Exception as e:
            print(f"  [err] {cdir.name}: {e}")
    print(f"  [{set_name}] done")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "disk"):
        for s, base in DISK_SETS.items():
            build_from_disk(s, base)
    if which in ("all", "zip"):
        for s, (zp, inner) in ZIPS.items():
            build_from_zip(s, zp, inner)
    print("\nALL DONE.")


if __name__ == "__main__":
    main()
