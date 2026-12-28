#!/usr/bin/env python3
"""ngspice DC operating-point wall time on the original netlist of every panel design.

A design that does not finish within the time limit is recorded with
`completed: false` and the limit as its time. The `_gnd` and `_vdd` nets of an
IBM PG benchmark share one netlist, so it is run once.

Usage:  python experiments/exact_ngspice.py [--timeout 1200]
Set NGSPICE to the ngspice executable if it is not on PATH.
"""
from __future__ import annotations

import bz2
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import scipy.sparse as sp

from mggo.config import NGSPICE, RESULTS, ROOT, TMPDIR
from mggo.graph import load_case
from mggo.panel import PHYS, SUITES

RAW = ROOT / "data/raw"
CONTEST = ROOT / "data/normalized/contest_real/test_hidden"

# Analysis and output directives in the source netlist would stop the appended
# .control block from running, so they are removed.
DROP = re.compile(r"^\s*\.(save|end|op|option|ic|nodeset|probe|print)\b", re.I)


def netlist_text(corpus, design):
    """Original netlist of a panel design, decompressed. None if it is missing."""
    def plain(p):
        return p.read_text(errors="replace") if p.exists() else None

    if corpus == "contest_real_test_hidden":
        return plain(CONTEST / design / "netlist.sp")
    if corpus == "began_nangate45_set1":
        return plain(RAW / "began_nangate45_set1" / f"{design}.sp")
    if corpus in ("tech_real_asap7", "tech_real_sky130hd"):
        tag = corpus.removeprefix("tech_real_")
        p = RAW / "began_tech" / tag / f"{design.removeprefix(tag + '_')}.sp.gz"
        return gzip.decompress(p.read_bytes()).decode(errors="replace") if p.exists() else None
    if corpus == "tech_real_ibmpg":
        stem = design.rsplit("_", 1)[0]                          # ibmpg4_gnd -> ibmpg4
        p = RAW / "ibmpg_bench" / f"{stem}.spice"
        if p.exists():
            return plain(p)
        p = p.with_name(p.name + ".bz2")
        return bz2.decompress(p.read_bytes()).decode(errors="replace") if p.exists() else None
    tag, platform = {"tech_real_gf180_ct": ("gf180", "gf180"),
                     "tech_real_sg13g2_ct": ("sg13g2", "ihp-sg13g2")}[corpus]
    stem = design.removeprefix(tag + "_").removesuffix("_orfs")
    return plain(RAW / "orfs_tech" / platform / f"{stem}.sp")


def run_ngspice(text, workdir, timeout):
    """Return (wall time in ms, completed)."""
    src, raw = Path(workdir) / "ckt.sp", Path(workdir) / "out.raw"
    with open(src, "w") as fo:
        fo.write("* prepared for a DC operating point\n")
        fo.writelines(l for l in text.splitlines(keepends=True) if not DROP.match(l))
        fo.write(f"\n.control\nset filetype=ascii\nop\nwrite {raw} all\nquit\n.endc\n.end\n")
    t0 = time.perf_counter()
    # its own process group, so that a timeout kills everything ngspice started
    p = subprocess.Popen([str(NGSPICE), "-b", str(src)], cwd=workdir, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return timeout * 1e3, False
    return (time.perf_counter() - t0) * 1e3, raw.exists()


def main():
    def arg(k, d):
        return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    timeout = arg("--timeout", 1200)
    out = Path(arg("--out", str(RESULTS / "ngspice.json")))
    TMPDIR.mkdir(parents=True, exist_ok=True)

    rows, cache = [], {}
    for label, corpus, _t, _v, _r, names in SUITES:
        for nm in names:
            n = int(sp.csr_matrix(load_case(str(PHYS / corpus / f"{nm}.npz"))["A"]).shape[0])
            key = nm.rsplit("_", 1)[0] if corpus == "tech_real_ibmpg" else nm
            if key not in cache:
                text = netlist_text(corpus, nm)
                if text is None:
                    print(f"{label:<18}{nm[:24]:<26} netlist not found, skipped", flush=True)
                    continue
                with tempfile.TemporaryDirectory(dir=TMPDIR) as wd:
                    cache[key] = run_ngspice(text, wd, timeout)
            ms, ok = cache[key]
            rows.append(dict(suite=label, case=nm, n=n, solve_ms=ms, completed=ok))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))
            print(f"{label:<18}{nm[:24]:<26}{n:>9,}  {ms:>10.0f} ms"
                  f"{'' if ok else '  (did not finish)'}", flush=True)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
