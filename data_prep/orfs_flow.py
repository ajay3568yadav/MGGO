#!/usr/bin/env python3
"""Run the OpenROAD flow (synthesis, floorplan, PDN, placement, PSM) and export a SPICE grid.

Reads platform and design files from ORFS_FLOW, works in ORFS_WORK/<platform>/<design>/ and
writes data/raw/orfs_tech/<platform>/<design>.sp and results/orfs_flow.json. Tool and folder
locations are set in mggo/config.py.

Usage:  python data_prep/orfs_flow.py --platform gf180
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from mggo.config import OPENROAD, ORFS_FLOW, ORFS_WORK, YOSYS, RESULTS, ROOT

ORFS = ORFS_FLOW
PLAT = ORFS / "platforms"
DSGN = ORFS / "designs"
WORK = ORFS_WORK
RAW = ROOT / "data/raw/orfs_tech"

# ---------------------------------------------------------------- platforms
# Values are taken from flow/platforms/<p>/config.mk; where config.mk selects
# among variants by make variable, the variant is pinned here and named.
PLATFORMS = {
    "nangate45": dict(
        tech_lef="lef/NangateOpenCellLibrary.tech.lef",
        sc_lef=["lef/NangateOpenCellLibrary.macro.mod.lef"],
        lib="lib/NangateOpenCellLibrary_typical.lib",
        site="FreePDK45_38x28_10R_NP_162NW_34O",
        tracks="make_tracks.tcl",
        setrc="setRC.tcl",
        pdn="grid_strategy-M1-M4-M7.tcl",
        tapcell="tapcell -distance 120 -tapcell_master TAPCELL_X1"
                " -endcap_master TAPCELL_X1",
        io_h="metal5", io_v="metal6",
        vdd=1.1, gnd_net="VSS", pwr_net="VDD",
        tiehi="LOGIC1_X1 Z", tielo="LOGIC0_X1 Z",
        latch_map="cells_latch.v", clkgate_map="cells_clkgate.v",
        dont_use=["TAPCELL_X1", "FILLCELL_X1", "AOI211_X1", "OAI211_X1"],
        # metal1..metal10 -> 1..10
        layer_num={f"metal{i}": i for i in range(1, 11)},
    ),
    "gf180": dict(
        # 9-track cells, 5 metal + 1 thick top (5LM_1TM), 9K stack, 5 V devices,
        # typical corner -- the ORFS defaults for this platform.
        variant="TRACK_OPTION=9t METAL_OPTION=5LM_1TM KVALUE=9 POWER_OPTION=5v0 CORNER=TC",
        tech_lef="lef/gf180mcu_5LM_1TM_9K_9t_tech.lef",
        sc_lef=["lef/gf180mcu_5LM_1TM_9K_9t_sc.lef"],
        lib="lib/gf180mcu_fd_sc_mcu9t5v0__tt_025C_5v00.lib.gz",
        site="GF018hv5v_green_sc9",
        tracks=None,                     # no make_tracks.tcl: use LEF pitches
        setrc="setRC.tcl",
        pdn="openROAD/pdn/pdn_grid_strategy_9t_6M.cfg",
        tapcell="tapcell -distance 100"
                " -tapcell_master gf180mcu_fd_sc_mcu9t5v0__filltie"
                " -endcap_master gf180mcu_fd_sc_mcu9t5v0__endcap",
        # gf180's setRC.tcl sets via resistance for the WC and BC corners only. Without
        # these lines the TC export has zero-ohm vias, which disconnects the stack and
        # makes the PSM matrix singular. 4.5 ohm per cut matches the tech LEF's vias.
        extra_rc=[f"set_layer_rc -via Via{i} -resistance 4.5" for i in (1, 2, 3, 4)],
        io_h="Metal3", io_v="Metal4",
        vdd=5.0, gnd_net="VSS", pwr_net="VDD",
        tiehi="gf180mcu_fd_sc_mcu9t5v0__tieh Z",
        tielo="gf180mcu_fd_sc_mcu9t5v0__tiel ZN",
        latch_map="cells_latch.v", clkgate_map=None,
        dont_use=[],
        layer_num={f"Metal{i}": i for i in range(1, 6)},
    ),
    "ihp-sg13g2": dict(
        tech_lef="lef/sg13g2_tech.lef",
        sc_lef=["lef/sg13g2_stdcell.lef"],
        lib="lib/sg13g2_stdcell_typ_1p20V_25C.lib",
        site="CoreSite",
        tracks="make_tracks.tcl",
        setrc="setRC.tcl",
        pdn="pdn.tcl",
        tapcell="cut_rows",
        io_h="Metal3", io_v="Metal2",
        vdd=1.2, gnd_net="VSS", pwr_net="VDD",
        tiehi="sg13g2_tiehi L_HI", tielo="sg13g2_tielo L_LO",
        latch_map="cells_latch.v", clkgate_map="cells_clkgate.v",
        dont_use=[],
        # seven routing layers: the two thick top metals continue the numbering
        layer_num=dict({f"Metal{i}": i for i in range(1, 6)},
                       TopMetal1=6, TopMetal2=7),
    ),
    "sky130hs": dict(
        tech_lef="lef/sky130_fd_sc_hs.tlef",
        sc_lef=["lef/sky130_fd_sc_hs_merged.lef"],
        lib="lib/sky130_fd_sc_hs__tt_025C_1v80.lib",
        site="unit",
        tracks="make_tracks.tcl",
        setrc="setRC.tcl",
        pdn="pdn.tcl",
        tapcell="tapcell -distance 14"
                " -tapcell_master sky130_fd_sc_hs__tapvpwrvgnd_1",
        io_h="met3", io_v="met2",
        vdd=1.8, gnd_net="VSS", pwr_net="VDD",
        tiehi="sky130_fd_sc_hs__conb_1 HI", tielo="sky130_fd_sc_hs__conb_1 LO",
        latch_map="cells_latch_hs.v", clkgate_map="cells_clkgate_hs.v",
        dont_use=[],
        layer_num=dict({f"met{i}": i for i in range(1, 6)}, li1=0),
    ),
}

# ---------------------------------------------------------------- designs
# Only plain-Verilog designs (ibex, for instance, needs a SystemVerilog frontend).
# util/density/margin come from flow/designs/<platform>/<design>/config.mk.
DESIGNS = {
    "nangate45": [
        dict(name="aes", top="aes_cipher_top", src="aes",
             util=50, ar=1.0, margin=2.0, density=0.60),
        dict(name="jpeg", top="jpeg_encoder", src="jpeg",
             inc=["jpeg/include"], util=45, ar=1.0, margin=2.0, density=0.65),
        dict(name="dynamic_node", top="dynamic_node_top_wrap",
             files=["dynamic_node/dynamic_node.pickle.v"],
             util=40, ar=1.0, margin=5.0, density=0.60),
    ],
    "gf180": [
        dict(name="aes", top="aes_cipher_top", src="aes",
             util=50, ar=1.0, margin=2.0, density=0.60),
        dict(name="jpeg", top="jpeg_encoder", src="jpeg",
             inc=["jpeg/include"], util=45, ar=1.0, margin=2.0, density=0.65),
        dict(name="riscv32i", top="riscv", src="riscv32i",
             util=55, ar=1.0, margin=2.0, density=0.75),
    ],
    "ihp-sg13g2": [
        dict(name="aes", top="aes_cipher_top", src="aes",
             util=20, ar=1.0, margin=2.0, density=0.65),
        dict(name="jpeg", top="jpeg_encoder", src="jpeg",
             inc=["jpeg/include"], util=50, ar=1.0, margin=2.0, density=0.65),
        dict(name="riscv32i", top="riscv", src="riscv32i",
             util=35, ar=1.0, margin=2.0, density=0.55),
    ],
    # sky130hs solves in PSM, but write_pg_spice fails part way (std::map::at), so no
    # design reaches the corpus. PSM tags the sinks as li1, a layer the PDN does not strap.
    # Kept so that the failure is reproducible.
    "sky130hs": [
        dict(name="aes", top="aes_cipher_top", src="aes",
             util=40, ar=1.0, margin=2.0, density=0.65),
        dict(name="jpeg", top="jpeg_encoder", src="jpeg",
             inc=["jpeg/include"], util=45, ar=1.0, margin=2.0, density=0.65),
        dict(name="riscv32i", top="riscv", src="riscv32i",
             util=55, ar=1.0, margin=2.0, density=0.75),
    ],
}
# gcd is left out: its core is too small for the power straps (pdngen error PDN-0185).


def liberty_for(pk: dict, wd: Path) -> Path:
    """Absolute liberty path, decompressed into the work dir if gzipped.

    gf180 ships .lib.gz and yosys's read_liberty cannot read a gzip stream.
    """
    src = PLAT / pk["_plat"] / pk["lib"]
    if src.suffix != ".gz":
        return src
    dst = wd / src.name[:-3]
    if not dst.exists():
        with gzip.open(src, "rt") as fi, open(dst, "w") as fo:
            shutil.copyfileobj(fi, fo)
    return dst


def verilog_files(d: dict) -> list[Path]:
    if "files" in d:
        return [DSGN / "src" / f for f in d["files"]]
    return sorted((DSGN / "src" / d["src"]).glob("*.v"))


def write_synth(wd: Path, plat: str, pk: dict, d: dict, lib: Path) -> Path:
    inc = " ".join(f"-I{DSGN / 'src' / i}" for i in d.get("inc", []))
    lines = []
    for f in verilog_files(d):
        lines.append(f"read_verilog {inc} {f}")
    lines += [
        f"hierarchy -check -top {d['top']}",
        # the ORFS default flow: generic synth, then map sequential and
        # combinational logic onto this platform's liberty
        f"synth -top {d['top']} -flatten",
    ]
    if pk.get("latch_map"):
        lines.append(f"techmap -map {PLAT / plat / pk['latch_map']}")
    lines += [
        f"dfflibmap -liberty {lib}",
        f"abc -liberty {lib}",
        "setundef -zero",
        "splitnets",
        "opt_clean -purge",
        # tie constant and undefined nets to the platform's tie cells
        f"hilomap -hicell {pk['tiehi']} -locell {pk['tielo']}",
        "opt_clean -purge",
        f"stat -liberty {lib}",
        "write_verilog -noattr -noexpr -nohex -nodec netlist.v",
    ]
    p = wd / "synth.ys"
    p.write_text("\n".join(lines) + "\n")
    return p


def write_flow(wd: Path, plat: str, pk: dict, d: dict, lib: Path,
               source_type: str) -> Path:
    P = PLAT / plat
    t = [f"read_lef {P / pk['tech_lef']}"]
    t += [f"read_lef {P / s}" for s in pk["sc_lef"]]
    t += [
        f"read_liberty {lib}",
        "read_verilog netlist.v",
        f"link_design {d['top']}",
        # The design's ORFS constraints. Without a clock there is no switching activity
        # and report_power returns leakage only.
        f"read_sdc {DSGN / plat / d.get('sdc', d['name']) / 'constraint.sdc'}",
        "set_propagated_clock [all_clocks]",
        "",
        f"initialize_floorplan -utilization {d['util']}"
        f" -aspect_ratio {d['ar']} -core_space {d['margin']}"
        f" -site {pk['site']}",
    ]
    t.append(f"source {P / pk['tracks']}" if pk["tracks"] else "make_tracks")
    t += [
        f"place_pins -hor_layers {pk['io_h']} -ver_layers {pk['io_v']}",
        "",
        f"if {{[catch {{{pk['tapcell']}}} e]}} {{ puts \"WARN tapcell: $e\" }}",
        "",
        # a design ("pdn") or platform ("pdn_abs") entry may override the PDN recipe
        f"source {Path(d.get('pdn') or pk.get('pdn_abs') or P / pk['pdn'])}",
        "pdngen",
        "if {[catch {repair_pdn_vias -all} e]} { puts \"WARN repair_pdn_vias: $e\" }",
        f"if {{[catch {{check_power_grid -net {pk['pwr_net']}}} e]}}"
        f" {{ puts \"WARN check_power_grid: $e\" }}",
        "",
        f"global_placement -density {d['density']}",
        "detailed_placement",
        "",
        f"source {P / pk['setrc']}",
    ]
    t += pk.get("extra_rc", [])
    t += [
        "estimate_parasitics -placement",
        "",
        "puts \"### DESIGN_AREA\"",
        "report_design_area",
        # One fixed switching activity for every design and platform, so that power does
        # not depend on activity propagation or on each design's clock period.
        "set_power_activity -global -activity 0.1 -duty 0.5",
        "puts \"### POWER\"",
        "report_power",
        "",
        f"set_pdnsim_net_voltage -net {pk['pwr_net']} -voltage {pk['vdd']}",
        "puts \"### PSM\"",
        # analyze_power_grid must run before write_pg_spice. Its worst-case drop is also
        # the reference that ingest_orfs.py checks against.
        f"analyze_power_grid -net {pk['pwr_net']} -source_type {source_type}",
        "puts \"### SPICE\"",
        f"write_pg_spice -net {pk['pwr_net']} -source_type {source_type} pg.sp",
        "puts \"### OK\"",
    ]
    p = wd / "flow.tcl"
    p.write_text("\n".join(t) + "\n")
    return p


def parse_psm(log: str):
    """OpenROAD's own IR report parsed from the log, or None if it is incomplete."""
    keys = {"psm_vdd": r"Supply voltage\s*:\s*([-\d.eE+]+)",
            "psm_worst_v": r"Worstcase voltage\s*:\s*([-\d.eE+]+)",
            "psm_avg_drop": r"Average IR drop\s*:\s*([-\d.eE+]+)",
            "psm_worst_drop": r"Worstcase IR drop\s*:\s*([-\d.eE+]+)",
            "psm_pct_drop": r"Percentage drop\s*:\s*([-\d.eE+]+)"}
    out = {}
    for k, pat in keys.items():
        m = re.search(pat, log)
        if not m:
            return None
        out[k] = float(m.group(1))
    out["psm_worst_drop_mV"] = out.pop("psm_worst_drop") * 1e3
    out["psm_avg_drop_mV"] = out.pop("psm_avg_drop") * 1e3
    return out


def parse_area_power(log: str) -> dict:
    """Design area, utilisation and total power, for the power-density check."""
    out = {}
    m = re.search(r"Design area (\d+) u\^2 (\d+)% utilization", log)
    if m:
        out["cell_area_um2"] = float(m.group(1))
        out["utilization_pct"] = float(m.group(2))
        out["core_area_mm2"] = float(m.group(1)) / float(m.group(2)) * 100 / 1e6
    m = re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)\s", log, re.M)
    if m:
        out["total_power_W"] = float(m.group(1))
    if "core_area_mm2" in out and "total_power_W" in out:
        out["power_density_W_mm2"] = round(
            out["total_power_W"] / out["core_area_mm2"], 3)
    return out


def collect(tag: str, wd: Path, out: Path, pk: dict, args, synth_s: float):
    """Validate the export left in a work dir and copy it to the raw folder.

    Success means the netlist has resistor, current-source and voltage-source cards.
    OpenROAD's own IR solve is not required: the export can be complete when the solve
    fails, and incomplete when the log looks clean. The PSM report is stored if present.
    """
    log = (wd / "flow.log").read_text()
    cards = count_cards(wd / "pg.sp")
    psm = parse_psm(log)
    if min(cards.values()) == 0:
        stage = ("spice" if "### SPICE" in log else
                 "psm" if "### PSM" in log else "flow")
        print(f"{tag:<28} {stage.upper()} FAIL  cards={cards}"
              f" -> {wd}/flow.log", flush=True)
        return dict(stage=stage, cards=cards,
                    spice_exception=next((l.strip() for l in log.splitlines()
                                          if "map::at" in l), None),
                    errors=grep_errors(log)[:6])
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(wd / "pg.sp", out)
    r = dict(stage="ok", synth_s=round(synth_s, 1),
             sp_MB=round(out.stat().st_size / 1e6, 2),
             source_type=args.source_type, activity=0.1, cards=cards,
             variant=pk.get("variant"), psm_solved=psm is not None,
             psm_error=None if psm else next(
                 (l.strip() for l in grep_errors(log) if "PSM" in l), None),
             **parse_area_power(log), **(psm or {}))
    note = (f"PSM worst drop {r['psm_worst_drop_mV']:8.3f} mV"
            f"  ({r['psm_pct_drop']:.2f}% of {r['psm_vdd']} V)"
            if psm else "PSM solve FAILED (export still complete)")
    print(f"{tag:<28} ok  {r['sp_MB']:7.2f} MB  R={cards['R']:>7,}"
          f" I={cards['I']:>6,} V={cards['V']:>5,}  {note}", flush=True)
    return r


def count_cards(sp: Path) -> dict:
    """Resistor, current-source and voltage-source card counts of an export."""
    n = {"R": 0, "I": 0, "V": 0}
    if not sp.exists():
        return n
    with open(sp) as fh:
        for ln in fh:
            if ln[:1] in n and ln[1:2].isdigit():
                n[ln[0]] += 1
    return n


def grep_errors(log: str) -> list[str]:
    seen, out = set(), []
    for ln in log.splitlines():
        if "ERROR" in ln and ln not in seen:
            seen.add(ln)
            out.append(ln.strip())
    return out


def run(cmd, log: Path, cwd: Path, stdin: Path | None = None, timeout=7200):
    with open(log, "w") as fo:
        fi = open(stdin) if stdin else None
        try:
            r = subprocess.run(cmd, stdin=fi, stdout=fo, cwd=cwd,
                               stderr=subprocess.STDOUT, timeout=timeout)
            return r.returncode
        except subprocess.TimeoutExpired:
            fo.write("\n*** TIMEOUT ***\n")
            return 124
        finally:
            if fi:
                fi.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True,
                    help="one of " + ", ".join(PLATFORMS) + ", or 'all'")
    ap.add_argument("--designs", nargs="*", default=None)
    ap.add_argument("--source-type", default="BUMPS",
                    choices=["FULL", "BUMPS", "STRAPS"],
                    help="PSM voltage-source model; BUMPS is a C4 bump array on"
                         " the top PDN layer, which is what BeGAN's real cases use")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--collect-only", action="store_true",
                    help="re-validate and publish the pg.sp already sitting in"
                         " the work dirs, without re-running anything")
    args = ap.parse_args()

    plats = list(PLATFORMS) if args.platform == "all" else [args.platform]
    report = {}
    for plat in plats:
        pk = dict(PLATFORMS[plat], _plat=plat)
        for d in DESIGNS[plat]:
            if args.designs and d["name"] not in args.designs:
                continue
            wd = WORK / plat / d["name"]
            wd.mkdir(parents=True, exist_ok=True)
            out = RAW / plat / f"{d['name']}.sp"
            out.parent.mkdir(parents=True, exist_ok=True)
            tag = f"{plat}/{d['name']}"
            if args.collect_only:
                if (wd / "flow.log").exists():
                    report[tag] = collect(tag, wd, out, pk, args, 0.0)
                else:
                    print(f"{tag:<28} nothing to collect", flush=True)
                continue
            if out.exists() and not args.force:
                print(f"{tag:<28} skip (exists)", flush=True)
                continue

            lib = liberty_for(pk, wd)
            t0 = time.time()
            if not (wd / "netlist.v").exists() or args.force:
                write_synth(wd, plat, pk, d, lib)
                rc = run([YOSYS, "-q", "-s", "synth.ys"], wd / "synth.log", wd,
                         timeout=3600)
                if rc or not (wd / "netlist.v").exists():
                    print(f"{tag:<28} SYNTH FAIL rc={rc} -> {wd}/synth.log",
                          flush=True)
                    report[tag] = {"stage": "synth", "rc": rc}
                    continue
            ts = time.time() - t0

            (wd / "pg.sp").unlink(missing_ok=True)
            write_flow(wd, plat, pk, d, lib, args.source_type)
            rc = run([OPENROAD, "-exit", "-no_init"], wd / "flow.log", wd,
                     stdin=wd / "flow.tcl")
            log = (wd / "flow.log").read_text()
            # -exit does not abort on a tcl error when the script arrives on
            # stdin: every line is evaluated independently and a failure just
            # prints.  So success is judged on artefacts, not on a marker.
            report[tag] = collect(tag, wd, out, pk, args, ts)

    j = RESULTS / "orfs_flow.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(j.read_text()) if j.exists() else {}
    old.update(report)
    j.write_text(json.dumps(old, indent=1))
    print(f"\n-> {j}")


if __name__ == "__main__":
    main()
