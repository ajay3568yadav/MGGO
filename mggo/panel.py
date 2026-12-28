#!/usr/bin/env python3
"""The 49-design, 7-suite evaluation panel. Every experiment imports it from here."""
from __future__ import annotations

from mggo.config import ROOT

PHYS = ROOT / "data/physics_cache"

# (suite label, corpus folder, technology, nominal supply V, reference, designs)
SUITES = [
    ("ICCAD'23 hidden", "contest_real_test_hidden", "NanGate45 45nm", 1.1, "HSPICE (contest golden)",
     ["testcase10", "testcase13", "testcase14", "testcase15", "testcase16", "testcase19",
      "testcase20", "testcase7", "testcase8", "testcase9"]),
    ("Topology holdout", "began_nangate45_set1", "NanGate45 45nm", 1.1, "ngspice",
     ["set1_BeGAN_001_irreg_grid", "set1_BeGAN_043_irreg_grid", "set1_BeGAN_076_irreg_grid",
      "set1_BeGAN_1035_irreg_grid", "set1_BeGAN_1091_irreg_grid", "set1_BeGAN_1159_irreg_grid",
      "set1_BeGAN_1221_irreg_grid", "set1_BeGAN_1279_irreg_grid"]),
    ("ASAP7", "tech_real_asap7", "ASAP7 7nm", 0.7, "ngspice",
     ["asap7_aes_reg_grid", "asap7_dynamic_node_reg_grid", "asap7_ibex_irreg_grid",
      "asap7_ibex_reg_grid", "asap7_jpeg_irreg_grid", "asap7_jpeg_reg_grid"]),
    ("SkyWater130HD", "tech_real_sky130hd", "SkyWater 130nm", 1.8, "ngspice",
     ["sky130hd_aes_irreg_grid", "sky130hd_aes_reg_grid", "sky130hd_dynamic_node_irreg_grid",
      "sky130hd_dynamic_node_reg_grid", "sky130hd_ibex_irreg_grid", "sky130hd_ibex_reg_grid",
      "sky130hd_jpeg_irreg_grid", "sky130hd_jpeg_reg_grid"]),
    ("IBM PG", "tech_real_ibmpg", "IBM 180nm", 1.8, "IBM published .solution",
     ["ibmpg1_gnd", "ibmpg1_vdd", "ibmpg2_gnd", "ibmpg2_vdd", "ibmpg3_gnd", "ibmpg3_vdd",
      "ibmpg4_gnd", "ibmpg4_vdd", "ibmpg5_gnd", "ibmpg5_vdd", "ibmpg6_gnd", "ibmpg6_vdd"]),
    ("GF180MCU", "tech_real_gf180_ct", "GF180 180nm", 5.0, "ngspice",
     ["gf180_aes_orfs", "gf180_riscv32i_orfs"]),
    ("IHP SG13G2", "tech_real_sg13g2_ct", "IHP 130nm", 1.2, "ngspice",
     ["sg13g2_aes_orfs", "sg13g2_jpeg_orfs", "sg13g2_riscv32i_orfs"]),
]
