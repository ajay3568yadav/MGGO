#!/bin/bash
# Run every experiment and print the tables. Use an otherwise idle GPU: the times
# are measured on it. See REPRODUCING.md for data and tool setup.
#
#   ./reproduce.sh                     all MGGO runs and the GPU/CPU baselines
#   SKIP_NGSPICE=1 SKIP_AMGX=1 ./reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

[ -f "${MGGO_ROOT:-.}/data/physics_cache/tech_real_ibmpg/ibmpg6_vdd.npz" ] || {
    echo "Build the IBM power grids first (REPRODUCING.md, section 2)." >&2; exit 1; }

# MGGO results
$PY experiments/iccad_testcases.py
MGGO_STAB=0 MGGO_CUDA_GRAPH=0 $PY experiments/setup_solve.py
MGGO_STAB=0 MGGO_CUDA_GRAPH=1 $PY experiments/setup_solve.py

# Exact solvers
$PY experiments/exact_cudss.py
$PY experiments/exact_superlu.py
[ -n "${SKIP_NGSPICE:-}" ] || $PY experiments/exact_ngspice.py

# Iterative solvers
if [ -n "${SKIP_AMGX:-}" ]; then
    $PY experiments/iterative_solvers.py --arms iccg,pyamg_sa,pyamg_pcg,mggo
else
    $PY data_prep/export_amgx.py
    $PY experiments/iterative_solvers.py
    $PY experiments/accuracy_bar_amgx.py
fi
$PY experiments/accuracy_bar_mggo.py

# Ablations
$PY experiments/ablation.py --out results/ablation_c64_2cyc_r2.json
$PY experiments/ablation.py --rank 8   --out results/ablation_c64_2cyc_r8.json
$PY experiments/ablation.py --cycles 4 --out results/ablation_c64_4cyc_r2.json
for r in 8 16; do
    $PY experiments/ablation.py --ckpt ng45_c4ch32 --cycles 4 --rank $r --sell 1 \
        --out results/ablation_c32_4cyc_r$r.json
done

$PY experiments/make_tables.py
