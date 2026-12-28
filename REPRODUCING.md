# Reproducing the results

All commands run from the repository root.

## 1. Environment

| Item | Used for the reported numbers |
|---|---|
| GPU | NVIDIA H100 NVL, one idle device |
| Python | 3.12 |
| PyTorch | 2.6.0 (cu124), Triton 3.2.0 |
| cuDSS | `nvidia-cudss-cu12` 0.8.0.10 with `nvmath-python` 1.0.0 |
| ngspice | 41 |
| AmgX | NVIDIA/AMGX commit `91a8413` with `third_party/amgx_capi.patch` |

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

### ngspice

Install ngspice and, if it is not on `PATH`, set `NGSPICE=/path/to/ngspice`.

### AmgX

```bash
git clone --recursive https://github.com/NVIDIA/AMGX.git third_party/AMGX
git -C third_party/AMGX checkout 91a8413
git -C third_party/AMGX apply ../amgx_capi.patch
cmake -S third_party/AMGX -B third_party/AMGX/build -DCMAKE_NO_MPI=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build third_party/AMGX/build -j 16
```

`CMAKE_CUDA_ARCHITECTURES=90` is for the H100. The patch adds the timing, iteration
count and solution output that the scripts read. To use an existing build, set
`AMGX_ROOT` to its build folder.

## 2. Data

```bash
hf download ayadav55/mggo-pdn-benchmarks --repo-type dataset --local-dir data
python data_prep/normalize_contest.py
```

This gives the parsed systems of 37 of the 49 designs (`data/physics_cache/`), their
original netlists (`data/raw/`) and the ICCAD golden maps (`data/normalized/`). The one
design used to fit the channel basis is already in the repository.

### IBM power grids

The other 12 designs come from the IBM power grid benchmarks (S. R. Nassif, "Power grid
analysis benchmarks", ASP-DAC 2008), which are not redistributed here. Download
`ibmpg1.spice.bz2` to `ibmpg6.spice.bz2` from the
[benchmark page](https://web.ece.ucsb.edu/~lip/PGBenchmarks/ibmpgbench.html) into
`data/raw/ibmpg_bench/`, then build them:

```bash
python data_prep/ingest_ibmpg.py --cases ibmpg1 ibmpg2 ibmpg3 ibmpg4 ibmpg5 ibmpg6 --max-nodes 2000000
```

This runs on the CPU for several minutes and writes one system per supply net. The
`.solution` files on the same page are optional. When they are present, uncompressed,
the script also compares its voltages with them. SHA-256 of the netlists used for the
results:

```
aaa6d3159e088719058084ee0a3d28d943a5bfead7e931165da9f28165ff385a  ibmpg1.spice.bz2
244b6ade058e811965c64b612b0fc23ed38c1f48c03ab8d34c821ec98b2d7d0d  ibmpg2.spice.bz2
12352f3ed5a413987a70415e3b5460834aa5b00e5961213d7947bdc3b2116e6e  ibmpg3.spice.bz2
4f694e1684fab2547b8d06e7360ea9836d500cfa7c992df81cc5c2883cf94888  ibmpg4.spice.bz2
be174fbd65956dc4f2d784ff6749fbfdc261d4b6e0e02ddc2ed6e73606855ae2  ibmpg5.spice.bz2
2a50f2facf37a6a890cc718f323eaadcaf689cbe439a2886b1366d411dc239f8  ibmpg6.spice.bz2
```

## 3. Run everything

```bash
./reproduce.sh
```

Results go to `results/`, and the tables are printed at the end. `SKIP_NGSPICE=1` and
`SKIP_AMGX=1` leave out those two baselines. ngspice is by far the slowest step,
because several designs run to its 1200 s limit.

## 4. Command for each result

| Result in the paper | Command | Output in `results/` |
|---|---|---|
| ICCAD 2023 hidden testcases, learned and hybrid comparisons | `python experiments/iccad_testcases.py` | `iccad.json` |
| Zero-shot technology transfer, *single* | `MGGO_STAB=0 MGGO_CUDA_GRAPH=0 python experiments/setup_solve.py` | `setup_solve_single.json` |
| Zero-shot technology transfer, *captured* | `MGGO_STAB=0 MGGO_CUDA_GRAPH=1 python experiments/setup_solve.py` | `setup_solve_captured.json` |
| Exact solvers: MGGO | the two commands above | |
| Exact solvers: cuDSS | `python experiments/exact_cudss.py` | `cudss.json` |
| Exact solvers: SuperLU | `python experiments/exact_superlu.py` | `superlu.json` |
| Exact solvers: ngspice | `python experiments/exact_ngspice.py` | `ngspice.json` |
| Iterative solvers | `python data_prep/export_amgx.py`, then `python experiments/iterative_solvers.py` | `residual_1e-06.json` |
| MGGO against AmgX at 0.1 mV (text) | `python experiments/accuracy_bar_mggo.py` and `python experiments/accuracy_bar_amgx.py` | `accuracy_bar_mggo.json`, `accuracy_bar_amgx.json` |
| Dissection | `python experiments/ablation.py --out results/ablation_c64_2cyc_r2.json` | `ablation_c64_2cyc_r2.json` |
| Width, fold rank, depth: 64 / 2 / 8 | `python experiments/ablation.py --rank 8 --out results/ablation_c64_2cyc_r8.json` | |
| 64 / 4 / 2 | `python experiments/ablation.py --cycles 4 --out results/ablation_c64_4cyc_r2.json` | |
| 32 / 4 / 8 | `python experiments/ablation.py --ckpt ng45_c4ch32 --cycles 4 --rank 8 --sell 1 --out results/ablation_c32_4cyc_r8.json` | |
| 32 / 4 / 16 | the same with `--rank 16` and `..._r16.json` | |

Then print the tables:

```bash
python experiments/make_tables.py                               # your runs
python experiments/make_tables.py --results results/reference   # recorded runs
```

The rows for other learned methods are quoted from their publications.

## 5. Reading your numbers

- Run on an otherwise idle GPU. A shared device changes the times a lot.
- Solve times are the minimum over repeated runs, timed with CUDA events. Expect about
  10% variation between runs, and different absolute values on other GPUs and CPUs.
- Accuracy and iteration counts are stable. The 32-channel model is the exception: its
  mean iteration count can move by a few percent between runs.
- `MGGO_STAB=0` skips a start-up stability check that does not trigger on any of the 49
  designs, so that it is not counted in the setup time. It is on by default.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `MGGO_CUDA_GRAPH` | `0` | `1` replays the cycle from a captured kernel-launch graph (*captured*) |
| `MGGO_STAB` | `1` | stability check during solver setup |
| `MGGO_COARSE`, `MGGO_LMAX_CAP` | `exact`, `4.0` | settings the weights were trained with |
| `MGGO_RESULTS` | `results/` | output folder |
| `MGGO_TMPDIR` | system temp | scratch space |
| `NGSPICE`, `AMGX_ROOT` | see above | baseline tools |

## Building the data from netlists (optional)

The downloaded `data/physics_cache/` is ready to use. To rebuild it from `data/raw/`
(the IBM line needs the netlists from section 2):

```bash
python data_prep/normalize_contest.py
python data_prep/build_physics_cache.py       # contest and BeGAN NanGate45
python data_prep/ingest_began.py              # ASAP7, SkyWater130HD
python data_prep/ingest_ibmpg.py --cases ibmpg1 ibmpg2 ibmpg3 ibmpg4 ibmpg5 ibmpg6 --max-nodes 2000000
python data_prep/ingest_orfs.py               # GF180MCU, IHP SG13G2
python data_prep/contract_shorts.py
```

`data_prep/orfs_flow.py` regenerates the GF180MCU and IHP grids with OpenROAD-flow-scripts.
`data_prep/verify_ngspice.py` and `data_prep/verify_orfs.py` check the parsed systems.

## Training (optional)

Training is not needed for any result above; `checkpoints/` holds the models used. It
needs the NanGate45 training grids (ICCAD contest cases and BeGAN) in the physics
cache, and their hierarchies:

```bash
python -m mggo.hierarchy.evolution --sets contest_real_train contest_synthetic began_nangate45_set2 contest_real_test_hidden
```

Each checkpoint records the arguments of its final run:

```bash
python -c "import torch; print(torch.load('checkpoints/ng45_coarse_ft_best.pt', weights_only=False)['args'])"
```

The deployed model is a base run followed by a fine-tune:

```bash
T="contest_real_train contest_real_train contest_real_train contest_real_train contest_real_train contest_synthetic began_nangate45_set2"
COMMON="--sets $T --channels 64 --hidden 128 --cycles 16 --val-frac 0.1 --rhs-samples 8 --res-weight 1.0 \
  --peak-weight 2.0 --peak-k 512 --pkratio-weight 8.0 --dice-weight 0.5 --dice-temp 0.03 \
  --graphs 1 --batch-nodes 140000 --smooth-interp --checkpoint --ema 0.995 --eval-every 999 --eval-steps 200 --hold-limit 8"

python training/train.py $COMMON --tag ng45_coarse
python training/train.py $COMMON --tag ng45_coarse_ft --init-from checkpoints/ng45_coarse_best.pt \
    --epochs 40 --lr 4e-4
```
