# MGGO: learned multigrid preconditioning for static IR drop

MGGO solves the linear system of a power delivery network, `A u = b`, with flexible
conjugate gradients preconditioned by a learned multigrid cycle. A small network reads
the matrix hierarchy of a design once and predicts the cycle's per-node weights. The
model is trained on NanGate45 only and runs unchanged on other technologies.

This repository holds the solver, the trained weights and everything needed to
reproduce the results of *Learn the Solver, Not the Field: Zero-Shot Technology
Transfer for Static IR Drop via Learned Multigrid Preconditioning* (ISPD 2027).

## Install

Linux, Python 3.12 and an NVIDIA GPU with CUDA 12.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

## Quick start

```bash
hf download ayadav55/mggo-pdn-benchmarks --repo-type dataset --local-dir data
python data_prep/normalize_contest.py          # golden IR-drop maps of the ICCAD testcases
python experiments/iccad_testcases.py          # error, F1 and solve time per testcase
```

[REPRODUCING.md](REPRODUCING.md) lists the command behind every table. To print the
tables from the recorded per-design results, without a GPU:

```bash
python experiments/make_tables.py --results results/reference
```

## Layout

| Path | Contents |
|---|---|
| `mggo/` | the package: graph and features, network, hierarchy, GPU solver |
| `experiments/` | one script per experiment, plus `make_tables.py` |
| `data_prep/` | netlist ingestion and checks against ngspice |
| `training/` | training from NanGate45 grids |
| `checkpoints/` | 64-channel model (deployed), 32-channel model, classical V-cycle baseline |
| `results/reference/` | per-design measurements behind the tables |
| `third_party/` | patch for the AmgX baseline driver |

## Citation

```bibtex
@inproceedings{yadav2027mggo,
  title     = {Learn the Solver, Not the Field: Zero-Shot Technology Transfer for Static
               {IR} Drop via Learned Multigrid Preconditioning},
  author    = {Yadav, Ajay and Hsu, Yang and Pan, David Z.},
  booktitle = {Proceedings of the International Symposium on Physical Design (ISPD)},
  year      = {2027},
  doi       = {10.1145/3860523.3872829}
}
```

## License

Code and weights are released under the [MIT License](LICENSE). The benchmark designs
keep the terms of their original sources. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
covers the files in this repository that derive from them.
