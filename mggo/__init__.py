"""MGGO: a learned multigrid preconditioner for static IR drop."""
import os

# Settings the released checkpoints were trained and evaluated with.
os.environ.setdefault("MGGO_COARSE", "exact")     # direct solve on the coarsest level
os.environ.setdefault("MGGO_LMAX_CAP", "4.0")     # spectral-radius cap of the smoother
