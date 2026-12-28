"""Repository layout and external tools. Every setting can be overridden from the environment."""
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("MGGO_ROOT", Path(__file__).resolve().parent.parent))
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = Path(os.environ.get("MGGO_RESULTS", ROOT / "results"))
TMPDIR = Path(os.environ.get("MGGO_TMPDIR", tempfile.gettempdir()))

# Optional baselines
NGSPICE = Path(os.environ.get("NGSPICE", shutil.which("ngspice") or "ngspice"))
AMGX_ROOT = Path(os.environ.get("AMGX_ROOT", ROOT / "third_party/AMGX/build"))
AMGX_CFGDIR = Path(os.environ.get("AMGX_CFGDIR", AMGX_ROOT.parent / "src/configs"))
AMGX_CFG = Path(os.environ.get("AMGX_CFG", AMGX_CFGDIR / "PCGF_CLASSICAL_V_JACOBI.json"))
AMGX_MTX = Path(os.environ.get("AMGX_MTX", TMPDIR / "mggo_amgx/mtx"))
AMGX_WORK = Path(os.environ.get("AMGX_WORK", TMPDIR / "mggo_amgx/work"))

# Optional data-generation tools (OpenROAD flow)
ORFS_FLOW = Path(os.environ.get("ORFS_FLOW", ROOT / "third_party/OpenROAD-flow-scripts/flow"))
OPENROAD = os.environ.get("OPENROAD", shutil.which("openroad") or "openroad")
YOSYS = os.environ.get("YOSYS", shutil.which("yosys") or "yosys")
ORFS_WORK = Path(os.environ.get("ORFS_WORK", TMPDIR / "mggo_orfs"))
