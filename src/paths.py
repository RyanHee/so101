"""Project file locations. Paths are relative to the project root regardless of the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"                        # YOLO / SAM models
CONFIG = ROOT / "config"                        # Real-robot calibration results
DATA = ROOT / "data"                            # Assets, training data, and real-robot recordings (only real_test is committed)
DATASETS = DATA / "datasets"
REAL2SIM = DATA / "real2sim"                    # Real-robot recordings (LeRobot format) and desk photos with the arm removed
OUT = ROOT / "output"                           # Screenshots, videos, and training logs; safe to delete
ROBOT = ROOT / "robotstudio_so101"              # MuJoCo robot arm model
FRANKA = ROOT / "third_party" / "franka_emika_panda"   # Franka Panda model (from MuJoCo Menagerie, Apache-2.0)


def at_root(p):
    """Resolve relative paths from the project root; preserve absolute paths"""
    return ROOT / p


def out(name):
    """Return a path under output/, creating the directory if needed"""
    OUT.mkdir(exist_ok=True); return OUT / name


def model(name):
    """Find a model at the given path, then in models/. Fail if missing to prevent YOLO from downloading a file with the same name"""
    for f in (Path(name), ROOT / name, MODELS / name):
        if f.is_file(): return f
    raise SystemExit(f"Model file not found: {name} (place it in models/)")


def recording():
    """LeRobot dataset directory under data/real2sim/"""
    d = sorted(p for p in REAL2SIM.glob("*") if (p / "data").is_dir())
    if not d: raise SystemExit(f"Real-robot recordings not found; place the LeRobot dataset in {REAL2SIM}")
    return d[0]
