"""Locations used by the package. Data downloads go to a cache outside the repository."""
import os
import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("NOISECOIN_RESULTS", EXPERIMENT_ROOT / "results"))
RAW = RESULTS / "raw"
DATA_CACHE = Path(os.environ.get("NOISECOIN_DATA", Path.home() / ".cache" / "noisecoin"))
# Datasets already downloaded and hash-checked by earlier experiments of this programme are reused if present.
SHARED_CACHES = [DATA_CACHE, Path.home() / ".cache" / "fisherglide", Path.home() / ".cache" / "bitprice"]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
