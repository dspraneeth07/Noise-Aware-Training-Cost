import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def small_cfg():
    import noisecoin  # noqa: F401
    from noisecoin.reproducibility import load_config

    return load_config(ROOT / "config.small.yaml")


@pytest.fixture
def cfg(small_cfg):
    return copy.deepcopy(small_cfg)
