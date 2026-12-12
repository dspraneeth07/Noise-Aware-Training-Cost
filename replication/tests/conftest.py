"""Puts replication/ on the path; repl_common then adds ../src and the repository root, as the original tests do."""
import sys
from pathlib import Path

REPLICATION = Path(__file__).resolve().parents[1]
if str(REPLICATION) not in sys.path:
    sys.path.insert(0, str(REPLICATION))

import pytest  # noqa: E402

import repl_common  # noqa: E402,F401


@pytest.fixture(scope="session")
def repl_cfg():
    import repl_common as rc

    return rc.load_replication_config()


@pytest.fixture(scope="session")
def orig_cfg():
    import repl_common as rc
    from noisecoin.reproducibility import load_config

    return load_config(rc.ORIGINAL_CONFIG)
