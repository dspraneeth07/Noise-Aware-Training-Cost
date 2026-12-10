"""Seeds, configuration, hashes, checksums and the environment record.

Every random quantity of a run comes from a numpy SeedSequence keyed by (experiment seed, cell, run seed, purpose,
extra keys). Purposes "init" and "batches" do not depend on the training arm, so every arm on the same cell and seed
starts from the same weights and sees the same minibatches (a paired design). Training noise, dropout masks and
evaluation noise have their own purposes. Evaluation noise depends on the evaluation setting and the draw but not on
the arm, so two models evaluated at the same setting see the same random perturbation multipliers wherever their
shapes agree (common random numbers).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ._paths import EXPERIMENT_ROOT

PURPOSES = ("data", "init", "batches", "train_noise", "dropout", "eval_noise", "aptc", "test")
MODES = ("none", "weight", "activation", "combined")


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else EXPERIMENT_ROOT / "config.yaml"
    if not p.is_absolute() and not p.exists():
        p = EXPERIMENT_ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Fail early on a configuration that cannot describe a valid experiment."""
    for key in ("experiment", "experiment_seed", "cells", "arms", "seeds", "bootstrap", "noise", "proxy", "analysis"):
        if key not in cfg:
            raise ValueError(f"config is missing '{key}'")
    for s in cfg["noise"]["sigma_train"] + cfg["noise"]["sigma_eval"]:
        if not 0.0 <= s < 1.0:
            raise ValueError(f"noise level {s} outside [0, 1)")
    if cfg["noise"]["sigma_train"][0] != 0.0 or cfg["noise"]["sigma_eval"][0] != 0.0:
        raise ValueError("both noise grids must start at 0")
    for name, arm in cfg["arms"].items():
        if arm.get("mode", "none") not in MODES:
            raise ValueError(f"arm {name}: unknown noise mode {arm.get('mode')}")
        if not 0.0 <= arm.get("dropout", 0.0) < 1.0:
            raise ValueError(f"arm {name}: dropout must be in [0, 1)")
    for name, cell in cfg["cells"].items():
        t = cell["train"]
        if t["steps"] < 1 or t["batch"] < 1 or t["lr"] <= 0:
            raise ValueError(f"{name}: invalid training settings")


def preregistration_hash(root: Path = EXPERIMENT_ROOT) -> str:
    """sha256 of the FROZEN block of PREREGISTRATION.md, a separator and config.yaml (CONTRIBUTING.md)."""
    read = lambda f: (root / f).read_text(encoding="utf-8").replace("\r\n", "\n")
    block = read("PREREGISTRATION.md").split("<!-- FROZEN:BEGIN -->")[1].split("<!-- FROZEN:END -->")[0]
    return hashlib.sha256((block + "\n---\n" + read("config.yaml")).encode()).hexdigest()


def config_hash(root: Path = EXPERIMENT_ROOT) -> str:
    return hashlib.sha256((root / "config.yaml").read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()


def check_frozen(root: Path = EXPERIMENT_ROOT) -> str:
    meta = yaml.safe_load((root / "metadata.yaml").read_text(encoding="utf-8"))
    recorded = (meta.get("preregistration") or {}).get("sha256")
    actual = preregistration_hash(root)
    if recorded != actual:
        raise SystemExit(f"preregistration not frozen or changed: recorded {recorded}, actual {actual}")
    return actual


def _key(text: str) -> int:
    return zlib.crc32(text.encode())


def seed_for(experiment_seed: int, cell: str, seed: int, purpose: str, *extra: int | str) -> int:
    """A 63-bit seed that depends only on (experiment seed, cell, run seed, purpose, extra keys)."""
    if purpose not in PURPOSES:
        raise ValueError(purpose)
    keys = [int(experiment_seed), _key(cell), int(seed), PURPOSES.index(purpose)] + [
        e if isinstance(e, int) else _key(str(e)) for e in extra]
    return int(np.random.SeedSequence(keys).generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)


def rng(experiment_seed: int, cell: str, seed: int, purpose: str, *extra: int | str) -> np.random.Generator:
    return np.random.default_rng(seed_for(experiment_seed, cell, seed, purpose, *extra))


def torch_gen(experiment_seed: int, cell: str, seed: int, purpose: str, *extra: int | str):
    import torch

    g = torch.Generator()
    g.manual_seed(seed_for(experiment_seed, cell, seed, purpose, *extra))
    return g


def checksum(*arrays: Any) -> str:
    """A short, exact fingerprint of arrays or tensors (bytes of float64 / int64 copies)."""
    h = hashlib.sha256()
    for a in arrays:
        if hasattr(a, "detach"):
            a = a.detach().numpy()
        a = np.ascontiguousarray(np.asarray(a))
        a = a.astype(np.float64 if a.dtype.kind == "f" else np.int64)
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def environment() -> dict:
    import psutil
    import torch

    return {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
            "memory_bytes": psutil.virtual_memory().total, "torch_threads": torch.get_num_threads()}


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")
    os.replace(tmp, path)


def _default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
