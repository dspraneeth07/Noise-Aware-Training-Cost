"""The whole pipeline at toy size, in a temporary folder: a few training steps per run on the two Level A cells,
three arms, two seeds, then the analysis restricted to what exists. It checks the code, not the hypotheses."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

from .experiment_runner import run_one


def smoke(cfg: dict, out: Path | None = None) -> dict:
    c = copy.deepcopy(cfg)
    for cell in c["cells"].values():
        cell["train"]["steps"] = 40
        cell["eval"]["draws"] = 2
        cell["eval"]["aptc_draws"] = 1
    c["aptc"]["grid"] = [0.0, 0.1, 0.3]
    raw = Path(out or tempfile.mkdtemp(prefix="noisecoin-smoke-"))
    done = []
    for cell in ("A_moons", "A_mixture"):
        for arm in ("clean", "comb_0.1", "dropout_0.1"):
            for seed in (0, 1):
                r = run_one({"stage": "smoke", "cell": cell, "arm": arm, "seed": seed}, c, raw)
                done.append(r["run_id"])
    return {"runs": done, "folder": str(raw)}
