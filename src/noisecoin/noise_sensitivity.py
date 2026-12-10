"""The evaluation surfaces of one trained model (MATHEMATICAL_AUDIT.md, section 3).

    gauss_combined, gauss_weight, gauss_activation   Gaussian operand noise on every layer, sigma_eval grid
    uniform_combined                                 uniform operand noise of the same variance, sigma_eval grid
    bitflip                                          int8 weights with independent bit flips, rate grid
    ptq                                              post-training weight quantization, bit-width grid

Together with the training arms these give A(sigma_train, sigma_eval) for the full cross matrix, for every noise
mode and for the alternative error models of the noise-distribution audit.
"""
from __future__ import annotations

import numpy as np

from .evaluation_engine import evaluate
from .noise_models import NoiseSetting


def settings(cfg: dict, n_layers: int, quant_bits: int | None) -> list[tuple[str, int, dict]]:
    """(family, level index, setting) for every evaluation of one model."""
    out = []
    grid = cfg["noise"]["sigma_eval"]
    for fam, mode, kind in (("gauss_combined", "combined", "gaussian"), ("gauss_weight", "weight", "gaussian"),
                            ("gauss_activation", "activation", "gaussian"), ("uniform_combined", "combined", "uniform")):
        for i, s in enumerate(grid):
            out.append((fam, i, {"key": f"{fam}-{s}", "noise": NoiseSetting.uniform_layers(mode, s, n_layers, kind),
                                 "quant_bits": quant_bits}))
    for i, p in enumerate(cfg["noise"]["bitflip_rates"]):
        out.append(("bitflip", i, {"key": f"bitflip-{p}", "bitflip": float(p), "quant_bits": quant_bits}))
    for i, b in enumerate(cfg["noise"]["ptq_bits"]):
        out.append(("ptq", i, {"key": f"ptq-{b}", "ptq_bits": int(b), "quant_bits": quant_bits}))
    return out


def surfaces(model, data, cfg: dict, cell: str, seed: int, quant_bits: int | None) -> tuple[dict, dict]:
    """Arrays {family_split: [levels, draws]} on the validation set and the evaluation CPU time per family."""
    ec = cfg["cells"][cell]["eval"]
    arrays: dict[str, list] = {}
    cpu: dict[str, float] = {}
    cache: dict[str, dict] = {}
    for fam, i, st in settings(cfg, len(model.layers), quant_bits):
        noise = st.get("noise")
        if noise is not None and not noise.active() and "clean" in cache:
            r = cache["clean"]                       # sigma_eval = 0 is the same clean pass for every family
        else:
            r = evaluate(model, data.x_val, data.y_val, data.half, ec["chunk"], st, ec["draws"], cfg, cell, seed)
            if noise is not None and not noise.active():
                cache["clean"] = r
        for split in ("v1", "v2", "full", "nll"):
            row = np.full(ec["draws"], np.nan)
            row[: len(r[split])] = r[split]
            arrays.setdefault(f"{fam}_{split}", []).append(row)
        # CPU seconds per validation pass at this level (the shared clean pass is counted once, at its first use)
        arrays.setdefault(f"{fam}_cpu_per_pass", []).append(r["cpu_s"] / r["draws"])
        arrays.setdefault(f"{fam}_wall_per_pass", []).append(r["wall_s"] / r["draws"])
        cpu[fam] = cpu.get(fam, 0.0) + r["cpu_s"]
    return {k: np.array(v) for k, v in arrays.items()}, cpu
