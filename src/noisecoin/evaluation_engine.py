"""Accuracy of a trained model under one evaluation setting.

A setting is either a noise setting (Gaussian or uniform operand noise, per layer) or a deterministic weight
transformation (post-training quantization, or int8 bit flips, which are random but drawn per draw). For a random
setting the validation set is passed `draws` times, each with fresh noise; the weight perturbation is redrawn for
every chunk of `chunk` examples, as in training (one static perturbation per forward call). For each draw the
accuracy on the two fixed validation halves V1 and V2 is recorded, so a choice made on V1 can be scored on V2.

Evaluation noise comes from generators keyed by (cell, seed, setting, draw) and not by the training arm, so all arms
of one seed meet the same random multipliers at the same setting (common random numbers); this reduces the variance
of paired differences between arms without biasing either arm.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .noise_models import NoiseSetting, bitflip_int8, quantize
from .noisy_layers import ForwardContext
from .reproducibility import torch_gen


@torch.no_grad()
def _pass(model, x, y, half: int, chunk: int, ctx: ForwardContext) -> tuple[float, float, float, float]:
    correct = torch.zeros(len(y), dtype=torch.bool)
    nll = 0.0
    for i in range(0, len(y), chunk):
        logits = model(x[i : i + chunk], ctx)
        correct[i : i + chunk] = logits.argmax(1) == y[i : i + chunk]
        nll += float(F.cross_entropy(logits, y[i : i + chunk], reduction="sum"))
    c = correct.float()
    return float(c[:half].mean()), float(c[half:].mean()), float(c.mean()), nll / len(y)


def evaluate(model, x, y, half: int, chunk: int, setting: dict, draws: int, cfg: dict, cell: str,
             seed: int) -> dict:
    """setting: {"key": str, "noise": NoiseSetting | None, "ptq_bits": int | None, "bitflip": float | None,
    "quant_bits": int | None (the model's own training quantization)}."""
    noise: NoiseSetting | None = setting.get("noise")
    random = (noise is not None and noise.active()) or setting.get("bitflip") is not None
    n = draws if random else 1
    v1, v2, full, nll = (np.zeros(n) for _ in range(4))
    t0, w0 = time.process_time(), time.perf_counter()
    for d in range(n):
        gen = torch_gen(cfg["experiment_seed"], cell, seed, "eval_noise", setting["key"], d)
        override = None
        if setting.get("ptq_bits") or setting.get("bitflip") is not None:
            override = {}
            for l, m in enumerate(model.layers):
                w = m.weight.detach()
                if setting.get("quant_bits"):
                    w = quantize(w, setting["quant_bits"])
                override[l] = (quantize(w, setting["ptq_bits"]) if setting.get("ptq_bits")
                               else bitflip_int8(w, setting["bitflip"], gen))
        ctx = ForwardContext(noise=noise or NoiseSetting(), gen=gen, quant_bits=setting.get("quant_bits"),
                             weight_override=override)
        v1[d], v2[d], full[d], nll[d] = _pass(model, x, y, half, chunk, ctx)
    # CPU time has a coarse tick on Windows (15.6 ms), so wall time is recorded too; both are per call to evaluate
    return {"v1": v1, "v2": v2, "full": full, "nll": nll, "cpu_s": time.process_time() - t0,
            "wall_s": time.perf_counter() - w0, "draws": n}
