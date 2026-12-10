"""One training run.

Every arm on a cell uses the same optimiser (SGD with momentum), the same initial weights for a given seed, the same
minibatch sequence for a given seed and batch size, and a cosine learning-rate decay to zero over its step budget.
Arms differ only in what the configuration states:

    mode, sigma      operand noise in the training forward pass (noise_models.NoiseSetting)
    dropout          Bernoulli dropout on the input of every layer after the first
    wd_mult          multiplies the cell's weight decay
    steps_mult       multiplies the step budget (the minibatch sequence is extended; its prefix is shared)
    batch            replaces the cell's batch size (gradient-noise control)
    quant_bits       fake-quantized weights with a straight-through gradient (quantization-aware training)
    swa              stochastic weight averaging: the cosine schedule runs until `swa_start` of the budget, the
                     learning rate is then held at its value there, and the weights are averaged uniformly every
                     `swa_every` steps until the end; the average is the trained model (the networks have no
                     normalisation layers, so no statistics need recomputing)

Diagnostics: every `diag_every` steps the minibatch loss, the gradient norm and the relative update size
||delta theta|| / ||theta||. At the end, two gradient-variance diagnostics at the trained weights on a fixed set
of training examples: the variance from minibatch sampling (clean forward passes over `diag_draws` minibatches) and
the variance from operand noise at a fixed reference setting (combined noise at `diag_sigma`, `diag_draws` draws on
one minibatch). Both are traces of the empirical covariance of the flattened gradient.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .noise_models import NoiseSetting
from .noisy_layers import ForwardContext
from .reproducibility import rng, torch_gen


def batch_indices(cfg: dict, cell: str, seed: int, n_train: int, batch: int, steps: int) -> np.ndarray:
    """The minibatch sequence for (cell, seed, batch size): epochs of random permutations, cut into batches."""
    g = rng(cfg["experiment_seed"], cell, seed, "batches", batch)
    need, out = steps * batch, []
    while sum(len(o) for o in out) < need:
        out.append(g.permutation(n_train))
    return np.concatenate(out)[:need].reshape(steps, batch)


def _flat_grad(model) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def _grad_trace_cov(grads: list[torch.Tensor]) -> float:
    g = torch.stack(grads)
    return float(((g - g.mean(0)) ** 2).sum(1).mean() * len(grads) / (len(grads) - 1))


def train(model, data, arm: dict, tc: dict, cfg: dict, cell: str, seed: int, arm_name: str) -> dict:
    n_layers = len(model.layers)
    steps = int(round(tc["steps"] * arm.get("steps_mult", 1.0)))
    batch = int(arm.get("batch", tc["batch"]))
    lr0, mom = float(tc["lr"]), float(tc["momentum"])
    wd = float(tc["weight_decay"]) * float(arm.get("wd_mult", 1.0))
    noise = NoiseSetting.uniform_layers(arm.get("mode", "none"), float(arm.get("sigma", 0.0)), n_layers)
    ctx = ForwardContext(noise=noise, gen=torch_gen(cfg["experiment_seed"], cell, seed, "train_noise", arm_name),
                         dropout=float(arm.get("dropout", 0.0)),
                         dropout_gen=torch_gen(cfg["experiment_seed"], cell, seed, "dropout", arm_name),
                         quant_bits=arm.get("quant_bits"))
    opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=mom, weight_decay=wd)
    idx = torch.from_numpy(batch_indices(cfg, cell, seed, len(data.y_train), batch, steps))
    swa = bool(arm.get("swa", False))
    swa_start = int(steps * tc.get("swa_start", 0.75))
    swa_every = int(tc.get("swa_every", 50))
    lr_at = lambda s: 0.5 * lr0 * (1.0 + math.cos(math.pi * s / steps))
    avg, n_avg = None, 0
    diag = {"step": [], "loss": [], "grad_norm": [], "update_ratio": [], "lr": []}
    diverged = False
    model.train()
    c0, w0 = time.process_time(), time.perf_counter()
    for s in range(steps):
        lr = lr_at(min(s, swa_start)) if swa and s >= swa_start else lr_at(s)
        for group in opt.param_groups:
            group["lr"] = lr
        b = idx[s]
        record = s % tc["diag_every"] == 0 or s == steps - 1
        before = torch.cat([p.detach().reshape(-1) for p in model.parameters()]) if record else None
        opt.zero_grad(set_to_none=False)
        loss = F.cross_entropy(model(data.x_train[b], ctx), data.y_train[b])
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        opt.step()
        if record:
            after = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
            diag["step"].append(s)
            diag["loss"].append(float(loss.detach()))
            diag["grad_norm"].append(float(_flat_grad(model).norm()))
            diag["update_ratio"].append(float((after - before).norm() / before.norm().clamp_min(1e-12)))
            diag["lr"].append(lr)
        if swa and s >= swa_start and (s - swa_start) % swa_every == 0:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            avg = sd if avg is None else {k: avg[k] + (sd[k] - avg[k]) / (n_avg + 1) for k in avg}
            n_avg += 1
    cpu_train, wall_train = time.process_time() - c0, time.perf_counter() - w0
    if swa and avg is not None:
        model.load_state_dict(avg)
    model.eval()
    out = {"steps": steps, "batch": batch, "weight_decay": wd, "cpu_train_s": cpu_train, "wall_train_s": wall_train,
           "diverged": diverged, "swa_snapshots": n_avg, "diagnostics": diag}
    if not diverged:
        out.update(gradient_variance(model, data, tc, cfg, cell, seed))
    return out


def gradient_variance(model, data, tc: dict, cfg: dict, cell: str, seed: int) -> dict:
    """Traces of the gradient covariance at the trained weights: minibatch sampling, and operand noise at the
    reference setting (combined noise at diag_sigma) on one fixed minibatch."""
    k, bs = int(tc["diag_draws"]), int(tc["batch"])
    g = rng(cfg["experiment_seed"], cell, seed, "batches", "diagnostic")
    picks = [torch.from_numpy(g.choice(len(data.y_train), size=bs, replace=False)) for _ in range(k)]
    model.train()
    sample_grads = []
    for b in picks:
        model.zero_grad()
        F.cross_entropy(model(data.x_train[b]), data.y_train[b]).backward()
        sample_grads.append(_flat_grad(model).clone())
    ref = NoiseSetting.uniform_layers("combined", float(tc["diag_sigma"]), len(model.layers))
    gen = torch_gen(cfg["experiment_seed"], cell, seed, "train_noise", "diagnostic")
    noise_grads = []
    for _ in range(k):
        model.zero_grad()
        F.cross_entropy(model(data.x_train[picks[0]], ForwardContext(noise=ref, gen=gen)),
                        data.y_train[picks[0]]).backward()
        noise_grads.append(_flat_grad(model).clone())
    model.zero_grad()
    model.eval()
    return {"grad_var_sampling": _grad_trace_cov(sample_grads), "grad_var_noise": _grad_trace_cov(noise_grads),
            "grad_mean_norm": float(torch.stack(sample_grads).mean(0).norm())}


def clone_model(model):
    return copy.deepcopy(model)
