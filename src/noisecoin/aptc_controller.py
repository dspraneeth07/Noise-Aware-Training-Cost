"""Layer-wise precision allocation and the Adaptive Precision Tolerance Controller (APTC).

Given a trained network, choose a noise level sigma_l for each layer l from a grid G to minimise the MAC-weighted
proxy cost C(sigma) = sum_l MAC_l E(sigma_l) / (E0 sum_l MAC_l) subject to an accuracy-loss budget delta (percentage
points, relative to the same network's clean accuracy). Accuracy is estimated on validation half V1, with
independent noise draws for each candidate allocation; because the best candidates are picked on noisy estimates,
V1 accuracy of a chosen allocation is optimistic, so the chosen allocation is scored again on V2, which no choice has
seen, and V2 is what is reported.
Combined noise (weights and inputs of the layer) is used throughout.

    fixed        sigma_l = 0 for every layer (full precision)
    global       one sigma for every layer: the largest g in G with acc(g, ..., g) >= acc_0 - delta
    sensitivity  each layer alone: the largest g with acc(0, .., g at l, .., 0) >= acc_0 - delta / L, then all
                 layers together (the per-layer budgets are additive only to first order, so the joint allocation
                 can overrun the budget; that is reported, not repaired)
    aptc         greedy on the joint network: start at 0; at each step consider raising one layer to its next grid
                 value; among the candidates that keep acc >= acc_0 - delta, take the one with the largest proxy
                 saving gained per point of accuracy lost (a loss below 0.05 points counts as 0.05); stop when no
                 candidate is feasible

APTC is a research hypothesis: the cost ranking it optimises is the proxy's, so its advantage, if any, is a
model-dependent result.
"""
from __future__ import annotations

import numpy as np

from .energy_proxy import mac_weighted_cost
from .evaluation_engine import evaluate
from .noise_models import NoiseSetting


class _Scorer:
    def __init__(self, model, data, cfg, cell, seed, draws, chunk, quant_bits):
        self.model, self.data, self.cfg, self.cell, self.seed = model, data, cfg, cell, seed
        self.draws, self.chunk, self.quant_bits = draws, chunk, quant_bits
        self.cache: dict[tuple, dict] = {}
        self.evaluations = 0

    def __call__(self, sigmas: tuple) -> dict:
        if sigmas not in self.cache:
            st = {"key": "aptc-" + "-".join(f"{s:g}" for s in sigmas), "noise": NoiseSetting.per_layer(list(sigmas)),
                  "quant_bits": self.quant_bits}
            r = evaluate(self.model, self.data.x_val, self.data.y_val, self.data.half, self.chunk, st, self.draws,
                         self.cfg, self.cell, self.seed)
            self.cache[sigmas] = {"v1": 100 * float(np.mean(r["v1"])), "v2": 100 * float(np.mean(r["v2"]))}
            self.evaluations += 1
        return self.cache[sigmas]


def allocate(model, data, cfg: dict, cell: str, seed: int, quant_bits: int | None = None) -> dict:
    ac = cfg["aptc"]
    grid = [float(g) for g in ac["grid"]]
    delta = float(ac["delta_pp"])
    kappa, sigma0 = float(cfg["proxy"]["default"]["kappa"]), float(cfg["proxy"]["default"]["sigma0"])
    macs = model.macs()
    L = len(model.layers)
    score = _Scorer(model, data, cfg, cell, seed, int(cfg["cells"][cell]["eval"]["aptc_draws"]),
                    cfg["cells"][cell]["eval"]["chunk"], quant_bits)
    zero = tuple([0.0] * L)
    a0 = score(zero)
    floor = a0["v1"] - delta
    cost = lambda s: mac_weighted_cost(s, macs, kappa, sigma0)

    plans: dict[str, tuple] = {"fixed": zero}
    best = zero
    for g in grid[1:]:
        if score(tuple([g] * L))["v1"] >= floor:
            best = tuple([g] * L)
    plans["global"] = best
    per = []
    for l in range(L):
        chosen = 0.0
        for g in grid[1:]:
            s = [0.0] * L
            s[l] = g
            if score(tuple(s))["v1"] >= a0["v1"] - delta / L:
                chosen = g
        per.append(chosen)
    plans["sensitivity"] = tuple(per)
    cur, steps = list(zero), []
    while True:
        cands = []
        here = score(tuple(cur))["v1"]
        for l in range(L):
            i = grid.index(cur[l])
            if i + 1 >= len(grid):
                continue
            nxt = list(cur)
            nxt[l] = grid[i + 1]
            acc = score(tuple(nxt))["v1"]
            if acc < floor:
                continue
            gain = cost(cur) - cost(nxt)
            cands.append((gain / max(here - acc, 0.05), l, nxt))
        if not cands:
            break
        _, l, cur = max(cands, key=lambda c: (c[0], -c[1]))
        steps.append(l)
    plans["aptc"] = tuple(cur)
    # Final scoring on V2 with fresh noise draws (a separate generator key), so neither the examples nor the noise
    # realisations that guided the choice are reused.
    ec = cfg["cells"][cell]["eval"]

    def final(s: tuple) -> float:
        st = {"key": "aptc-final-" + "-".join(f"{x:g}" for x in s), "noise": NoiseSetting.per_layer(list(s)),
              "quant_bits": quant_bits}
        r = evaluate(model, data.x_val, data.y_val, data.half, ec["chunk"], st, ec["draws"], cfg, cell, seed)
        return 100 * float(np.mean(r["v2"]))

    ref_v2 = final(zero)
    out = {"delta_pp": delta, "acc0_v1": a0["v1"], "acc0_v2": ref_v2, "evaluations": None, "plans": {}}
    for name, s in plans.items():
        v2 = ref_v2 if s == zero else final(s)
        out["plans"][name] = {"sigmas": list(s), "cost": cost(s), "saving": 1.0 - cost(s),
                              "acc_v1": score(s)["v1"], "acc_v2": v2, "loss_v2_pp": ref_v2 - v2,
                              "within_budget_v2": bool(ref_v2 - v2 <= delta)}
    out["aptc_order"] = steps
    out["evaluations"] = score.evaluations
    return out
