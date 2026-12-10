"""The decision-dependent crossover (MATHEMATICAL_AUDIT.md, section 5).

Deployment policy. For each evaluation noise level e, deploy the training arm (clean or combined noise at one of the
training levels) with the highest mean accuracy on validation half V1 at e; report its accuracy on half V2. This keeps
the choice of training noise from inflating the accuracy it is scored on.

Constrained crossover. With reference accuracy A_ref (the clean-trained network evaluated without noise, on V2) and
tolerance delta, the feasible set is {e : A_pol(e) >= A_ref - delta}, and the crossover is its largest member,
sigma*. Because every admissible proxy is strictly decreasing in sigma, minimising the proxy under the accuracy
constraint selects sigma* whatever kappa and sigma0 are: the location of the constrained crossover does not depend
on the energy model, only the size of the modelled saving S(sigma*) = kappa ln(1 + sigma*/sigma0) does. sigma* = 0
means no noise level is tolerable, and the saving is 0. The feasible set need not be an interval; whether it is, is
reported.

Utility crossover. J(e) = A_pol(e) - lambda E(e)/E0, with A in percentage points and lambda in points per unit of
E0; sigma*_lambda = argmax_e J(e). Unlike the constrained crossover, it depends on the proxy's parameters.

Uncertainty: seeds are resampled with replacement and the whole calculation is repeated (percentile intervals).
"""
from __future__ import annotations

import numpy as np

from .energy_proxy import proxy, saving, thermal


def policy_curve(v1: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v1, v2: [seeds, train arms, eval levels] accuracy in points. Returns (chosen arm per level, V2 accuracy)."""
    m1, m2 = np.nanmean(v1, 0), np.nanmean(v2, 0)
    best = np.argmax(m1, axis=0)
    return best, m2[best, np.arange(m2.shape[1])]


def constrained(v1: np.ndarray, v2: np.ndarray, grid, delta: float) -> dict:
    best, pol = policy_curve(v1, v2)
    ref = float(np.nanmean(v2[:, 0, 0]))
    feas = pol >= ref - delta
    idx = int(np.max(np.nonzero(feas)[0])) if feas.any() else 0
    contiguous = bool(feas[: idx + 1].all()) if feas.any() else True
    return {"sigma_star": float(grid[idx]) if feas.any() else 0.0, "index": idx, "reference": ref,
            "policy": pol.tolist(), "chosen_arm": best.tolist(), "feasible": feas.tolist(),
            "feasible_is_interval": contiguous, "accuracy_at_star": float(pol[idx])}


def utility(v1, v2, grid, lam: float, kappa: float, sigma0: float) -> dict:
    _, pol = policy_curve(v1, v2)
    j = pol - lam * proxy(np.asarray(grid, float), kappa, sigma0)
    i = int(np.argmax(j))
    return {"lambda": lam, "sigma_star": float(grid[i]), "J": j.tolist()}


def bootstrap(v1, v2, grid, delta: float, kappa: float, sigma0: float, n_boot: int, seed: int,
              level: float) -> dict:
    """Crossover location and default-proxy saving with seed-resampling intervals; also the bootstrap sample of
    sigma*, which the sensitivity analysis reuses (sigma* does not depend on the proxy)."""
    g = np.random.default_rng(seed)
    n = v1.shape[0]
    stars = np.empty(n_boot)
    for b in range(n_boot):
        i = g.integers(0, n, n)
        stars[b] = constrained(v1[i], v2[i], grid, delta)["sigma_star"]
    point = constrained(v1, v2, grid, delta)
    a = (1 - level) / 2
    sav = saving(stars, kappa, sigma0)
    return {"point": point, "sigma_star": {"estimate": point["sigma_star"], "ci_low": float(np.quantile(stars, a)),
                                           "ci_high": float(np.quantile(stars, 1 - a))},
            "saving": {"estimate": float(saving(point["sigma_star"], kappa, sigma0)),
                       "ci_low": float(np.quantile(sav, a)), "ci_high": float(np.quantile(sav, 1 - a)),
                       "n": n, "level": level},
            "sigma_star_distribution": {f"{s:g}": float(np.mean(stars == s)) for s in grid},
            "_stars": stars}


def sensitivity(stars: np.ndarray, point_star: float, rows: list[dict], level: float) -> list[dict]:
    """Modelled saving at the crossover for every admissible (kappa, sigma0) row; inadmissible rows get None."""
    a = (1 - level) / 2
    out = []
    for r in rows:
        if not r["admissible"]:
            out.append({**r, "saving": None})
            continue
        s = saving(stars, r["kappa"], r["sigma0"])
        out.append({**r, "saving": {"estimate": float(saving(point_star, r["kappa"], r["sigma0"])),
                                    "ci_low": float(np.quantile(s, a)), "ci_high": float(np.quantile(s, 1 - a))}})
    return out


def thermal_savings(stars: np.ndarray, point_star: float, refs, level: float) -> list[dict]:
    a = (1 - level) / 2
    out = []
    for r in refs:
        s = 1.0 - thermal(stars, r)
        out.append({"sigma_ref": float(r), "estimate": float(1.0 - thermal(point_star, r)),
                    "ci_low": float(np.quantile(s, a)), "ci_high": float(np.quantile(s, 1 - a))})
    return out
