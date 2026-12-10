"""Paired comparisons over seeds and the preregistered decision rules (PREREGISTRATION.md).

Three rules are used. `outcome` (superiority with an equivalence margin), `threshold_outcome` (an estimate must reach
a stated value: supported if the lower bound is at or above it, refuted if the upper bound is below it) and
`two_sided_outcome` (a difference exists in either direction: supported if the interval excludes zero, refuted if it
lies inside the equivalence band).

The sampling unit is the seed. Every comparison pairs two strategies on the same seeds and uses a percentile
bootstrap over seeds. Effects:

    improvement(base, treat)  100 * (mean(base) - mean(treat)) / mean(base)   for costs (positive = treat cheaper)
    difference(base, treat)   mean(treat - base)                              for scores (positive = treat higher)

Outcome of one comparison with interval [lo, hi] and equivalence margin δ:
    SUPPORTED     lo > 0                     (treat significantly better)
    REFUTED       hi < 0 (significantly worse), or -δ < lo and hi < δ (equivalent within the margin)
    INCONCLUSIVE  otherwise
MEASUREMENT-LIMITED replaces all three when the outcome needs measured energy and no valid measurement exists.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

SUPPORTED, REFUTED, INCONCLUSIVE, LIMITED = "SUPPORTED", "REFUTED", "INCONCLUSIVE", "MEASUREMENT-LIMITED"


def improvement(base: np.ndarray, treat: np.ndarray) -> float:
    return float(100.0 * (np.mean(base) - np.mean(treat)) / np.mean(base))


def difference(base: np.ndarray, treat: np.ndarray) -> float:
    return float(np.mean(np.asarray(treat) - np.asarray(base)))


def ratio(base: np.ndarray, treat: np.ndarray) -> float:
    return float(np.mean(treat) / np.mean(base))


def paired_bootstrap(base, treat, stat: Callable, n_boot: int, seed: int, level: float = 0.95) -> dict:
    base, treat = np.asarray(base, float), np.asarray(treat, float)
    if len(base) != len(treat) or len(base) < 2:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(len(base))}
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(base), size=(n_boot, len(base)))
    boots = np.array([stat(base[i], treat[i]) for i in idx])
    a = (1 - level) / 2
    return {"estimate": stat(base, treat), "ci_low": float(np.nanquantile(boots, a)),
            "ci_high": float(np.nanquantile(boots, 1 - a)), "n": int(len(base)), "level": level}


def outcome(ci: dict, margin: float) -> str:
    lo, hi = ci["ci_low"], ci["ci_high"]
    if not np.isfinite(lo) or not np.isfinite(hi):
        return INCONCLUSIVE
    if lo > 0:
        return SUPPORTED
    if hi < 0 or (lo > -margin and hi < margin):
        return REFUTED
    return INCONCLUSIVE


def interval(values, n_boot: int, seed: int, level: float = 0.95) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) < 2:
        return {"estimate": float(np.mean(v)) if len(v) else float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n": int(len(v))}
    g = np.random.default_rng(seed)
    boots = v[g.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    a = (1 - level) / 2
    return {"estimate": float(v.mean()), "ci_low": float(np.quantile(boots, a)),
            "ci_high": float(np.quantile(boots, 1 - a)), "n": int(len(v)), "sd": float(v.std(ddof=1))}


def threshold_outcome(ci: dict, threshold: float) -> str:
    lo, hi = ci["ci_low"], ci["ci_high"]
    if not np.isfinite(lo) or not np.isfinite(hi):
        return INCONCLUSIVE
    if lo >= threshold:
        return SUPPORTED
    if hi < threshold:
        return REFUTED
    return INCONCLUSIVE


def two_sided_outcome(ci: dict, margin: float) -> str:
    lo, hi = ci["ci_low"], ci["ci_high"]
    if not np.isfinite(lo) or not np.isfinite(hi):
        return INCONCLUSIVE
    if lo > 0 or hi < 0:
        return SUPPORTED
    if lo > -margin and hi < margin:
        return REFUTED
    return INCONCLUSIVE


def bootstrap_stat(values: np.ndarray, stat: Callable, n_boot: int, seed: int, level: float = 0.95) -> dict:
    """Percentile bootstrap of any statistic of a [seeds, ...] array, resampling seeds."""
    v = np.asarray(values, float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.array([stat(v[i]) for i in idx], dtype=float)
    a = (1 - level) / 2
    return {"estimate": float(stat(v)), "ci_low": float(np.nanquantile(boots, a)),
            "ci_high": float(np.nanquantile(boots, 1 - a)), "n": int(len(v)), "level": level}
