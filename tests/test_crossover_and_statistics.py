"""The constrained crossover on constructed curves, its independence from the proxy, and the decision rules."""
import numpy as np

from noisecoin import crossover_analysis as xo
from noisecoin import statistical_analysis as st

GRID = [0.0, 0.05, 0.1, 0.2, 0.3]


def _curves(drop):
    # 5 seeds, 2 training arms (clean, noisy), 5 eval levels; the noisy arm is flatter
    clean = np.array([90.0, 89.5, 88.0, 84.0, 75.0])
    noisy = np.array([89.8, 89.6, 89.3, 88.5 - drop, 86.0])
    v = np.stack([np.tile(clean, (5, 1)), np.tile(noisy, (5, 1))], 1)
    return v, v.copy()


def test_constrained_crossover_picks_the_largest_feasible_level_with_the_best_arm():
    v1, v2 = _curves(0.0)
    r = xo.constrained(v1, v2, GRID, 1.0)
    assert r["sigma_star"] == 0.1 and r["chosen_arm"][3] == 1 and r["feasible_is_interval"]
    v1, v2 = _curves(-0.6)
    assert xo.constrained(v1, v2, GRID, 1.0)["sigma_star"] == 0.2


def test_crossover_location_does_not_depend_on_the_proxy():
    v1, v2 = _curves(0.0)
    a = xo.bootstrap(v1, v2, GRID, 1.0, 0.15, 0.1, 50, 0, 0.95)
    b = xo.bootstrap(v1, v2, GRID, 1.0, 0.02, 1.0, 50, 0, 0.95)
    assert a["sigma_star"] == b["sigma_star"] and a["saving"]["estimate"] > b["saving"]["estimate"]


def test_decision_rules():
    ci = lambda lo, hi: {"ci_low": lo, "ci_high": hi}
    assert st.threshold_outcome(ci(-0.5, 0.3), -1.0) == st.SUPPORTED
    assert st.threshold_outcome(ci(-2.0, -1.2), -1.0) == st.REFUTED
    assert st.threshold_outcome(ci(-1.5, 0.2), -1.0) == st.INCONCLUSIVE
    assert st.two_sided_outcome(ci(-2.0, -0.1), 0.5) == st.SUPPORTED
    assert st.two_sided_outcome(ci(-0.2, 0.3), 0.5) == st.REFUTED
    assert st.outcome(ci(0.1, 2.0), 0.5) == st.SUPPORTED


def test_paired_bootstrap_contains_the_estimate():
    g = np.random.default_rng(0)
    a, b = g.normal(size=10), g.normal(size=10) + 1
    ci = st.paired_bootstrap(a, b, st.difference, 2000, 1)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
