"""Holm adjustment, bootstrap p-values, the t interval and the bootstrap re-draws against reference values."""
import numpy as np
import pytest

import replication_report as rr


def test_holm_hand_example():
    adj = rr.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


def test_holm_caps_and_is_monotone():
    p = {f"h{i}": v for i, v in enumerate([0.2, 0.5, 0.01, 0.9, 0.04])}
    adj = rr.holm(p)
    order = sorted(p, key=p.get)
    assert all(adj[a] <= adj[b] for a, b in zip(order, order[1:]))
    assert max(adj.values()) <= 1.0
    assert all(adj[k] >= p[k] for k in p)


def test_holm_against_bonferroni_bound():
    p = {"x": 0.001, "y": 0.002}
    assert rr.holm(p) == pytest.approx({"x": 0.002, "y": 0.002})


def test_bootstrap_p():
    b = np.linspace(-1, 1, 2001)
    assert rr.bootstrap_p(b, 0.0) == pytest.approx(1.0, abs=1e-3)
    assert rr.bootstrap_p(b, 2.0) == 0.0
    assert rr.bootstrap_p(b, -0.5) == pytest.approx(2 * 501 / 2001)


def test_t_interval_closed_form():
    from scipy import stats

    d = np.array([-1.2, -2.0, -1.7, -2.4, -1.1, -2.9, -1.8, -2.2, -1.5, -2.6])
    r = rr.t_interval(d)
    h = stats.t.ppf(0.975, 9) * d.std(ddof=1) / np.sqrt(10)
    assert r["ci_low"] == pytest.approx(d.mean() - h) and r["ci_high"] == pytest.approx(d.mean() + h)
    assert stats.t.ppf(0.975, 9) == pytest.approx(2.262, abs=1e-3)


def test_paired_distribution_matches_package_bootstrap():
    from noisecoin import statistical_analysis as st

    g = np.random.default_rng(3)
    base, treat = g.normal(70, 1, 10), g.normal(69, 1, 10)
    ci = st.paired_bootstrap(base, treat, st.difference, 2000, 4000, 0.95)
    boots = rr.paired_distribution(base, treat, st.difference, 2000, 4000)
    assert np.nanquantile(boots, 0.025) == ci["ci_low"] and np.nanquantile(boots, 0.975) == ci["ci_high"]


def test_independent_difference_deterministic_and_centred():
    rep = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.1, 0.0, 0.2, -0.1])
    orig = rep - 1.0
    a = rr.independent_difference(rep, orig, 5000, 7)
    assert a == rr.independent_difference(rep, orig, 5000, 7)
    assert a["estimate"] == pytest.approx(1.0) and a["ci_low"] < 1.0 < a["ci_high"]
