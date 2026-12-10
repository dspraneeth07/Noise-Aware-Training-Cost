"""The declared proxy: value at zero, monotonicity, domain, admissibility, the digital-bits equivalence."""
import math

import numpy as np
import pytest

from noisecoin.energy_proxy import (admissible, digital_bits_equivalent, mac_weighted_cost, proxy, saving,
                                    scenario_grid, sigma_max, thermal)


def test_value_at_zero_and_strict_decrease():
    assert proxy(0.0, 0.15, 0.1, e0=3.0) == 3.0
    s = np.linspace(0, 0.5, 51)
    assert np.all(np.diff(proxy(s, 0.15, 0.1)) < 0)
    assert saving(0.1, 0.15, 0.1) == pytest.approx(0.15 * math.log(2))


def test_domain_is_enforced():
    k, s0 = 0.3, 0.01
    assert sigma_max(k, s0) == pytest.approx(0.01 * (math.exp(1 / 0.3) - 1))
    with pytest.raises(ValueError):
        proxy(sigma_max(k, s0) * 1.01, k, s0)
    with pytest.raises(ValueError):
        proxy(-0.1, k, s0)
    assert not admissible(k, s0, 0.5) and admissible(0.15, 0.1, 0.5)


def test_digital_bits_scenario_matches_linear_in_bits_cost_far_from_sigma0():
    p = digital_bits_equivalent(8)
    bits = lambda s: math.log2(1 / (math.sqrt(3) * s))
    for s in (0.05, 0.1, 0.3):  # sigma >> sigma0 (= 0.0023); at 0.01 the +1 in the logarithm still matters
        linear = bits(s) / 8
        assert proxy(s, p["kappa"], p["sigma0"]) == pytest.approx(linear, abs=0.01)


def test_mac_weighted_cost_and_thermal_form():
    assert mac_weighted_cost([0, 0], [1, 3], 0.15, 0.1) == pytest.approx(1.0)
    assert mac_weighted_cost([0.1, 0], [1, 3], 0.15, 0.1) == pytest.approx((proxy(0.1, 0.15, 0.1) + 3) / 4)
    assert thermal(0.0, 0.01) == 1.0 and thermal(0.1, 0.01) == pytest.approx(0.01)


def test_scenario_grid_flags_inadmissible_pairs(cfg):
    rows = scenario_grid(cfg["proxy"], cfg["proxy"]["sigma_top"])
    bad = [r for r in rows if not r["admissible"]]
    assert any(r["name"] == "adversarial_inadmissible" for r in bad)
    assert all(r["sigma_max"] <= cfg["proxy"]["sigma_top"] for r in bad)
