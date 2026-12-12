"""Truth tables of the six-label rules (preregistration Sections 8.2 to 8.4) and their ordering."""
import itertools
import math

import numpy as np
import pytest

import map_verdicts as mv
from map_verdicts import EQV, INC, INV, NID, REF, SUP

GRID = np.round(np.arange(-3.0, 3.01, 0.25), 2)
PAIRS = [(lo, hi) for lo, hi in itertools.product(GRID, GRID) if lo <= hi]


@pytest.mark.parametrize("lo,hi,label", [
    (-0.5, 1.5, SUP), (-1.0, 1.01, SUP), (-0.5, 0.5, EQV), (-1.0, 1.0, EQV), (-2.0, -1.01, REF),
    (-1.5, -1.0, INC), (-1.5, -0.5, INC), (-1.01, 2.0, INC)])
def test_noninferiority_table(lo, hi, label):
    assert mv.rule_noninferiority(lo, hi) == label


def test_noninferiority_conditions_exclusive_and_exhaustive():
    for lo, hi in PAIRS:
        conds = {SUP: lo >= -1 and hi > 1, EQV: lo >= -1 and hi <= 1, REF: hi < -1, INC: lo < -1 <= hi}
        assert sum(conds.values()) == 1, (lo, hi)
        assert conds[mv.rule_noninferiority(lo, hi)]


@pytest.mark.parametrize("lo,hi,label", [
    (0.1, 0.3, SUP), (0.0, 0.3, EQV), (-0.4, -0.1, REF), (-0.4, 0.4, EQV), (-0.6, 0.4, INC), (-0.4, 0.6, INC),
    (-0.5, 0.2, INC), (1.0, 2.0, SUP), (-2.0, -1.0, REF)])
def test_superiority_table_and_order(lo, hi, label):
    assert mv.rule_superiority(lo, hi, 0.5) == label


@pytest.mark.parametrize("labels,out", [
    ([SUP] * 6, SUP), ([SUP] * 5 + [REF], REF), ([SUP] * 5 + [EQV], EQV), ([EQV, REF, SUP, SUP, SUP, SUP], REF),
    ([SUP] * 5 + [INC], INC), ([INC] * 6, INC), ([EQV] * 6, EQV)])
def test_s3_aggregation(labels, out):
    assert mv.rule_s3(labels) == out


@pytest.mark.parametrize("lo,hi,label", [
    (0.1, 0.4, SUP), (-0.4, -0.1, SUP), (-0.4, 0.4, REF), (-0.5, 0.4, INC), (-0.2, 0.7, INC)])
def test_two_sided_table(lo, hi, label):
    assert mv.rule_two_sided(lo, hi, 0.5) == label


@pytest.mark.parametrize("lo,hi,label", [(1.0, 5.0, SUP), (-5.0, -1.0, REF), (-1.0, 1.0, INC), (0.0, 1.0, INC)])
def test_sign_table(lo, hi, label):
    assert mv.rule_sign(lo, hi) == label


@pytest.mark.parametrize("lo,hi,label", [(0.10, 0.2, SUP), (0.05, 0.0999, REF), (0.05, 0.10, INC)])
def test_threshold_table(lo, hi, label):
    assert mv.rule_threshold(lo, hi, 0.10) == label


def test_decide_order():
    rule = mv.rule_sign
    ci = {"ci_low": 1.0, "ci_high": 2.0}
    assert mv.decide(["gate"], ["missing"], ci, rule)["label"] == INV
    assert mv.decide([], ["missing"], ci, rule)["label"] == NID
    assert mv.decide([], [], {"ci_low": math.nan, "ci_high": 1.0}, rule)["label"] == NID
    assert mv.decide([], [], None, rule)["label"] == NID
    assert mv.decide([], [], ci, rule)["label"] == SUP


def test_six_labels_collapse_to_the_package_rules():
    """The mapping only splits labels: which intervals support or refute is the package's (Section 8.5)."""
    from noisecoin import statistical_analysis as st

    collapse_threshold = {SUP: st.SUPPORTED, EQV: st.SUPPORTED, REF: st.REFUTED, INC: st.INCONCLUSIVE}
    collapse_sup = {SUP: st.SUPPORTED, EQV: st.REFUTED, REF: st.REFUTED, INC: st.INCONCLUSIVE}
    for lo, hi in PAIRS:
        ci = {"ci_low": lo, "ci_high": hi}
        assert collapse_threshold[mv.rule_noninferiority(lo, hi)] == st.threshold_outcome(ci, -1.0)
        assert collapse_sup[mv.rule_superiority(lo, hi, 0.5)] == st.outcome(ci, 0.5)
        assert collapse_sup[mv.rule_superiority(lo / 100, hi / 100, 0.01)] == st.outcome(
            {"ci_low": lo / 100, "ci_high": hi / 100}, 0.01)
        assert mv.rule_two_sided(lo, hi, 0.5) == st.two_sided_outcome(ci, 0.5)
        assert mv.rule_sign(lo, hi) == st.outcome(ci, 0.0)
        assert mv.rule_threshold(lo / 10, hi / 10, 0.10) == st.threshold_outcome(
            {"ci_low": lo / 10, "ci_high": hi / 10}, 0.10)


def test_levels():
    cfg = {"analysis": {"primary_cell": "C_cifar10"}}
    assert mv.registered_level(cfg, "C_cifar10", "H7") == 0.95
    for h in ("S1", "S2", "S3", "S4", "S6", "S7"):
        assert mv.registered_level(cfg, "C_cifar10", h) == 0.9875
    assert mv.registered_level(cfg, "B_mnist", "H7") == 0.9875
