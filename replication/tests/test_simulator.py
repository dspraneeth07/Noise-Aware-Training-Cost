"""The simulator writes records in exactly the original format, with the planted effects."""
import json

import numpy as np
import pytest

import simulate_records as sr
import repl_common as rc


def _keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + ".")
    return out


def test_standard_vector_exact():
    z = sr.standard(10, "x")
    assert z.mean() == pytest.approx(0, abs=1e-12) and z.std(ddof=1) == pytest.approx(1)
    assert np.array_equal(z, sr.standard(10, "x"))
    p = sr.planted((-1.95, 0.66), 10, "y")
    assert p.mean() == pytest.approx(-1.95) and p.std(ddof=1) == pytest.approx(0.66)


def test_records_match_original_format_and_plant(tmp_path, repl_cfg):
    from noisecoin.analysis import _acc
    from noisecoin.experiment_runner import load_runs

    plan = sr.CellPlan(h7=(-1.95, 0.66), s1=(1.1, 0.5), s2=(-0.5, 0.94), s3={}, s4=(0.5, 0.2), s7=(0.05, 0.01),
                       sigma_star=0.075)
    tpl = sr.Templates()
    seeds = [200, 201, 202]
    sr.write_stage(tmp_path, repl_cfg, "confirmatory", ["C_cifar10"], ["clean", "comb_0.1"], seeds,
                   {"C_cifar10": plan}, tpl, "t")
    orig = json.loads((rc.ORIGINAL_RAW / "confirmatory" / "C_cifar10-confirmatory-comb_0.1-s0.json").read_text())
    sim = json.loads((tmp_path / "confirmatory" / "C_cifar10-confirmatory-comb_0.1-s201.json").read_text())
    assert _keys(sim) == _keys(orig)
    with np.load(rc.ORIGINAL_RAW / "confirmatory" / "C_cifar10-confirmatory-comb_0.1-s0.npz") as a, \
            np.load(tmp_path / "confirmatory" / "C_cifar10-confirmatory-comb_0.1-s201.npz") as b:
        assert a.files == b.files and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a.files)
    assert (tmp_path / "confirmatory" / "sealed" / "C_cifar10-confirmatory-comb_0.1-s201.json").exists()
    runs = load_runs(tmp_path / "confirmatory")
    d7 = [(_acc(runs[f"C_cifar10-confirmatory-comb_0.1-s{s}"], "gauss_combined")[5]
           - _acc(runs[f"C_cifar10-confirmatory-clean-s{s}"], "gauss_combined")[0]) for s in seeds]
    assert np.mean(d7) == pytest.approx(-1.95, abs=1e-4)
    init = {runs[f"C_cifar10-confirmatory-{a}-s200"]["init_checksum"] for a in ("clean", "comb_0.1")}
    assert len(init) == 1


def test_energy_files_match_original_format(tmp_path, repl_cfg):
    tpl = sr.Templates()
    s = sr.write_energy(tmp_path, repl_cfg, sr.EnergyPlan(increase_pct={"C_cifar10": (25.0, 5.7)}), tpl, "t")
    orig = json.loads((rc.ORIGINAL_RAW / "energy" / "session.json").read_text())
    assert set(s) == set(orig) and s["valid"] and len(s["blocks"]) == 5
    b = json.loads((tmp_path / "energy" / "block0.json").read_text())
    ob = json.loads((rc.ORIGINAL_RAW / "energy" / "block0.json").read_text())
    assert set(b) == set(ob) and [set(r) for r in b["rows"]] == [set(r) for r in ob["rows"]]
    assert b["block"]["seed"] == 200
