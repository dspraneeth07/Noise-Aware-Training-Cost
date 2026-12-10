"""Seeds and paired design, the datasets' Bayes classifiers, and full runs at toy size."""
import numpy as np
import torch

from noisecoin.datasets import load_data, mixture_bayes_predict, mixture_means, mixture_sample, moons_bayes_predict, \
    moons_sample
from noisecoin.experiment_runner import run_one
from noisecoin.reproducibility import preregistration_hash, seed_for


def test_seeds_are_stable_and_separate_purposes():
    a = seed_for(1, "A", 0, "init")
    assert a == seed_for(1, "A", 0, "init") and a != seed_for(1, "A", 0, "batches") != seed_for(1, "A", 1, "init")


def test_bayes_classifiers_beat_any_simple_rule():
    g = np.random.default_rng(0)
    x, y = moons_sample(g, 4000, 0.3)
    bayes = (moons_bayes_predict(x, 0.3) == y).mean()
    linear = max(((x[:, 1] < c) == y).mean() for c in np.linspace(-1, 1, 41))
    assert bayes > linear and 0.85 < bayes < 0.97
    m = mixture_means(g, 10, 20, 3.0)
    x, y = mixture_sample(g, 4000, m, 1.0)
    assert 0.8 < (mixture_bayes_predict(x, m) == y).mean() < 0.95


def test_arms_share_initial_weights_and_a_run_repeats_exactly(cfg, tmp_path):
    r1 = run_one({"stage": "smoke", "cell": "A_moons", "arm": "clean", "seed": 0}, cfg, tmp_path / "a", sealed=False)
    r2 = run_one({"stage": "smoke", "cell": "A_moons", "arm": "comb_0.1", "seed": 0}, cfg, tmp_path / "a", sealed=False)
    r3 = run_one({"stage": "smoke", "cell": "A_moons", "arm": "clean", "seed": 0}, cfg, tmp_path / "b", sealed=False)
    assert r1["init_checksum"] == r2["init_checksum"]
    assert r1["final_checksum"] == r3["final_checksum"] and r1["final_checksum"] != r2["final_checksum"]
    s1 = np.load(tmp_path / "a" / "smoke" / f"{r1['run_id']}.npz")
    s3 = np.load(tmp_path / "b" / "smoke" / f"{r3['run_id']}.npz")
    assert np.array_equal(s1["gauss_combined_full"], s3["gauss_combined_full"], equal_nan=True)


def test_a_run_records_the_surfaces_allocation_and_sealed_test(cfg, tmp_path):
    r = run_one({"stage": "smoke", "cell": "A_mixture", "arm": "comb_0.1", "seed": 1}, cfg, tmp_path)
    s = np.load(tmp_path / "smoke" / f"{r['run_id']}.npz")
    n_eval = len(cfg["noise"]["sigma_eval"])
    assert s["gauss_combined_full"].shape == (n_eval, cfg["cells"]["A_mixture"]["eval"]["draws"])
    assert s["ptq_full"].shape[0] == len(cfg["noise"]["ptq_bits"])
    plans = r["allocation"]["plans"]
    assert plans["fixed"]["saving"] == 0.0 and all(set(p["sigmas"]) <= set(cfg["aptc"]["grid"]) for p in plans.values())
    assert (tmp_path / "smoke" / "sealed" / f"{r['run_id']}.json").exists()


def test_swa_and_quantization_aware_arms_train(cfg, tmp_path):
    r = run_one({"stage": "smoke", "cell": "A_moons", "arm": "swa", "seed": 0}, cfg, tmp_path, sealed=False)
    assert r["training"]["swa_snapshots"] >= 1
    r = run_one({"stage": "smoke", "cell": "A_moons", "arm": "qat_4bit", "seed": 0}, cfg, tmp_path, sealed=False)
    assert not r["training"]["diverged"]


def test_cpu_only_and_the_hash_is_computable():
    assert not torch.cuda.is_available()
    assert len(preregistration_hash()) == 64


def test_data_splits_are_fixed(cfg):
    d = load_data("A_moons", cfg)
    assert d.half * 2 == len(d.y_val) and 0.85 < d.info["bayes_test_accuracy"] < 0.97
