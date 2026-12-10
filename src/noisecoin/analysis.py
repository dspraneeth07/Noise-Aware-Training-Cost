"""The preregistered analysis (PREREGISTRATION.md). Reads results/raw, writes results/processed/analysis.json.

Accuracies are in percentage points: the mean over noise draws of the accuracy on the full validation set (or on
V1 / V2 where a choice is involved). The sampling unit is the seed; every comparison pairs arms on the same seeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import crossover_analysis as xo
from . import statistical_analysis as st
from ._paths import RAW, RESULTS
from .energy_proxy import scenario_grid
from .experiment_runner import load_runs
from .reproducibility import dump_json

FAMILIES = ("gauss_combined", "gauss_weight", "gauss_activation", "uniform_combined", "bitflip", "ptq")


def _acc(run: dict, family: str, split: str = "full") -> np.ndarray:
    """Accuracy in points per level, averaged over draws."""
    return 100.0 * np.nanmean(run["surfaces"][f"{family}_{split}"], axis=1)


def tables(runs: dict, cfg: dict, cell: str, stage: str) -> dict:
    """{arm: {seed: run}} for one cell and stage."""
    out: dict[str, dict[int, dict]] = {}
    for r in runs.values():
        if r["cell"] == cell and r["stage"] == stage:
            out.setdefault(r["arm"], {})[r["seed"]] = r
    return out


def train_arms(cfg: dict) -> list[str]:
    """Arms that make up the sigma_train axis of the combined-noise surface, in grid order."""
    names = []
    for s in cfg["noise"]["sigma_train"]:
        names.append("clean" if s == 0 else next(a for a, v in cfg["arms"].items()
                                                  if v.get("mode") == "combined" and float(v["sigma"]) == s
                                                  and not v.get("dropout")))
    return names


def _stack(tab: dict, arm: str, seeds: list[int], family: str, split: str = "full") -> np.ndarray:
    return np.array([_acc(tab[arm][s], family, split) for s in seeds])


def _ei(cfg: dict, sigma: float) -> int:
    return cfg["noise"]["sigma_eval"].index(sigma)


def cell_hypotheses(tab: dict, cfg: dict, cell: str, seeds: list[int], level: float, boot_seed: int) -> dict:
    ac = cfg["analysis"]
    s7, i7 = ac["h7_sigma"], _ei(cfg, ac["h7_sigma"])
    nb = cfg["bootstrap"]
    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(s7)]
    clean = _stack(tab, "clean", seeds, "gauss_combined")
    noisy = _stack(tab, arm7, seeds, "gauss_combined")
    out = {}
    # H7: noise-trained at sigma, evaluated at sigma, against clean-trained evaluated clean; must not lose > margin
    ci = st.paired_bootstrap(clean[:, 0], noisy[:, i7], st.difference, nb, boot_seed, level)
    out["H7"] = {**ci, "outcome": st.threshold_outcome(ci, -ac["h7_margin_pp"]), "base_mean": float(clean[:, 0].mean()),
                 "treat_mean": float(noisy[:, i7].mean()), "threshold": -ac["h7_margin_pp"]}
    # S1: noise-aware against noise-free, both evaluated at sigma
    ci = st.paired_bootstrap(clean[:, i7], noisy[:, i7], st.difference, nb, boot_seed + 1, level)
    out["S1"] = {**ci, "outcome": st.outcome(ci, ac["equivalence_pp"]), "base_mean": float(clean[:, i7].mean()),
                 "treat_mean": float(noisy[:, i7].mean())}
    # S2: clean accuracy of the noise-trained network
    ci = st.paired_bootstrap(clean[:, 0], noisy[:, 0], st.difference, nb, boot_seed + 2, level)
    out["S2"] = {**ci, "outcome": st.threshold_outcome(ci, -ac["h7_margin_pp"]), "base_mean": float(clean[:, 0].mean()),
                 "treat_mean": float(noisy[:, 0].mean())}
    # S3: noise-aware against each regulariser or post-hoc baseline, all evaluated at sigma
    per = {}
    for k, b in enumerate(ac["s3_baselines"]):
        base = _stack(tab, b, seeds, "gauss_combined")
        ci = st.paired_bootstrap(base[:, i7], noisy[:, i7], st.difference, nb, boot_seed + 10 + k, level)
        per[b] = {**ci, "outcome": st.outcome(ci, ac["equivalence_pp"]), "base_mean": float(base[:, i7].mean())}
    outs = [v["outcome"] for v in per.values()]
    out["S3"] = {"per_baseline": per, "outcome": st.SUPPORTED if all(o == st.SUPPORTED for o in outs)
                 else st.REFUTED if any(o == st.REFUTED for o in outs) else st.INCONCLUSIVE}
    # S4: weight-only against activation-only noise, degradation of the clean-trained network at sigma
    w = _stack(tab, "clean", seeds, "gauss_weight")
    a = _stack(tab, "clean", seeds, "gauss_activation")
    dw, da = w[:, 0] - w[:, i7], a[:, 0] - a[:, i7]
    ci = st.paired_bootstrap(da, dw, st.difference, nb, boot_seed + 3, level)
    out["S4"] = {**ci, "outcome": st.two_sided_outcome(ci, ac["equivalence_pp"]),
                 "weight_degradation": float(dw.mean()), "activation_degradation": float(da.mean())}
    # S7: APTC against the global allocation on the network trained at sigma
    if all("allocation" in tab[arm7][s] for s in seeds):
        g = np.array([tab[arm7][s]["allocation"]["plans"]["global"]["saving"] for s in seeds])
        p = np.array([tab[arm7][s]["allocation"]["plans"]["aptc"]["saving"] for s in seeds])
        ci = st.paired_bootstrap(g, p, st.difference, nb, boot_seed + 4, level)
        out["S7"] = {**ci, "outcome": st.outcome(ci, 0.01), "global_mean": float(g.mean()), "aptc_mean": float(p.mean()),
                     "aptc_within_budget_v2": float(np.mean([tab[arm7][s]["allocation"]["plans"]["aptc"]
                                                             ["within_budget_v2"] for s in seeds])),
                     "global_within_budget_v2": float(np.mean([tab[arm7][s]["allocation"]["plans"]["global"]
                                                               ["within_budget_v2"] for s in seeds]))}
    return out


def crossover(tab: dict, cfg: dict, seeds: list[int], level: float, boot_seed: int) -> dict:
    ac, pc = cfg["analysis"], cfg["proxy"]
    grid = cfg["noise"]["sigma_eval"]
    arms = train_arms(cfg)
    v1 = np.stack([_stack(tab, a, seeds, "gauss_combined", "v1") for a in arms], 1)
    v2 = np.stack([_stack(tab, a, seeds, "gauss_combined", "v2") for a in arms], 1)
    k, s0 = pc["default"]["kappa"], pc["default"]["sigma0"]
    b = xo.bootstrap(v1, v2, grid, ac["crossover_delta_pp"], k, s0, cfg["bootstrap"], boot_seed, level)
    stars = b.pop("_stars")
    rows = scenario_grid(pc, pc["sigma_top"])
    b["outcome"] = st.threshold_outcome(b["saving"], ac["crossover_saving_threshold"])
    b["sensitivity"] = xo.sensitivity(stars, b["point"]["sigma_star"], rows, level)
    adm = [r for r in b["sensitivity"] if r["name"] == "grid" and r["saving"] is not None]
    b["fraction_admissible_grid_reaching_threshold"] = float(np.mean(
        [r["saving"]["ci_low"] >= ac["crossover_saving_threshold"] for r in adm])) if adm else None
    b["thermal"] = xo.thermal_savings(stars, b["point"]["sigma_star"], pc["thermal_sigma_ref"], level)
    b["utility"] = [xo.utility(v1, v2, grid, lam, k, s0) for lam in pc["utility_lambda_pp"]]
    b["train_arms"] = arms
    return b


def surface_summary(tab: dict, cfg: dict, seeds: list[int]) -> dict:
    """Mean and 95% interval (over seeds) of every family for every arm, plus training records."""
    out = {}
    for arm, by_seed in tab.items():
        ss = [s for s in seeds if s in by_seed]
        if not ss:
            continue
        d = {}
        for fam in FAMILIES:
            m = np.array([_acc(by_seed[s], fam) for s in ss])
            ivs = [st.interval(m[:, j], cfg["bootstrap"], 17 + j) for j in range(m.shape[1])]
            d[fam] = {"mean": m.mean(0).tolist(), "ci_low": [iv["ci_low"] for iv in ivs],
                      "ci_high": [iv["ci_high"] for iv in ivs], "per_seed": m.tolist()}
        tr = [by_seed[s]["training"] for s in ss]
        d["train_cpu_per_step"] = float(np.mean([t["cpu_train_s"] / t["steps"] for t in tr]))
        d["train_cpu_s"] = float(np.mean([t["cpu_train_s"] for t in tr]))
        d["eval_cpu_per_pass"] = np.mean([by_seed[s]["surfaces"]["gauss_combined_cpu_per_pass"] for s in ss], 0).tolist()
        d["eval_wall_per_pass"] = np.mean([by_seed[s]["surfaces"]["gauss_combined_wall_per_pass"] for s in ss], 0).tolist()
        d["grad_var_sampling"] = float(np.mean([t.get("grad_var_sampling", np.nan) for t in tr]))
        d["grad_var_noise"] = float(np.mean([t.get("grad_var_noise", np.nan) for t in tr]))
        d["final_train_loss"] = float(np.mean([np.mean(t["diagnostics"]["loss"][-5:]) for t in tr]))
        d["mean_update_ratio"] = float(np.mean([np.mean(t["diagnostics"]["update_ratio"]) for t in tr]))
        d["diverged"] = int(sum(t["diverged"] for t in tr))
        d["random_numbers_per_step"] = by_seed[ss[0]]["random_numbers_per_step"]
        d["peak_memory_bytes"] = float(np.mean([by_seed[s]["peak_memory_bytes"] for s in ss]))
        d["wall_s"] = float(np.mean([by_seed[s]["wall_s"] for s in ss]))
        if all("allocation" in by_seed[s] for s in ss):
            d["allocation"] = {name: {"saving": float(np.mean([by_seed[s]["allocation"]["plans"][name]["saving"]
                                                               for s in ss])),
                                      "loss_v2_pp": float(np.mean([by_seed[s]["allocation"]["plans"][name]["loss_v2_pp"]
                                                                   for s in ss])),
                                      "within_budget_v2": float(np.mean([by_seed[s]["allocation"]["plans"][name]
                                                                         ["within_budget_v2"] for s in ss])),
                                      "sigmas": np.mean([by_seed[s]["allocation"]["plans"][name]["sigmas"]
                                                         for s in ss], 0).tolist()}
                               for name in ("fixed", "global", "sensitivity", "aptc")}
        out[arm] = d
    return out


def overhead_cpu(tab: dict, seeds: list[int], cfg: dict, level: float, boot_seed: int) -> dict:
    """CPU time per training step and wall time per validation pass, noisy (combined at the H7 level) against clean,
    from the parallel confirmatory runs (they include contention; the energy session gives the quiet figures)."""
    arm = train_arms(cfg)[cfg["noise"]["sigma_train"].index(cfg["analysis"]["h7_sigma"])]
    c = np.array([tab["clean"][s]["training"]["cpu_train_s"] / tab["clean"][s]["training"]["steps"] for s in seeds])
    n = np.array([tab[arm][s]["training"]["cpu_train_s"] / tab[arm][s]["training"]["steps"] for s in seeds])
    i7 = _ei(cfg, cfg["analysis"]["h7_sigma"])
    # per-pass evaluation cost in wall seconds within one worker (CPU time is quantised at 15.6 ms on Windows, which
    # is longer than a Level A pass)
    ec = np.array([tab["clean"][s]["surfaces"]["gauss_combined_wall_per_pass"][0] for s in seeds])
    en = np.array([tab["clean"][s]["surfaces"]["gauss_combined_wall_per_pass"][i7] for s in seeds])
    pct = lambda b, t: float(100.0 * (np.mean(t) - np.mean(b)) / np.mean(b))
    return {"train_increase_pct": st.paired_bootstrap(c, n, pct, cfg["bootstrap"], boot_seed, level),
            "train_cpu_per_step_clean": float(c.mean()), "train_cpu_per_step_noisy": float(n.mean()),
            "eval_increase_pct": st.paired_bootstrap(ec, en, pct, cfg["bootstrap"], boot_seed + 1, level),
            "eval_wall_per_pass_clean": float(ec.mean()), "eval_wall_per_pass_noisy": float(en.mean())}


def energy_results(cfg: dict, raw: Path, level: float) -> dict:
    """Measured overhead from the energy session: per-unit net energy and CPU time, noisy against clean."""
    out_dir = raw / "energy"
    sess = out_dir / "session.json"
    if not sess.exists():
        return {"valid": False, "label": "ENERGY_NOT_AVAILABLE", "reasons": ["no energy session"]}
    s = json.loads(sess.read_text(encoding="utf-8"))
    res = {k: s.get(k) for k in ("valid", "label", "source_tag", "boundary", "valid_block_fraction", "reasons")}
    res["blocks"] = s.get("blocks", [])
    if not s.get("valid"):
        return res
    rows = []
    for p in sorted(out_dir.glob("block*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        if b["block"]["valid"]:
            rows += [{**r, "block": b["block"]["block"]} for r in b["rows"] if r["item"] == "workload"]
    per = {}
    for cell in cfg["energy"]["cells"]:
        def unit(name, key):
            v = {r["block"]: r[key] / r["calls"] for r in rows if r["cell"] == cell and r["workload"] == name}
            return np.array([v[k] for k in sorted(v)])
        d = {}
        for kind in ("train", "infer"):
            for key, lab in (("net_j", "j"), ("cpu_s", "cpu")):
                c, n = unit(f"{kind}_clean", key), unit(f"{kind}_noisy", key)
                pct = lambda b, t: float(100.0 * (np.mean(t) - np.mean(b)) / np.mean(b))
                d[f"{kind}_{lab}_clean"] = float(c.mean())
                d[f"{kind}_{lab}_noisy"] = float(n.mean())
                d[f"{kind}_{lab}_increase_pct"] = st.paired_bootstrap(c, n, pct, cfg["bootstrap"], 99, level)
        d["noise_only_j"] = float(unit("noise_only", "net_j").mean())
        d["noise_only_cpu"] = float(unit("noise_only", "cpu_s").mean())
        d["n_blocks"] = int(len(unit("train_clean", "net_j")))
        per[cell] = d
    res["cells"] = per
    return res


def replication(runs: dict, cfg: dict, level: float) -> dict:
    out = {}
    seeds = cfg["seeds"]["replication"]
    for cell in cfg["stages"]["replication"]["cells"]:
        tab = tables(runs, cfg, cell, "replication")
        if not tab or any(len(tab.get(a, {})) < len(seeds) for a in cfg["stages"]["replication"]["arms"]):
            continue
        ac, nb = cfg["analysis"], cfg["bootstrap"]
        i7 = _ei(cfg, ac["h7_sigma"])
        arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(ac["h7_sigma"])]
        clean = _stack(tab, "clean", seeds, "gauss_combined")
        noisy = _stack(tab, arm7, seeds, "gauss_combined")
        h7 = st.paired_bootstrap(clean[:, 0], noisy[:, i7], st.difference, nb, 501, level)
        s1 = st.paired_bootstrap(clean[:, i7], noisy[:, i7], st.difference, nb, 502, level)
        s2 = st.paired_bootstrap(clean[:, 0], noisy[:, 0], st.difference, nb, 503, level)
        out[cell] = {"H7": {**h7, "outcome": st.threshold_outcome(h7, -ac["h7_margin_pp"])},
                     "S1": {**s1, "outcome": st.outcome(s1, ac["equivalence_pp"])},
                     "S2": {**s2, "outcome": st.threshold_outcome(s2, -ac["h7_margin_pp"])}}
    return out


def separation(runs: dict, cfg: dict) -> dict:
    out = {}
    st_ = cfg["stages"]["separation"]
    seeds = cfg["seeds"][st_["seeds"]]
    i7 = _ei(cfg, cfg["analysis"]["h7_sigma"])
    for cell in st_["cells"] + ["A_mixture"]:
        stage = "confirmatory" if cell == "A_mixture" else "separation"
        tab = tables(runs, cfg, cell, stage)
        if not tab or any(len(tab.get(a, {})) < len(seeds) for a in st_["arms"]):
            continue
        d = {"radius": cfg["cells"][cell]["data"]["radius"],
             "bayes": tab["clean"][seeds[0]]["data"]["bayes_test_accuracy"]}
        for arm in st_["arms"]:
            m = _stack(tab, arm, seeds, "gauss_combined")
            d[arm] = {"clean": float(m[:, 0].mean()), "at_h7": float(m[:, i7].mean()), "curve": m.mean(0).tolist()}
        out[cell] = d
    return out


def run_analysis(cfg: dict, raw: Path = RAW, results: Path = RESULTS) -> dict:
    runs = load_runs(raw / "confirmatory")
    runs.update(load_runs(raw / "replication"))
    runs.update(load_runs(raw / "separation"))
    ac = cfg["analysis"]
    seeds = cfg["seeds"]["confirmatory"]
    res = {"cells": {}, "failed_runs": sorted(p.stem for d in ("confirmatory", "replication", "separation")
                                              for p in (raw / d / "failed").glob("*.txt"))}
    for k, cell in enumerate(cfg["stages"]["confirmatory"]["cells"]):
        tab = tables(runs, cfg, cell, "confirmatory")
        if not tab or any(len(tab.get(a, {})) < len(seeds) for a in cfg["stages"]["confirmatory"]["arms"]):
            continue
        level = ac["primary_level"] if cell == ac["primary_cell"] else ac["level"]
        c = {"title": cfg["cells"][cell]["title"], "level": level,
             "hypotheses": cell_hypotheses(tab, cfg, cell, seeds, level, 1000 * (k + 1)),
             "crossover": crossover(tab, cfg, seeds, level, 1000 * (k + 1) + 500),
             "summary": surface_summary(tab, cfg, seeds),
             "overhead_cpu": overhead_cpu(tab, seeds, cfg, level, 1000 * (k + 1) + 700),
             "data": tab["clean"][seeds[0]]["data"], "n_parameters": tab["clean"][seeds[0]]["n_parameters"],
             "macs": tab["clean"][seeds[0]]["macs"]}
        c["hypotheses"]["S6"] = {**c["crossover"]["saving"], "outcome": c["crossover"]["outcome"]}
        res["cells"][cell] = c
    res["energy"] = energy_results(cfg, raw, ac["level"])
    for cell, c in res["cells"].items():
        e = (res["energy"].get("cells") or {}).get(cell)
        if e is None:
            c["hypotheses"]["S5"] = {"outcome": st.LIMITED, "reason": "no valid measured energy for this cell"}
        else:
            ci = e["train_j_increase_pct"]
            c["hypotheses"]["S5"] = {**ci, "outcome": st.outcome(ci, 0.0)}
    res["replication"] = replication(runs, cfg, ac["level"])
    res["separation"] = separation(runs, cfg)
    p = res["cells"].get(ac["primary_cell"])
    res["verdict"] = p["hypotheses"]["H7"]["outcome"] if p else None
    dump_json(results / "processed" / "analysis.json", res)
    return res


def unseal(cfg: dict, raw: Path = RAW, results: Path = RESULTS) -> dict:
    """Test-set accuracy, read only after analysis.json exists."""
    if not (results / "processed" / "analysis.json").exists():
        raise SystemExit("run the analysis before unsealing the test set")
    out = {}
    for stage in ("confirmatory", "replication"):
        for p in sorted((raw / stage / "sealed").glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            cell, _, rest = r["run_id"].partition(f"-{stage}-")
            arm, _, seed = rest.rpartition("-s")
            for k, v in r["test_accuracy"].items():
                out.setdefault(stage, {}).setdefault(cell, {}).setdefault(arm, {}).setdefault(k, []).append(100 * v)
    summary = {st_: {c: {a: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                 "n": len(v)} for k, v in d.items()} for a, d in arms.items()} for c, arms in cells.items()}
               for st_, cells in out.items()}
    dump_json(results / "processed" / "sealed_test.json", summary)
    return summary
