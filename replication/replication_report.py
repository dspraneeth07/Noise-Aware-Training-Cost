"""Pre-specified sensitivity checks (preregistration Section 6.6) and the Holm report (Section 6.3). Decides nothing.

    (i)   D7 on cell C with a 95% t interval:  mean(d) +- t_{0.975, n-1} sd(d) / sqrt(n),  d = per-seed difference
    (ii)  H7 on validation halves V1 and V2 separately, with the H7 bootstrap (seed 4000, 10,000 resamples, 95%)
    (iii) H7 with the uniform-noise family of matched variance (same bootstrap)
    (iv)  CPU-time increase per training step from the energy session, beside S5 (from analysis.json)
    (v)   replication minus original D7: the two seed sets are resampled independently, 10,000 times, generator
          seed 7, 95% percentile interval; the original per-seed differences are read from ../results/raw
    Holm  cell-C secondary family, 12 tests: S1, S2, S3 (six baselines), S4, S5, S6, S7. Each bootstrap distribution
          is redrawn with the generator seed the analysis uses; the bootstrap p-value is twice the smaller tail
          fraction of the distribution beyond the decision threshold (0 for S1, S3, S4, S5, S7; -1 pp for S2; 0.10
          for S6), capped at 1; Holm's step-down adjustment is applied across the 12.

    python replication/replication_report.py   writes results/processed/replication_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np

import repl_common as rc


# ------------------------------------------------------------------ statistics (pure) ----------------------------
def t_interval(d: np.ndarray, level: float = 0.95) -> dict:
    from scipy import stats

    d = np.asarray(d, float)
    n = len(d)
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return {"estimate": float(d.mean()), "ci_low": float(d.mean() - h), "ci_high": float(d.mean() + h), "n": n,
            "level": level}


def paired_distribution(base, treat, stat: Callable, n_boot: int, seed: int) -> np.ndarray:
    """The bootstrap sample noisecoin.statistical_analysis.paired_bootstrap draws (same generator and order)."""
    base, treat = np.asarray(base, float), np.asarray(treat, float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(base), size=(n_boot, len(base)))
    return np.array([stat(base[i], treat[i]) for i in idx])


def bootstrap_p(boots: np.ndarray, threshold: float) -> float:
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    return float(min(1.0, 2.0 * min(np.mean(b <= threshold), np.mean(b >= threshold))))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values: p_(i) * (m - i + 1), made monotone, capped at 1."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m, run, out = len(items), 0.0, {}
    for i, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[name] = run
    return out


def independent_difference(rep: np.ndarray, orig: np.ndarray, n_boot: int = 10_000, seed: int = 7,
                           level: float = 0.95) -> dict:
    g = np.random.default_rng(seed)
    rep, orig = np.asarray(rep, float), np.asarray(orig, float)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = rep[g.integers(0, len(rep), len(rep))].mean() - orig[g.integers(0, len(orig), len(orig))].mean()
    a = (1 - level) / 2
    return {"estimate": float(rep.mean() - orig.mean()), "ci_low": float(np.quantile(boots, a)),
            "ci_high": float(np.quantile(boots, 1 - a)), "n_replication": len(rep), "n_original": len(orig),
            "level": level}


# ------------------------------------------------------------------ data -----------------------------------------
def _d7_parts(tab: dict, cfg: dict, seeds: list[int], family: str = "gauss_combined", split: str = "full"):
    from noisecoin.analysis import _ei, _stack, train_arms

    i7 = _ei(cfg, cfg["analysis"]["h7_sigma"])
    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(cfg["analysis"]["h7_sigma"])]
    return _stack(tab, "clean", seeds, family, split)[:, 0], _stack(tab, arm7, seeds, family, split)[:, i7]


def energy_units(raw: Path, cell: str, workload: str, key: str = "net_j") -> np.ndarray:
    """Per-block per-unit values of one workload from the valid blocks, as noisecoin.analysis.energy_results."""
    v = {}
    for p in sorted((raw / "energy").glob("block*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        if b["block"]["valid"]:
            for r in b["rows"]:
                if r["item"] == "workload" and r["cell"] == cell and r["workload"] == workload:
                    v[b["block"]["block"]] = r[key] / r["calls"]
    return np.array([v[k] for k in sorted(v)])


def holm_family(tab: dict, cfg: dict, raw: Path, analysis: dict) -> dict:
    from noisecoin import crossover_analysis as xo
    from noisecoin import statistical_analysis as st
    from noisecoin.analysis import _ei, _stack, train_arms
    from noisecoin.energy_proxy import saving

    ac, nb = cfg["analysis"], cfg["bootstrap"]
    cell = ac["primary_cell"]
    k = cfg["stages"]["confirmatory"]["cells"].index(cell)
    boot = 1000 * (k + 1)
    seeds = [int(s) for s in cfg["seeds"]["confirmatory"]]
    i7 = _ei(cfg, ac["h7_sigma"])
    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(ac["h7_sigma"])]
    clean = _stack(tab, "clean", seeds, "gauss_combined")
    noisy = _stack(tab, arm7, seeds, "gauss_combined")
    dist: dict[str, tuple[np.ndarray, float]] = {
        "S1": (paired_distribution(clean[:, i7], noisy[:, i7], st.difference, nb, boot + 1), 0.0),
        "S2": (paired_distribution(clean[:, 0], noisy[:, 0], st.difference, nb, boot + 2), -ac["h7_margin_pp"])}
    for j, b in enumerate(ac["s3_baselines"]):
        base = _stack(tab, b, seeds, "gauss_combined")
        dist[f"S3/{b}"] = (paired_distribution(base[:, i7], noisy[:, i7], st.difference, nb, boot + 10 + j), 0.0)
    w, a = _stack(tab, "clean", seeds, "gauss_weight"), _stack(tab, "clean", seeds, "gauss_activation")
    dist["S4"] = (paired_distribution(a[:, 0] - a[:, i7], w[:, 0] - w[:, i7], st.difference, nb, boot + 3), 0.0)
    g = np.array([tab[arm7][s]["allocation"]["plans"]["global"]["saving"] for s in seeds])
    p = np.array([tab[arm7][s]["allocation"]["plans"]["aptc"]["saving"] for s in seeds])
    dist["S7"] = (paired_distribution(g, p, st.difference, nb, boot + 4), 0.0)
    arms = train_arms(cfg)
    v1 = np.stack([_stack(tab, x, seeds, "gauss_combined", "v1") for x in arms], 1)
    v2 = np.stack([_stack(tab, x, seeds, "gauss_combined", "v2") for x in arms], 1)
    pc = cfg["proxy"]["default"]
    bs = xo.bootstrap(v1, v2, cfg["noise"]["sigma_eval"], ac["crossover_delta_pp"], pc["kappa"], pc["sigma0"], nb,
                      boot + 500, 0.95)
    dist["S6"] = (saving(bs["_stars"], pc["kappa"], pc["sigma0"]), ac["crossover_saving_threshold"])
    pvals = {h: bootstrap_p(d, thr) for h, (d, thr) in dist.items()}
    notes = {}
    if analysis.get("energy", {}).get("valid") and cell in (analysis["energy"].get("cells") or {}):
        c, n = energy_units(raw, cell, "train_clean"), energy_units(raw, cell, "train_noisy")
        pct = lambda b_, t_: float(100.0 * (np.mean(t_) - np.mean(b_)) / np.mean(b_))
        pvals["S5"] = bootstrap_p(paired_distribution(c, n, pct, nb, 99), 0.0)
    else:
        notes["S5"] = "no valid measured energy for the primary cell: S5 is not in the family (11 tests)"
    return {"p_values": pvals, "holm_adjusted": holm(pvals), "m": len(pvals), "notes": notes,
            "definition": "p = min(1, 2 min(P*(T <= threshold), P*(T >= threshold))) over the bootstrap sample"}


def run(results: Path = rc.RESULTS, cfg: dict | None = None, original_raw: Path = rc.ORIGINAL_RAW,
        original_cfg_path: Path = rc.ORIGINAL_CONFIG, raw: Path | None = None) -> dict:
    from noisecoin import statistical_analysis as st
    from noisecoin.analysis import tables
    from noisecoin.experiment_runner import load_runs
    from noisecoin.reproducibility import dump_json, load_config

    cfg = cfg or rc.load_replication_config()
    raw = raw or results / "raw"
    analysis = json.loads((results / "processed" / "analysis.json").read_text(encoding="utf-8"))
    cell = cfg["analysis"]["primary_cell"]
    k = cfg["stages"]["confirmatory"]["cells"].index(cell)
    seeds = [int(s) for s in cfg["seeds"]["confirmatory"]]
    tab = tables(load_runs(raw / "confirmatory"), cfg, cell, "confirmatory")
    nb = cfg["bootstrap"]
    out: dict = {"cell": cell, "decides_nothing": True}
    try:
        c0, n7 = _d7_parts(tab, cfg, seeds)
    except KeyError as e:
        out["error"] = f"incomplete records on {cell}: {e!r}; the sensitivity checks are not computable"
        dump_json(results / "processed" / "replication_report.json", out)
        return out
    d = n7 - c0
    out["i_t_interval"] = t_interval(d, 0.95)
    out["ii_halves"] = {}
    for split in ("v1", "v2"):
        b, t = _d7_parts(tab, cfg, seeds, split=split)
        out["ii_halves"][split] = st.paired_bootstrap(b, t, st.difference, nb, 1000 * (k + 1), 0.95)
    b, t = _d7_parts(tab, cfg, seeds, family="uniform_combined")
    out["iii_uniform"] = st.paired_bootstrap(b, t, st.difference, nb, 1000 * (k + 1), 0.95)
    out["iv_energy_cpu_beside_S5"] = {c: {"train_cpu_increase_pct": e.get("train_cpu_increase_pct"),
                                          "train_j_increase_pct": e.get("train_j_increase_pct")}
                                      for c, e in (analysis.get("energy", {}).get("cells") or {}).items()}
    ocfg = load_config(original_cfg_path)
    oseeds = [int(s) for s in ocfg["seeds"]["confirmatory"]]
    otab = tables({k2: v for k2, v in load_runs(original_raw / "confirmatory").items() if v["cell"] == cell}, ocfg,
                  cell, "confirmatory")
    oc, on = _d7_parts(otab, ocfg, oseeds)
    out["v_replication_minus_original_D7"] = independent_difference(d, on - oc, nb, 7, 0.95)
    try:
        out["holm_cell_C"] = holm_family(tab, cfg, raw, analysis)
    except KeyError as e:
        out["holm_cell_C"] = {"error": f"incomplete records: {e!r}"}
    dump_json(results / "processed" / "replication_report.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
