"""metrics.json (the repository schema plus the fields the study protocol requires) and paper/numbers.tex.

Unavailable measurements are null, never zero. Measured energy appears only from a valid session, with its source
tag. The energy proxy is reported in its own block, labelled as a model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from .energy_proxy import LABEL
from .reproducibility import config_hash, dump_json, environment, preregistration_hash

LIMITATIONS = [
    "Noise is simulated in software on a digital CPU; no device that trades precision for energy was measured.",
    "Measured CPU package energy can show only the overhead of simulating noise, not a saving.",
    "The energy proxy is an illustrative, uncalibrated model; no published measurement supports its logarithmic form.",
    "Multiplicative Gaussian operand noise does not describe additive thermal noise, device variation fixed per chip, "
    "saturation, or bit-level memory errors (the latter two only partly through the bit-flip evaluation).",
    "Small networks (two MLPs, one 137k-parameter CNN), one processor.",
]


def _ci(d: dict | None) -> dict:
    d = d or {}
    return {"value": d.get("estimate"), "ci_low": d.get("ci_low"), "ci_high": d.get("ci_high")}


def build_metrics(cfg: dict, an: dict, root: Path) -> dict:
    meta = yaml.safe_load((root / "metadata.yaml").read_text(encoding="utf-8"))
    primary = cfg["analysis"]["primary_cell"]
    pc = an["cells"][primary]
    h7 = pc["hypotheses"]["H7"]
    verdict = {"SUPPORTED": "supported", "REFUTED": "refuted"}.get(h7["outcome"], "ambiguous")
    e = an.get("energy", {})
    ok = bool(e.get("valid"))
    ecell = (e.get("cells") or {}).get(primary) if ok else None
    tag = e.get("source_tag") if ok else None
    blocks = [b for b in (e.get("blocks") or []) if b.get("valid")]
    sm = pc["summary"]
    i7 = cfg["noise"]["sigma_eval"].index(cfg["analysis"]["h7_sigma"])
    clean_iv = {"estimate": sm["clean"]["gauss_combined"]["mean"][0], "ci_low": sm["clean"]["gauss_combined"]["ci_low"][0],
                "ci_high": sm["clean"]["gauss_combined"]["ci_high"][0]}
    quantities = {
        "construct": {**_ci(h7), "unit": f"percentage points: accuracy of the network trained and evaluated with "
                                         f"combined noise at {cfg['analysis']['h7_sigma']} minus noise-free accuracy, "
                                         f"cell {primary}"},
        "energy_joules": {"value": ecell["train_j_clean"] if ecell else None, "ci_low": None, "ci_high": None,
                          "unit": f"J net CPU package energy per noise-free training step, cell {primary} "
                                  f"({'measured' if ecell else 'not measured'})", "source_tag": tag},
        "task_performance": {**_ci(clean_iv), "unit": f"validation accuracy (%), noise-free network, clean evaluation, "
                                                      f"cell {primary}"},
        "wall_time_seconds": {"value": sm["clean"]["wall_s"], "ci_low": None, "ci_high": None,
                              "unit": f"s per run including evaluation (parallel workers), noise-free arm, cell {primary}"},
        "flops": {"value": float(2 * sum(pc["macs"])), "ci_low": None, "ci_high": None,
                  "unit": f"FLOP per example per forward pass (2 x multiply-accumulates, analytic), cell {primary}"},
        "peak_memory_bytes": {"value": sm["clean"]["peak_memory_bytes"], "ci_low": None, "ci_high": None,
                              "unit": f"B peak working set per worker process, cell {primary}"},
    }
    energy = {"source_tag": tag, "kind": "measured" if ok else None,
              "boundary": e.get("boundary") if ok else "not measured", "sampling_interval_s": None,
              "idle_baseline_w": float(np.mean([b["idle_w"] for b in blocks])) if blocks else None,
              "drift_w": None, "uncertainty_j": None, "measurement_status": e.get("label") or "ENERGY_NOT_AVAILABLE",
              "session_valid": ok, "valid_block_fraction": e.get("valid_block_fraction")}
    cells = {}
    for cell, c in an["cells"].items():
        s = c["summary"]
        arms = c["crossover"]["train_arms"]
        cells[cell] = {
            "title": c["title"], "level": c["level"],
            "hypotheses": {k: v["outcome"] for k, v in c["hypotheses"].items()},
            "accuracy_surface": {"rows_sigma_train": cfg["noise"]["sigma_train"],
                                 "columns_sigma_eval": cfg["noise"]["sigma_eval"],
                                 "mean": [s[a]["gauss_combined"]["mean"] for a in arms]},
            "clean_accuracy": s["clean"]["gauss_combined"]["mean"][0],
            "noisy_accuracy": {a: s[a]["gauss_combined"]["mean"][i7] for a in arms},
            "accuracy_degradation": {a: s[a]["gauss_combined"]["mean"][0] - s[a]["gauss_combined"]["mean"][i7] for a in arms},
            "noise_robustness": {a: [m - s[a]["gauss_combined"]["mean"][0] for m in s[a]["gauss_combined"]["mean"]]
                                 for a in arms},
            "weight_noise_results": {a: s[a]["gauss_weight"]["mean"] for a in s if a.startswith("weight_") or a == "clean"},
            "activation_noise_results": {a: s[a]["gauss_activation"]["mean"] for a in s
                                         if a.startswith("act_") or a == "clean"},
            "combined_noise_results": {a: s[a]["gauss_combined"]["mean"] for a in arms},
            "dropout_baseline": {a: s[a]["gauss_combined"]["mean"] for a in s if a.startswith("dropout")},
            "posthoc_robustness_results": {a: s[a]["gauss_combined"]["mean"]
                                           for a in ("swa", "long_x1.5", "wd_x5", "batch_small", "qat_4bit") if a in s},
            "training_cpu_seconds": {a: s[a]["train_cpu_s"] for a in s},
            "inference_cpu_seconds_per_pass": {"noise_free_network": s["clean"]["eval_cpu_per_pass"]},
            "inference_wall_seconds_per_pass": {"noise_free_network": s["clean"]["eval_wall_per_pass"]},
            "noise_overhead_cpu": c["overhead_cpu"],
            "peak_memory_mb": s["clean"]["peak_memory_bytes"] / 2 ** 20,
            "crossover_sigma": c["crossover"]["sigma_star"],
            "crossover_accuracy": c["crossover"]["point"]["accuracy_at_star"],
            "crossover_resource_saving": c["crossover"]["saving"],
            "crossover_feasible_set_is_interval": c["crossover"]["point"]["feasible_is_interval"],
            "statistical_confidence_intervals": {k: {kk: v.get(kk) for kk in ("estimate", "ci_low", "ci_high", "level", "n")}
                                                 for k, v in c["hypotheses"].items() if "ci_low" in v},
            "allocation": {a: s[a].get("allocation") for a in cfg["aptc"]["arms"] if s.get(a, {}).get("allocation")},
        }
    sens = pc["crossover"]["sensitivity"]
    grid = [r for r in sens if r["name"] == "grid"]
    return {
        "schema_version": "0.2.0", "experiment_id": "GAI-007", "experiment_name": "NoiseCoin", "project_id": "GAI-007",
        "status": "COMPLETE", "experiment_status": "COMPLETE", "mode": cfg.get("mode", "full"), "execution_mode": "CPU_ONLY",
        "verdict": verdict, "primary_hypothesis_outcome": h7["outcome"], "primary_cell": primary,
        "criterion": {"statistic": f"A({cfg['analysis']['h7_sigma']}, {cfg['analysis']['h7_sigma']}) - A(0, 0) in "
                                   f"percentage points, cell {primary}, lower {100 * h7['level']:.4g}% bound",
                      "op": ">=", "threshold": -cfg["analysis"]["h7_margin_pp"]},
        "test_statistic": {"name": "noise_trained_minus_noise_free_accuracy_pp", "value": h7["estimate"],
                           "ci_low": h7["ci_low"], "ci_high": h7["ci_high"]},
        "quantities": quantities, "energy": energy, "replicates": [],
        "preregistration_hash": meta["preregistration"]["sha256"],
        "preregistration_hash_matches": meta["preregistration"]["sha256"] == preregistration_hash(root),
        "configuration_hash": config_hash(root),
        "hardware_environment": environment(), "environment": environment(),
        "dataset": {c: an["cells"][c]["data"] for c in an["cells"]},
        "architecture": {c: {**cfg["cells"][c]["model"], "n_parameters": an["cells"][c]["n_parameters"],
                             "macs_per_example": an["cells"][c]["macs"]} for c in an["cells"]},
        "seed_count": {"confirmatory": len(cfg["seeds"]["confirmatory"]), "replication": len(cfg["seeds"]["replication"]),
                       "energy": len(cfg["energy"]["seeds"])},
        "sigma_train_grid": cfg["noise"]["sigma_train"], "sigma_eval_grid": cfg["noise"]["sigma_eval"],
        "cells": cells,
        "noise_generation_overhead": {c: d for c, d in (e.get("cells") or {}).items()} if ok else None,
        "measured_energy_joules": {c: {k: d[k] for k in ("train_j_clean", "train_j_noisy", "infer_j_clean",
                                                          "infer_j_noisy", "noise_only_j")}
                                   for c, d in (e.get("cells") or {}).items()} if ok else None,
        "energy_measurement_source": tag, "energy_measurement_validity": e.get("label") if ok else "ENERGY_NOT_AVAILABLE",
        "energy_session": {k: e.get(k) for k in ("valid", "valid_block_fraction", "reasons", "boundary")},
        "energy_proxy_parameters": {"label": LABEL, "form": "E(sigma) = E0 [1 - kappa ln(1 + sigma/sigma0)]",
                                    "default": cfg["proxy"]["default"], "kappa_grid": cfg["proxy"]["kappa_grid"],
                                    "sigma0_grid": cfg["proxy"]["sigma0_grid"], "sigma_top": cfg["proxy"]["sigma_top"]},
        "energy_proxy_results": {"label": LABEL,
                                 "saving_at_crossover": {c: an["cells"][c]["crossover"]["saving"] for c in an["cells"]},
                                 "scenarios": [r for r in sens if r["name"] != "grid"],
                                 "thermal": pc["crossover"]["thermal"]},
        "kappa_sensitivity": {f"{k:g}": [r["saving"]["estimate"] if r["saving"] else None for r in grid if r["kappa"] == k]
                              for k in cfg["proxy"]["kappa_grid"]},
        "sigma0_sensitivity": {f"{s:g}": [r["saving"]["estimate"] if r["saving"] else None for r in grid
                                          if r["sigma0"] == s] for s in cfg["proxy"]["sigma0_grid"]},
        "replication": {c: {k: v["outcome"] for k, v in r.items()} for c, r in an.get("replication", {}).items()},
        "failed_runs": an["failed_runs"],
        "deviations": "see results/DEVIATIONS.md",
        "limitations": LIMITATIONS,
    }


def numbers_tex(m: dict) -> str:
    lines = ["% Generated by noisecoin.reporting from metrics.json. Never edit by hand."]
    macro = {"construct": "Construct", "energy_joules": "Energy", "task_performance": "Performance",
             "wall_time_seconds": "WallTime", "flops": "Flops", "peak_memory_bytes": "PeakMemory"}
    for key, name in macro.items():  # repository standard macros, checked by gates.py
        qd = m["quantities"][key]
        for field, suffix in (("value", ""), ("ci_low", "Low"), ("ci_high", "High")):
            v = qd[field]
            lines.append(f"\\newcommand{{\\GAI{name}{suffix}}}{{{'n/a' if v is None else f'{v:.4g}'}}}")
    lines.append(f"\\newcommand{{\\GAIVerdict}}{{{m['verdict']}}}")
    lines.append(f"\\newcommand{{\\EnergyValid}}{{{'valid' if m['energy_session']['valid'] else 'not valid'}}}")
    return "\n".join(lines) + "\n"


def write_all(cfg: dict, results: Path, root: Path) -> None:
    from .visualization import make_all

    an = json.loads((results / "processed" / "analysis.json").read_text(encoding="utf-8"))
    m = build_metrics(cfg, an, root)
    dump_json(root / "metrics.json", m)
    (root / "paper").mkdir(parents=True, exist_ok=True)
    (root / "paper" / "numbers.tex").write_text(numbers_tex(m), encoding="utf-8")
    make_all(an, cfg, root / "figures")
