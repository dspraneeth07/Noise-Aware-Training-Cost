"""Six-label verdicts for the GAI-007 replication (preregistration Sections 2.3, 6.3 and 8.2 to 8.4).

Labels, applied per hypothesis and cell in this fixed order; the first that applies is the verdict:

    INVALID EXPERIMENT        a gate, code-digest, data-MD5 or leakage failure touches the data the test needs
    NOT IDENTIFIABLE          the runs (or, for S5, the valid measured energy) the test needs are missing, or the
                              interval is not finite
    then the interval rules:
    H7, S2   SUPPORTED L >= -1 and U > +1;  EQUIVALENT WITHIN BOUNDS L >= -1 and U <= +1;  REFUTED U < -1;
             INCONCLUSIVE otherwise                                                        (pp)
    S1, S7   SUPPORTED L > 0;  REFUTED U < 0;  EQUIVALENT WITHIN BOUNDS -m < L and U < m;  INCONCLUSIVE otherwise
             (m = 0.5 pp for S1, 0.01 of E0 for S7)
    S3       per baseline the S1 rule; SUPPORTED if all SUPPORTED, REFUTED if any REFUTED, EQUIVALENT WITHIN BOUNDS
             if none REFUTED and at least one EQUIVALENT, INCONCLUSIVE otherwise
    S4       SUPPORTED 0 outside [L, U];  REFUTED -0.5 < L and U < 0.5;  INCONCLUSIVE otherwise
    S5       SUPPORTED L > 0;  REFUTED U < 0;  INCONCLUSIVE otherwise                       (%)
    S6       SUPPORTED L >= 0.10;  REFUTED U < 0.10;  INCONCLUSIVE otherwise               (fraction of E0)

Confidence levels (Section 6.3): 95% for H7 on cell C only; 98.75% for every other test. The package's analysis
applies 95% to every hypothesis on cell C, so this script recomputes every confirmatory interval from the run
records with the package's own functions and bootstrap seeds at the registered level, and checks that, at the
package's level, the recomputation reproduces analysis.json exactly. The package's own label is reported beside the
six-label verdict. Recomputing from the records also lets a hypothesis be decided when an arm it does not need is
missing (the package then drops the whole cell).

    python replication/map_verdicts.py    reads results/, writes results/processed/verdicts_six_label.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

import repl_common as rc

SUP, REF, INC = "SUPPORTED", "REFUTED", "INCONCLUSIVE"
EQV, NID, INV = "EQUIVALENT WITHIN BOUNDS", "NOT IDENTIFIABLE", "INVALID EXPERIMENT"
LABELS = (SUP, REF, INC, EQV, NID, INV)
HYPOTHESES = ("H7", "S1", "S2", "S3", "S4", "S5", "S6", "S7")
PRIMARY_LEVEL, SECONDARY_LEVEL = 0.95, 0.9875
STAGE_COMMAND = {"confirmatory": "run confirmatory", "replication": "run replication", "separation": "run separation"}


# ------------------------------------------------------------------ interval rules (pure functions) -------------
def _finite(lo: float, hi: float) -> bool:
    return lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)


def rule_noninferiority(lo: float, hi: float, margin: float = 1.0) -> str:
    """H7 and S2: threshold -margin, equivalence band [-margin, +margin] (pp)."""
    if lo >= -margin and hi > margin:
        return SUP
    if lo >= -margin and hi <= margin:
        return EQV
    if hi < -margin:
        return REF
    return INC


def rule_superiority(lo: float, hi: float, m: float) -> str:
    """S1 (m = 0.5 pp), S7 (m = 0.01) and each S3 baseline (m = 0.5 pp)."""
    if lo > 0:
        return SUP
    if hi < 0:
        return REF
    if -m < lo and hi < m:
        return EQV
    return INC


def rule_s3(per_baseline: list[str]) -> str:
    if per_baseline and all(x == SUP for x in per_baseline):
        return SUP
    if any(x == REF for x in per_baseline):
        return REF
    if any(x == EQV for x in per_baseline):
        return EQV
    return INC


def rule_two_sided(lo: float, hi: float, m: float = 0.5) -> str:
    """S4: a difference in either direction; equivalence within the band refutes it."""
    if lo > 0 or hi < 0:
        return SUP
    if -m < lo and hi < m:
        return REF
    return INC


def rule_sign(lo: float, hi: float) -> str:
    """S5: no equivalence band."""
    if lo > 0:
        return SUP
    if hi < 0:
        return REF
    return INC


def rule_threshold(lo: float, hi: float, thr: float = 0.10) -> str:
    """S6."""
    if lo >= thr:
        return SUP
    if hi < thr:
        return REF
    return INC


def decide(invalid: list[str], unidentifiable: list[str], ci: dict | None, rule: Callable[[float, float], str]) -> dict:
    """INVALID first, NOT IDENTIFIABLE second, then the interval rule."""
    if invalid:
        return {"label": INV, "reasons": invalid}
    if unidentifiable:
        return {"label": NID, "reasons": unidentifiable}
    if ci is None or not _finite(ci.get("ci_low"), ci.get("ci_high")):
        return {"label": NID, "reasons": ["interval not finite"]}
    return {"label": rule(ci["ci_low"], ci["ci_high"]), "reasons": []}


# ------------------------------------------------------------------ recomputation from run records -------------
def required_arms(cfg: dict) -> dict[str, list[str]]:
    from noisecoin.analysis import train_arms

    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(cfg["analysis"]["h7_sigma"])]
    return {"H7": ["clean", arm7], "S1": ["clean", arm7], "S2": ["clean", arm7],
            "S3": [arm7] + list(cfg["analysis"]["s3_baselines"]), "S4": ["clean"], "S6": train_arms(cfg),
            "S7": [arm7]}


def registered_level(cfg: dict, cell: str, hyp: str) -> float:
    return PRIMARY_LEVEL if (cell == cfg["analysis"]["primary_cell"] and hyp == "H7") else SECONDARY_LEVEL


def cell_intervals(tab: dict, cfg: dict, cell: str, k: int, seeds: list[int], level_of: Callable[[str], float],
                   only: set[str] | None = None) -> dict[str, Any]:
    """The confirmatory intervals of one cell, computed exactly as noisecoin.analysis does (same functions, same
    bootstrap seeds 1000(k+1) + offset), at the level `level_of(hypothesis)`. Hypotheses whose arms are incomplete
    are returned as {"missing": [...]}."""
    from noisecoin import crossover_analysis as xo
    from noisecoin import statistical_analysis as st
    from noisecoin.analysis import _ei, _stack, train_arms

    ac, nb = cfg["analysis"], cfg["bootstrap"]
    boot = 1000 * (k + 1)
    i7 = _ei(cfg, ac["h7_sigma"])
    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(ac["h7_sigma"])]
    req = required_arms(cfg)
    out: dict[str, Any] = {}

    def missing(h: str) -> list[str]:
        return [f"{a} seed {s}" for a in req[h] for s in seeds if s not in tab.get(a, {})]

    want = [h for h in ("H7", "S1", "S2", "S3", "S4", "S6", "S7") if only is None or h in only]
    for h in want:
        if missing(h):
            out[h] = {"missing": missing(h)}
    if "H7" in want and "H7" not in out or "S1" in want and "S1" not in out or "S2" in want and "S2" not in out:
        clean = _stack(tab, "clean", seeds, "gauss_combined")
        noisy = _stack(tab, arm7, seeds, "gauss_combined")
        if "H7" in want and "H7" not in out:
            out["H7"] = st.paired_bootstrap(clean[:, 0], noisy[:, i7], st.difference, nb, boot, level_of("H7"))
        if "S1" in want and "S1" not in out:
            out["S1"] = st.paired_bootstrap(clean[:, i7], noisy[:, i7], st.difference, nb, boot + 1, level_of("S1"))
        if "S2" in want and "S2" not in out:
            out["S2"] = st.paired_bootstrap(clean[:, 0], noisy[:, 0], st.difference, nb, boot + 2, level_of("S2"))
    if "S3" in want and "S3" not in out:
        noisy = _stack(tab, arm7, seeds, "gauss_combined")
        per = {}
        for j, b in enumerate(ac["s3_baselines"]):
            base = _stack(tab, b, seeds, "gauss_combined")
            per[b] = st.paired_bootstrap(base[:, i7], noisy[:, i7], st.difference, nb, boot + 10 + j, level_of("S3"))
        out["S3"] = {"per_baseline": per}
    if "S4" in want and "S4" not in out:
        w = _stack(tab, "clean", seeds, "gauss_weight")
        a = _stack(tab, "clean", seeds, "gauss_activation")
        out["S4"] = st.paired_bootstrap(a[:, 0] - a[:, i7], w[:, 0] - w[:, i7], st.difference, nb, boot + 3,
                                        level_of("S4"))
    if "S7" in want and "S7" not in out:
        if all("allocation" in tab[arm7][s] for s in seeds):
            g = np.array([tab[arm7][s]["allocation"]["plans"]["global"]["saving"] for s in seeds])
            p = np.array([tab[arm7][s]["allocation"]["plans"]["aptc"]["saving"] for s in seeds])
            out["S7"] = st.paired_bootstrap(g, p, st.difference, nb, boot + 4, level_of("S7"))
        else:
            out["S7"] = {"missing": [f"allocation record of {arm7}"]}
    if "S6" in want and "S6" not in out:
        arms = train_arms(cfg)
        v1 = np.stack([_stack(tab, a, seeds, "gauss_combined", "v1") for a in arms], 1)
        v2 = np.stack([_stack(tab, a, seeds, "gauss_combined", "v2") for a in arms], 1)
        pc = cfg["proxy"]["default"]
        b = xo.bootstrap(v1, v2, cfg["noise"]["sigma_eval"], ac["crossover_delta_pp"], pc["kappa"], pc["sigma0"],
                         nb, boot + 500, level_of("S6"))
        out["S6"] = {**b["saving"], "sigma_star": b["sigma_star"]}
    return out


def _same(a: dict, b: dict) -> bool:
    return all(float(a[k]) == float(b[k]) for k in ("estimate", "ci_low", "ci_high"))


def consistency(recomputed: dict, package_cell: dict) -> list[str]:
    """Differences between the recomputation at the package's level and analysis.json (must be none)."""
    bad = []
    hyp = package_cell["hypotheses"]
    for h in ("H7", "S1", "S2", "S4", "S7", "S6"):
        if h in recomputed and "missing" not in recomputed[h] and h in hyp and not _same(recomputed[h], hyp[h]):
            bad.append(h)
    if "S3" in recomputed and "per_baseline" in recomputed["S3"]:
        for b, ci in recomputed["S3"]["per_baseline"].items():
            if not _same(ci, hyp["S3"]["per_baseline"][b]):
                bad.append(f"S3/{b}")
    return bad


# ------------------------------------------------------------------ invalidity sources ---------------------------
def gate_problems(gate_log: list[dict], raw: Path) -> dict[str, list[str]]:
    """Per stage ('confirmatory', 'replication', 'separation', 'energy', 'analyze'): reasons for INVALID."""
    out: dict[str, list[str]] = {}
    passed = [e["command"] for e in gate_log if e.get("passed")]
    for stage, cmd in STAGE_COMMAND.items():
        if any((raw / stage).glob("*.json")) and cmd not in passed:
            out.setdefault(stage, []).append(f"records of stage {stage} exist without a passing gate for '{cmd}'")
    if (raw / "energy" / "session.json").exists() and not any(c.startswith("energy") for c in passed):
        out.setdefault("energy", []).append("an energy session exists without a passing gate for an energy attempt")
    if "analyze" not in passed:
        out.setdefault("analyze", []).append("no passing gate for 'analyze'")
    return out


def md5_failures(raw: Path, stage: str = "confirmatory") -> dict[str, list[str]]:
    """Cells with a failed run whose traceback reports a dataset MD5 mismatch (datasets.py raises this message)."""
    out: dict[str, list[str]] = {}
    for p in sorted((raw / stage / "failed").glob("*.txt")):
        if "MD5 does not match" in p.read_text(encoding="utf-8", errors="replace"):
            out.setdefault(p.stem.split(f"-{stage}-")[0], []).append(f"dataset MD5 failure in {p.stem}")
    return out


# ------------------------------------------------------------------ the mapping ----------------------------------
def map_all(cfg: dict, results: Path, gate_now: dict, raw: Path | None = None) -> dict:
    """Six-label verdicts for every confirmatory hypothesis and cell, plus the internal replication stage.
    `raw` defaults to results/raw (the unit tests point it at the original study's records, read only)."""
    from noisecoin.analysis import tables
    from noisecoin.experiment_runner import load_runs

    raw, processed = (raw or results / "raw"), results / "processed"
    analysis = json.loads((processed / "analysis.json").read_text(encoding="utf-8"))
    leak_path = processed / "leakage_checks.json"
    leakage = json.loads(leak_path.read_text(encoding="utf-8")) if leak_path.exists() else None
    import gate as gate_mod

    gp = gate_problems(gate_mod.read_log(results / "logs"), raw)
    md5 = md5_failures(raw)
    global_inv = [] if gate_now.get("passed") else ["gate fails at mapping time: code or configuration changed"]
    global_inv += gp.get("analyze", [])
    if leakage is None:
        global_inv.append("leakage checks were not run")
    else:
        global_inv += leakage.get("global_failures", [])
    runs = load_runs(raw / "confirmatory")
    seeds = [int(s) for s in cfg["seeds"]["confirmatory"]]
    verdicts: dict[str, dict] = {}
    consistency_report: dict[str, list[str]] = {}
    for k, cell in enumerate(cfg["stages"]["confirmatory"]["cells"]):
        tab = tables(runs, cfg, cell, "confirmatory")
        inv_cell = global_inv + gp.get("confirmatory", []) + md5.get(cell, [])
        if leakage is not None:
            inv_cell += leakage.get("cell_failures", {}).get(cell, [])
        ci = cell_intervals(tab, cfg, cell, k, seeds, lambda h, c=cell: registered_level(cfg, c, h))
        pkg = analysis["cells"].get(cell)
        if pkg is not None:
            at_pkg = cell_intervals(tab, cfg, cell, k, seeds, lambda h: pkg["level"])
            bad = consistency(at_pkg, pkg)
            consistency_report[cell] = bad
            if bad:
                inv_cell = inv_cell + [f"recomputed intervals differ from analysis.json: {bad}"]
        cv: dict[str, dict] = {}
        for h in ("H7", "S1", "S2", "S4", "S6", "S7"):
            c = ci[h]
            nid = [f"missing {m}" for m in c.get("missing", [])]
            rule = {"H7": rule_noninferiority, "S2": rule_noninferiority,
                    "S1": lambda lo, hi: rule_superiority(lo, hi, cfg["analysis"]["equivalence_pp"]),
                    "S7": lambda lo, hi: rule_superiority(lo, hi, 0.01),
                    "S4": lambda lo, hi: rule_two_sided(lo, hi, cfg["analysis"]["equivalence_pp"]),
                    "S6": lambda lo, hi: rule_threshold(lo, hi, cfg["analysis"]["crossover_saving_threshold"])}[h]
            d = decide(inv_cell, nid, None if nid else c, rule)
            cv[h] = {**d, **({k2: c[k2] for k2 in ("estimate", "ci_low", "ci_high", "level")} if not nid else {})}
        s3 = ci["S3"]
        if "missing" in s3:
            cv["S3"] = decide(inv_cell, [f"missing {m}" for m in s3["missing"]], None, rule_superiority)
        else:
            per = {b: decide(inv_cell, [], v, lambda lo, hi: rule_superiority(lo, hi, cfg["analysis"]["equivalence_pp"]))
                   ["label"] for b, v in s3["per_baseline"].items()}
            d = decide(inv_cell, [b for b, v in s3["per_baseline"].items()
                                  if not _finite(v["ci_low"], v["ci_high"])], {"ci_low": 0.0, "ci_high": 0.0},
                       lambda lo, hi: rule_s3(list(per.values())))
            cv["S3"] = {**d, "per_baseline": {b: {"label": per[b], "ci_low": v["ci_low"], "ci_high": v["ci_high"]}
                                              for b, v in s3["per_baseline"].items()}}
        cv["S5"] = s5_verdict(cfg, cell, analysis, global_inv + gp.get("energy", []))
        for h in HYPOTHESES:
            cv[h]["package_label"] = (pkg["hypotheses"][h]["outcome"] if pkg is not None else "cell absent from analysis.json")
        verdicts[cell] = cv
    rep = {}
    for cell, d in analysis.get("replication", {}).items():
        inv = global_inv + gp.get("replication", [])
        rep[cell] = {"H7": decide(inv, [], d["H7"], rule_noninferiority)["label"],
                     "S1": decide(inv, [], d["S1"], lambda lo, hi: rule_superiority(lo, hi, cfg["analysis"]["equivalence_pp"]))["label"],
                     "S2": decide(inv, [], d["S2"], rule_noninferiority)["label"]}
    primary = cfg["analysis"]["primary_cell"]
    out = {"verdict_H7_primary_cell": verdicts[primary]["H7"]["label"], "cells": verdicts,
           "internal_replication_stage": rep, "package_consistency": consistency_report,
           "levels": {"H7 on " + primary: PRIMARY_LEVEL, "every other test": SECONDARY_LEVEL}}
    return out


def s5_verdict(cfg: dict, cell: str, analysis: dict, invalid: list[str]) -> dict:
    e = analysis.get("energy", {})
    nid = []
    if cell not in cfg["energy"]["cells"]:
        nid.append("cell not in the energy session (by design)")
    elif not e.get("valid"):
        nid.append("no valid measured energy session: " + "; ".join(e.get("reasons") or []))
    elif e.get("label") != "DIRECT_CPU_ENERGY":
        nid.append(f"source tag {e.get('source_tag')} is not a measured tag")
    else:
        ce = (e.get("cells") or {}).get(cell)
        if ce is None or ce.get("n_blocks", 0) < 2:
            nid.append("fewer than two valid blocks for this cell")
    ci = None if nid else e["cells"][cell]["train_j_increase_pct"]
    d = decide(invalid, nid, ci, rule_sign)
    return {**d, **({k: ci[k] for k in ("estimate", "ci_low", "ci_high", "level")} if ci else {})}


def run(results: Path = rc.RESULTS, cfg: dict | None = None, gate_now: dict | None = None) -> dict:
    import gate as gate_mod

    cfg = cfg or rc.load_replication_config()
    gate_now = gate_now if gate_now is not None else gate_mod.evaluate()
    out = map_all(cfg, results, gate_now)
    from noisecoin.reproducibility import dump_json

    dump_json(results / "processed" / "verdicts_six_label.json", out)
    return out


def main() -> int:
    out = run()
    print(json.dumps({c: {h: v["label"] for h, v in d.items()} for c, d in out["cells"].items()}, indent=1))
    print("H7 on the primary cell:", out["verdict_H7_primary_cell"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
