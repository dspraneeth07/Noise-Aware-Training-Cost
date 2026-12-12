"""Dry-run of the whole replication analysis on simulated data (preregistration Section 11.1, task T5).

Each scenario writes simulated records (simulate_records.py) for the confirmatory stage (4 cells, 22 arms, seeds
200 to 209), the internal replication stage (seeds 300 to 309), the separation stage and the energy session into
a temporary results folder, then runs exactly the analysis chain of `run_replication.py analyze`: the package's
run_analysis, leakage_checks, map_verdicts and replication_report. The expected six-label verdict of every
hypothesis on every cell is fixed below, before the run, from the planted effects; a scenario passes only if every
obtained label equals its expected label, every planted D7 and every planted energy increase lies inside its
interval, and the energy-attempt record (where the scenario has one) is as expected.

    python replication/dry_run.py      writes replication/dryrun/dryrun_report.json; exit code 1 if any FAIL
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import repl_common as rc
from map_verdicts import EQV, INC, INV, NID, REF, SUP
from simulate_records import CellPlan, EnergyPlan, Templates, write_energy, write_stage

BASELINES = ("dropout_0.1", "dropout_0.3", "wd_x5", "long_x1.5", "swa", "batch_small")
CELLS = ("A_moons", "A_mixture", "B_mnist", "C_cifar10")
ENERGY_CELLS = ("B_mnist", "C_cifar10")

# ---------------------------------------------------------------- planted cell plans and their expected labels --
PLAN_REF = CellPlan(h7=(-1.95, 0.66), s1=(1.1, 0.5), s2=(-0.5, 0.94),
                    s3={"dropout_0.1": (-1.5, 0.5), **{b: (1.0, 0.5) for b in BASELINES[1:]}},
                    s4=(0.5, 0.2), s7=(0.05, 0.01), sigma_star=0.075)
EXP_REF = {"H7": REF, "S1": SUP, "S2": INC, "S3": REF, "S4": SUP, "S6": REF, "S7": SUP}

PLAN_EQV = CellPlan(h7=(0.0, 0.66), s1=(0.0, 0.3), s2=(0.0, 0.5), s3={b: (0.0, 0.2) for b in BASELINES},
                    s4=(0.0, 0.1), s7=(0.0, 0.002), sigma_star=0.15)
EXP_EQV = {"H7": EQV, "S1": EQV, "S2": EQV, "S3": EQV, "S4": REF, "S6": SUP, "S7": EQV}

PLAN_SUP = CellPlan(h7=(1.6, 0.4), s1=(1.0, 0.3), s2=(1.6, 0.4), s3={b: (1.0, 0.3) for b in BASELINES},
                    s4=(-0.5, 0.2), s7=(-0.05, 0.01), sigma_star=0.2)
EXP_SUP = {"H7": SUP, "S1": SUP, "S2": SUP, "S3": SUP, "S4": SUP, "S6": SUP, "S7": REF}

PLAN_INC = CellPlan(h7=(-1.0, 0.66), s1=(0.2, 0.66), s2=(-1.0, 0.66), s3={b: (0.2, 0.66) for b in BASELINES},
                    s4=(0.2, 0.66), s7=(0.005, 0.01), sigma_star=0.1)
EXP_INC = {"H7": INC, "S1": INC, "S2": INC, "S3": INC, "S4": INC, "S6": SUP, "S7": INC}

ENERGY_ORIGINAL_LIKE = EnergyPlan(increase_pct={"B_mnist": (111.0, 8.1), "C_cifar10": (25.0, 5.7)})
ENERGY_NULL = EnergyPlan(increase_pct={"B_mnist": (0.0, 3.0), "C_cifar10": (0.0, 3.0)})
ENERGY_NEGATIVE = EnergyPlan(increase_pct={"B_mnist": (-20.0, 5.0), "C_cifar10": (-20.0, 5.0)})
ENERGY_INVALID = EnergyPlan(increase_pct={"B_mnist": (111.0, 8.1), "C_cifar10": (25.0, 5.7)}, invalid_blocks=(0, 1))
ENERGY_REFUSED = EnergyPlan(sensor_refused=True)


@dataclass
class Scenario:
    name: str
    purpose: str
    plans: dict[str, tuple[CellPlan, dict[str, str]]]
    energy: EnergyPlan
    s5: dict[str, str]
    energy_attempts: list | None = None                    # run through energy_attempts.run_attempts
    expected_attempts: dict | None = None
    override: dict[str, dict[str, str]] = field(default_factory=dict)   # {cell: {hyp: label}} replaces the plan
    mutate: Callable[[Path], None] | None = None           # applied to the raw folder before the analysis
    gate_entries: tuple[tuple[str, bool], ...] = (("run confirmatory", True), ("run replication", True),
                                                  ("run separation", True), ("energy attempt 1", True),
                                                  ("analyze", True))
    sealed_before_analysis: bool = False

    def expected(self) -> dict[str, dict[str, str]]:
        out = {}
        for cell in CELLS:
            e = dict(self.plans[cell][1])
            e["S5"] = self.s5[cell]
            e.update(self.override.get(cell, {}))
            out[cell] = e
        return out


S5_SUP = {"A_moons": NID, "A_mixture": NID, "B_mnist": SUP, "C_cifar10": SUP}
S5_NID = {c: NID for c in CELLS}
ORIGINAL_LIKE = {"C_cifar10": (PLAN_REF, EXP_REF), "B_mnist": (PLAN_EQV, EXP_EQV), "A_moons": (PLAN_SUP, EXP_SUP),
                 "A_mixture": (PLAN_INC, EXP_INC)}


def _all(cell_label: str, but_s5: bool = True) -> dict[str, str]:
    return {h: cell_label for h in ("H7", "S1", "S2", "S3", "S4", "S6", "S7")} | ({} if but_s5 else {"S5": cell_label})


def _drop_c_noisy_seed(raw: Path) -> None:
    rid = "C_cifar10-confirmatory-comb_0.1-s205"
    for ext in (".json", ".npz"):
        (raw / "confirmatory" / f"{rid}{ext}").unlink()
    (raw / "confirmatory" / "sealed" / f"{rid}.json").unlink()
    (raw / "confirmatory" / "failed").mkdir(exist_ok=True)
    (raw / "confirmatory" / "failed" / f"{rid}.txt").write_text("Traceback: MemoryError (simulated)\n",
                                                                 encoding="utf-8")


def _md5_failure_b(raw: Path) -> None:
    rid = "B_mnist-confirmatory-clean-s207"
    for ext in (".json", ".npz"):
        (raw / "confirmatory" / f"{rid}{ext}").unlink()
    (raw / "confirmatory" / "failed").mkdir(exist_ok=True)
    (raw / "confirmatory" / "failed" / f"{rid}.txt").write_text(
        "RuntimeError: mnist/train-images-idx3-ubyte.gz: MD5 does not match the published d41d8cd9; delete it and "
        "retry (simulated)\n", encoding="utf-8")


def _init_mismatch_c(raw: Path) -> None:
    p = raw / "confirmatory" / "C_cifar10-confirmatory-dropout_0.3-s203.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["init_checksum"] = "different"
    p.write_text(json.dumps(r), encoding="utf-8")


SCENARIOS = [
    Scenario("original_like", "the original pattern: H7 refuted on C, energy overhead on B and C",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP),
    Scenario("no_loss", "D7 = 0 on C (H7 holds, equivalence); zero energy change",
             {"C_cifar10": (PLAN_EQV, EXP_EQV), "B_mnist": (PLAN_REF, EXP_REF), "A_moons": (PLAN_INC, EXP_INC),
              "A_mixture": (PLAN_SUP, EXP_SUP)}, ENERGY_NULL,
             {"A_moons": NID, "A_mixture": NID, "B_mnist": INC, "C_cifar10": INC}),
    Scenario("gain", "D7 = +1.6 pp on C (supported); noisy steps cheaper (S5 refuted)",
             {"C_cifar10": (PLAN_SUP, EXP_SUP), "B_mnist": (PLAN_INC, EXP_INC), "A_moons": (PLAN_EQV, EXP_EQV),
              "A_mixture": (PLAN_REF, EXP_REF)}, ENERGY_NEGATIVE,
             {"A_moons": NID, "A_mixture": NID, "B_mnist": REF, "C_cifar10": REF}),
    Scenario("boundary_loss", "D7 = -1.0 pp on C (inconclusive); energy session invalid (3 of 5 blocks valid)",
             {"C_cifar10": (PLAN_INC, EXP_INC), "B_mnist": (PLAN_EQV, EXP_EQV), "A_moons": (PLAN_EQV, EXP_EQV),
              "A_mixture": (PLAN_EQV, EXP_EQV)}, ENERGY_INVALID, S5_NID),
    Scenario("missing_seed", "comb_0.1 seed 205 on C failed: every C hypothesis needing it is not identifiable",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP,
             override={"C_cifar10": {h: NID for h in ("H7", "S1", "S2", "S3", "S6", "S7")}},
             mutate=_drop_c_noisy_seed),
    Scenario("leakage_init", "initial weights differ across arms on C: C hypotheses using its runs are invalid",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP, override={"C_cifar10": _all(INV)}, mutate=_init_mismatch_c),
    Scenario("md5_failure", "a dataset MD5 failure on B: B hypotheses using its runs are invalid",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP, override={"B_mnist": _all(INV)}, mutate=_md5_failure_b),
    Scenario("gate_failure", "the confirmatory stage ran without a passing gate: every confirmatory test invalid",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP, override={c: _all(INV) for c in CELLS},
             gate_entries=(("run confirmatory", False), ("run replication", True), ("run separation", True),
                           ("energy attempt 1", True), ("analyze", True))),
    Scenario("sealed_early", "the sealed test file predates the analysis: every test invalid",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP, override={c: _all(INV, but_s5=False) for c in CELLS},
             sealed_before_analysis=True),
    Scenario("energy_retry", "attempt 1 refused by the sensor check, attempt 2 valid and counted",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_SUP, energy_attempts=[ENERGY_REFUSED, ENERGY_ORIGINAL_LIKE],
             expected_attempts={"counting_attempt": 2, "outcomes": ["refused_by_gate", "valid"]}),
    Scenario("energy_cap", "three refused attempts: no fourth attempt, S5 not identifiable",
             ORIGINAL_LIKE, ENERGY_ORIGINAL_LIKE, S5_NID,
             energy_attempts=[ENERGY_REFUSED, ENERGY_INVALID, "quiet_timeout", ENERGY_ORIGINAL_LIKE],
             expected_attempts={"counting_attempt": None,
                                "outcomes": ["refused_by_gate", "refused_by_gate", "refused_by_gate"]}),
]


# ---------------------------------------------------------------- running one scenario ---------------------------
def _gate_log(results: Path, entries) -> None:
    (results / "logs").mkdir(parents=True, exist_ok=True)
    with open(results / "logs" / "gate.jsonl", "a", encoding="utf-8") as f:
        for cmd, ok in entries:
            f.write(json.dumps({"time": "simulated", "command": cmd, "passed": ok, "items": {}}) + "\n")


def run_scenario(sc: Scenario, cfg: dict, tpl: Templates, work: Path, gate_now: dict) -> dict:
    import energy_attempts
    import leakage_checks
    import map_verdicts
    import replication_report
    from noisecoin.analysis import run_analysis
    from noisecoin.reproducibility import dump_json

    results = work / sc.name
    raw = results / "raw"
    seeds = [int(s) for s in cfg["seeds"]["confirmatory"]]
    rseeds = [int(s) for s in cfg["seeds"]["replication"]]
    plans = {c: p for c, (p, _) in sc.plans.items()}
    n = write_stage(raw, cfg, "confirmatory", list(CELLS), list(cfg["stages"]["confirmatory"]["arms"]), seeds,
                    plans, tpl, sc.name)
    n += write_stage(raw, cfg, "replication", list(CELLS), list(cfg["stages"]["replication"]["arms"]), rseeds,
                     plans, tpl, sc.name)
    sep_plans = {c: plans["A_mixture"] for c in cfg["stages"]["separation"]["cells"]}
    n += write_stage(raw, cfg, "separation", list(cfg["stages"]["separation"]["cells"]),
                     list(cfg["stages"]["separation"]["arms"]), seeds, sep_plans, tpl, sc.name)
    attempts = None
    if sc.energy_attempts is None:
        write_energy(raw, cfg, sc.energy, tpl, sc.name)
        _gate_log(results, sc.gate_entries)
    else:
        _gate_log(results, [e for e in sc.gate_entries if not e[0].startswith("energy")])
        queue = list(sc.energy_attempts)

        def session_fn(c: dict, r: Path) -> dict:
            plan = queue.pop(0)
            if plan == "quiet_timeout":
                raise RuntimeError(energy_attempts.QUIET_TIMEOUT_MESSAGE)
            return write_energy(r, c, plan, tpl, sc.name)

        attempts = energy_attempts.run_attempts(
            cfg, raw, results / "logs", session_fn, lambda cmd: _gate_log(results, [(cmd, True)]),
            env_fn=lambda k: {"attempt": k, "simulated": True})
    if sc.mutate:
        sc.mutate(raw)
    if sc.sealed_before_analysis:
        dump_json(results / "processed" / "sealed_test.json", {"simulated": True})
        time.sleep(0.05)
    run_analysis(cfg, raw=raw, results=results)
    leak = leakage_checks.run(results, cfg)
    verdicts = map_verdicts.map_all(cfg, results, gate_now)
    dump_json(results / "processed" / "verdicts_six_label.json", verdicts)
    report = replication_report.run(results, cfg)
    exp = sc.expected()
    rows, ok = [], True
    for cell in CELLS:
        for h in ("H7", "S1", "S2", "S3", "S4", "S5", "S6", "S7"):
            got = verdicts["cells"][cell][h]["label"]
            rows.append({"cell": cell, "hypothesis": h, "expected": exp[cell][h], "obtained": got,
                         "result": "PASS" if got == exp[cell][h] else "FAIL"})
            ok &= got == exp[cell][h]
    inside = []
    for cell in CELLS:
        v = verdicts["cells"][cell]["H7"]
        if "ci_low" in v and v["label"] != INV:
            planted_d7 = plans[cell].h7[0]
            hit = v["ci_low"] <= planted_d7 <= v["ci_high"]
            inside.append({"cell": cell, "quantity": "D7 (pp)", "planted": planted_d7, "ci": [v["ci_low"], v["ci_high"]],
                           "result": "PASS" if hit else "FAIL"})
            ok &= hit
        s5 = verdicts["cells"][cell]["S5"]
        if "ci_low" in s5 and s5["label"] != INV:
            planted_e = sc.energy.increase_pct[cell][0] if sc.energy_attempts is None else \
                ENERGY_ORIGINAL_LIKE.increase_pct[cell][0]
            hit = s5["ci_low"] <= planted_e <= s5["ci_high"]
            inside.append({"cell": cell, "quantity": "energy increase per training step (%)", "planted": planted_e,
                           "ci": [s5["ci_low"], s5["ci_high"]], "result": "PASS" if hit else "FAIL"})
            ok &= hit
    att = None
    if sc.expected_attempts is not None:
        got = {"counting_attempt": attempts["counting_attempt"], "outcomes": [a["outcome"] for a in attempts["attempts"]]}
        att = {"expected": sc.expected_attempts, "obtained": got,
               "result": "PASS" if got == sc.expected_attempts else "FAIL"}
        ok &= got == sc.expected_attempts
    return {"scenario": sc.name, "purpose": sc.purpose, "runs_simulated": n, "result": "PASS" if ok else "FAIL",
            "labels": rows, "planted_inside_interval": inside, "energy_attempts": att,
            "leakage": {"cell_failures": leak["cell_failures"], "global_failures": leak["global_failures"]},
            "package_consistency": verdicts["package_consistency"],
            "report_ok": "error" not in report and "error" not in report.get("holm_cell_C", {})
            if sc.name == "original_like" else None}


def main() -> int:
    import gate as gate_mod
    from noisecoin.reproducibility import dump_json

    cfg = rc.load_replication_config()
    tpl = Templates()
    gate_now = gate_mod.evaluate()
    work = Path(tempfile.mkdtemp(prefix="gai007-dryrun-"))
    t0 = time.time()
    try:
        out = []
        for sc in SCENARIOS:
            r = run_scenario(sc, cfg, tpl, work, gate_now)
            print(f"{sc.name}: {r['result']}", flush=True)
            out.append(r)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    n_pass = sum(r["result"] == "PASS" for r in out)
    report = {"date": _dt.date.today().isoformat(), "gate_at_dry_run": gate_now["passed"],
              "replication_config_sha256": rc.file_digest(rc.REPLICATION_CONFIG),
              "original_code_digests_match": all(gate_now["items"][k]["ok"] for k in rc.EXPECTED_DIGESTS),
              "scenarios": len(out), "passed": n_pass,
              "all_pass": n_pass == len(out) and gate_now["passed"],
              "labels_checked": sum(len(r["labels"]) for r in out), "results": out}
    os.makedirs(rc.REPLICATION_ROOT / "dryrun", exist_ok=True)
    dump_json(rc.REPLICATION_ROOT / "dryrun" / "dryrun_report.json", report)
    print(f"dry-run: {n_pass}/{len(out)} scenarios PASS; gate {'passed' if gate_now['passed'] else 'FAILED'}; "
          f"{time.time() - t0:.0f} s")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
