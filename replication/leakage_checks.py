"""Leakage checks of the replication (preregistration Section 7.3), run after the runs and before the verdicts.

    (i)   initial weights: within every stage, cell and seed, every arm records the same init_checksum
    (ii)  sealed test sets: results/processed/sealed_test.json, if it exists, was written after analysis.json, and
          the gate log shows 'unseal' only after 'analyze'
    (iii) V1-only selection: for every cell in analysis.json, the deployment policy's chosen arm at each noise level
          equals the arm with the highest mean V1 accuracy recomputed from the run records. APTC's V1-only choice
          is fixed by the unchanged package code, which the gate's src digest confirms.

Output: results/processed/leakage_checks.json with `cell_failures` ({cell: [reasons]}) and `global_failures`.

    python replication/leakage_checks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import repl_common as rc


def init_checksum_failures(runs: dict) -> dict[str, list[str]]:
    """{cell: [reason]} where two arms of one stage, cell and seed start from different weights."""
    seen: dict[tuple[str, str, int], set[str]] = {}
    for r in runs.values():
        seen.setdefault((r["stage"], r["cell"], int(r["seed"])), set()).add(r["init_checksum"])
    out: dict[str, list[str]] = {}
    for (stage, cell, seed), sums in sorted(seen.items()):
        if len(sums) > 1:
            out.setdefault(cell, []).append(f"init checksums differ across arms: stage {stage}, seed {seed}")
    return out


def sealed_order_failures(processed: Path, gate_log: list[dict]) -> list[str]:
    out = []
    sealed, analysis = processed / "sealed_test.json", processed / "analysis.json"
    if sealed.exists():
        if not analysis.exists() or sealed.stat().st_mtime < analysis.stat().st_mtime:
            out.append("sealed_test.json was written before analysis.json")
    cmds = [e["command"] for e in gate_log if e.get("passed")]
    if "unseal" in cmds and ("analyze" not in cmds or cmds.index("unseal") < cmds.index("analyze")):
        out.append("'unseal' ran before 'analyze'")
    return out


def policy_failures(runs: dict, cfg: dict, analysis: dict) -> dict[str, list[str]]:
    """Chosen arms of the deployment policy must be the V1 argmax recomputed from the records."""
    from noisecoin.analysis import _stack, tables, train_arms

    out: dict[str, list[str]] = {}
    seeds = [int(s) for s in cfg["seeds"]["confirmatory"]]
    for cell, c in analysis.get("cells", {}).items():
        tab = tables(runs, cfg, cell, "confirmatory")
        v1 = np.stack([_stack(tab, a, seeds, "gauss_combined", "v1") for a in train_arms(cfg)], 1)
        best = np.argmax(np.nanmean(v1, 0), axis=0).tolist()
        if best != c["crossover"]["point"]["chosen_arm"]:
            out.setdefault(cell, []).append("deployment policy did not select on V1")
    return out


def run(results: Path = rc.RESULTS, cfg: dict | None = None, raw: Path | None = None) -> dict:
    from noisecoin.experiment_runner import load_runs
    from noisecoin.reproducibility import dump_json

    import gate as gate_mod

    cfg = cfg or rc.load_replication_config()
    raw, processed = (raw or results / "raw"), results / "processed"
    runs = {}
    for stage in ("confirmatory", "replication", "separation"):
        runs.update(load_runs(raw / stage))
    analysis = json.loads((processed / "analysis.json").read_text(encoding="utf-8"))
    cells = init_checksum_failures(runs)
    for cell, reasons in policy_failures({k: v for k, v in runs.items() if v["stage"] == "confirmatory"}, cfg,
                                         analysis).items():
        cells.setdefault(cell, []).extend(reasons)
    out = {"cell_failures": cells,
           "global_failures": sealed_order_failures(processed, gate_mod.read_log(results / "logs")),
           "n_runs_checked": len(runs)}
    dump_json(processed / "leakage_checks.json", out)
    return out


def main() -> int:
    out = run()
    print(json.dumps(out, indent=1))
    return 0 if not out["cell_failures"] and not out["global_failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
