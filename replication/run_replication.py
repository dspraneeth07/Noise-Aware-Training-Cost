"""Command line of the GAI-007 replication. Run from the root of the public repository
(repl_common.PUBLIC_REPOSITORY_URL); in any other layout the gate refuses every command that runs or analyses:

    python replication/run_replication.py check                        the gate, without running anything
    python replication/run_replication.py run --stage confirmatory     a stage (also: replication, separation)
    python replication/run_replication.py energy                       the energy session, retry rule D5
    python replication/run_replication.py analyze                      analysis.json, leakage checks,
                                                                       six-label verdicts, replication report
    python replication/run_replication.py unseal                       sealed test sets (after analyze)
    python replication/run_replication.py smoke                        the package smoke run on config.small.yaml,
                                                                       in replication/_smoke/ (deleted afterwards)

Every command except `check` and `smoke` passes the gate (gate.py) first and logs it; `check` reports the gate
items and whether this layout may launch. Every output goes below
replication/results/; the package code in ../src is imported unchanged and the original results/ is never written.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

import repl_common as rc  # sets NOISECOIN_RESULTS before noisecoin is imported
import gate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="run_replication")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--stage", required=True, choices=["confirmatory", "replication", "separation"])
    r.add_argument("--workers", type=int, default=None)
    for name in ("energy", "analyze", "unseal", "smoke"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    if a.cmd == "check":
        res = gate.evaluate()
        print(json.dumps({"layout": rc.LAYOUT, "launch_refusal": rc.layout_refusal(), **res}, indent=1))
        return 0 if res["passed"] else 1
    cfg = rc.load_replication_config()
    if a.cmd == "run":
        from noisecoin.experiment_runner import execute

        gate.gate(f"run {a.stage}")
        failed = execute(cfg, a.stage, None, a.workers, raw=rc.RAW)
        print(f"{a.stage}: {len(failed)} failed", failed)
    elif a.cmd == "energy":
        import energy_attempts

        print(json.dumps(energy_attempts.run(cfg), indent=1, default=str))
    elif a.cmd == "analyze":
        from noisecoin.analysis import run_analysis

        import leakage_checks
        import map_verdicts
        import replication_report

        g = gate.gate("analyze")
        run_analysis(cfg, raw=rc.RAW, results=rc.RESULTS)
        leakage_checks.run(rc.RESULTS, cfg)
        out = map_verdicts.run(rc.RESULTS, cfg, {"passed": g["passed"]})
        replication_report.run(rc.RESULTS, cfg)
        print(json.dumps({c: {h: v["label"] for h, v in d.items()} for c, d in out["cells"].items()}, indent=1))
        print("H7 on the primary cell:", out["verdict_H7_primary_cell"])
    elif a.cmd == "unseal":
        from noisecoin.analysis import unseal

        gate.gate("unseal")
        print(json.dumps(unseal(cfg, raw=rc.RAW, results=rc.RESULTS), indent=1))
    elif a.cmd == "smoke":
        from noisecoin.reproducibility import load_config
        from noisecoin.smoke import smoke

        out = rc.REPLICATION_ROOT / "_smoke"
        out.mkdir(parents=True, exist_ok=True)
        try:
            print(json.dumps(smoke(load_config(rc.EXPERIMENT_ROOT / "config.small.yaml"), out), indent=1, default=str))
        finally:
            shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
