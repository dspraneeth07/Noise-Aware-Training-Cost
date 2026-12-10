"""Command line. Run from the experiment folder with PYTHONPATH=src.

    python -m noisecoin.cli inspect-energy             what energy can be measured on this machine
    python -m noisecoin.cli pilot                      the pilot (seed 500; before the freeze)
    python -m noisecoin.cli run --stage confirmatory   a preregistered stage (refuses to start unless frozen)
    python -m noisecoin.cli energy                     the measured energy session (quiet machine, no browser)
    python -m noisecoin.cli analyze                    results/processed/analysis.json
    python -m noisecoin.cli unseal                     the sealed test evaluation (after analyze)
    python -m noisecoin.cli report                     metrics.json, paper/numbers.tex, figures/
    python -m noisecoin.cli smoke                      the whole pipeline at toy size, in a temporary folder
"""
from __future__ import annotations

import argparse
import json

from ._paths import EXPERIMENT_ROOT, RAW, RESULTS
from .reproducibility import check_frozen, environment, load_config


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="noisecoin")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect-energy")
    sub.add_parser("pilot")
    r = sub.add_parser("run")
    r.add_argument("--stage", required=True, choices=["confirmatory", "replication", "separation"])
    r.add_argument("--cells", default=None)
    r.add_argument("--workers", type=int, default=None)
    for name in ("energy", "analyze", "unseal", "report", "smoke"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "inspect-energy":
        from .resource_accounting import inspect_energy

        print(json.dumps(inspect_energy(), indent=1, default=str))
    elif a.cmd == "pilot":
        from .experiment_runner import execute

        execute(cfg, "pilot")
    elif a.cmd == "run":
        from .experiment_runner import execute

        check_frozen()
        failed = execute(cfg, a.stage, a.cells.split(",") if a.cells else None, a.workers)
        print(f"{a.stage}: {len(failed)} failed", failed)
    elif a.cmd == "energy":
        from .resource_accounting import run_energy_session

        check_frozen()
        run_energy_session(cfg, RAW)
    elif a.cmd == "analyze":
        from .analysis import run_analysis

        res = run_analysis(cfg)
        print(json.dumps({c: {h: v["outcome"] for h, v in d["hypotheses"].items()} for c, d in res["cells"].items()},
                         indent=1))
        print("verdict (H7 on the primary cell):", res["verdict"])
    elif a.cmd == "unseal":
        from .analysis import unseal

        print(json.dumps(unseal(cfg), indent=1))
    elif a.cmd == "report":
        from .reporting import write_all

        write_all(cfg, RESULTS, EXPERIMENT_ROOT)
        print("wrote metrics.json, paper/numbers.tex and figures/")
    elif a.cmd == "smoke":
        from .smoke import smoke

        print(json.dumps(smoke(cfg), indent=1, default=str))
    _ = environment


if __name__ == "__main__":
    main()
