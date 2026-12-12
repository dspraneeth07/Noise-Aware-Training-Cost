"""The replication gate: run before every stage, every energy attempt and every analysis command.

It replaces the original package's `check_frozen` for the replication (that check still runs, on the original
files, as one item below). `evaluate` checks the items below against the digests of the layout it runs in
(repl_common.EXPECTED_DIGESTS); `gate`, which runs before every stage, energy attempt and analysis, adds one more
item, `layout`, that passes only in the public repository (repl_common.layout_refusal). The gate passes only if all
of these hold:

    layout             (gate only) the code runs from the root of the public repository
    src_tree           the tree digest of the noisecoin package (src/noisecoin in the public repository, src/ in the
                       working copy) equals the pre-freeze digest (the package is byte-identical)
    config_yaml        ../config.yaml has its pre-freeze digest
    energy_ledger      the shared energy-ledger module has its pre-freeze digest
    jouleledger_tree   the jouleledger package read by the ledger has its pre-freeze digest
    original_frozen    the package's own check_frozen passes on the original PREREGISTRATION.md and config.yaml
    config_diff        check_config_diff.check finds no violation in config.replication.yaml
    manifest           every replication file has the digest recorded in prefreeze_manifest.json, and no
                       unlisted file exists (results/, dryrun/, caches and the manifest itself excepted)
    torch_build        torch reports the build pinned in decision D3 (2.14.0+cu130)
    cpu_only           no CUDA device is visible (noisecoin.assert_cpu_only)

Every call appends one JSON line to results/logs/gate.jsonl. map_verdicts.py reads that log: a stage whose
records exist without a passing gate entry for it makes the hypotheses that need the stage INVALID EXPERIMENT.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Callable

import yaml

import repl_common as rc
import check_config_diff

PINNED_TORCH = "2.14.0+cu130"
MANIFEST_SKIP_DIRS = frozenset(rc.TREE_EXCLUDE | {"dryrun"})


def manifest_files(root: Path = rc.REPLICATION_ROOT) -> dict[str, str]:
    """{relative path: digest} of every replication file the manifest must cover."""
    return {rel: rc.file_digest(p) for rel, p in rc.tree_files(root, MANIFEST_SKIP_DIRS)
            if rel != rc.MANIFEST.name}


def write_manifest(root: Path = rc.REPLICATION_ROOT) -> dict[str, str]:
    files = manifest_files(root)
    (root / rc.MANIFEST.name).write_text(json.dumps(files, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return files


def check_manifest(root: Path = rc.REPLICATION_ROOT) -> list[str]:
    path = root / rc.MANIFEST.name
    if not path.exists():
        return ["prefreeze_manifest.json is missing"]
    recorded: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    actual = manifest_files(root)
    out = [f"{f}: not in the manifest" for f in sorted(set(actual) - set(recorded))]
    out += [f"{f}: missing" for f in sorted(set(recorded) - set(actual))]
    out += [f"{f}: digest differs" for f in sorted(set(actual) & set(recorded)) if actual[f] != recorded[f]]
    return out


def _torch_build() -> str:
    import torch

    return str(torch.__version__)


def _cpu_only() -> None:
    from noisecoin import assert_cpu_only

    assert_cpu_only()


def _original_frozen() -> None:
    from noisecoin.reproducibility import check_frozen

    check_frozen(rc.EXPERIMENT_ROOT)


def evaluate(expected: dict[str, str] | None = None, root: Path = rc.REPLICATION_ROOT,
             torch_build: Callable[[], str] = _torch_build, cpu_only: Callable[[], None] = _cpu_only,
             original_frozen: Callable[[], None] = _original_frozen) -> dict:
    """Every gate item with its result; `passed` is True only if all pass. Arguments exist for the unit tests."""
    exp = expected or rc.EXPECTED_DIGESTS
    actual = {"src_tree": rc.tree_digest(rc.PACKAGE_TREE), "config_yaml": rc.file_digest(rc.ORIGINAL_CONFIG),
              "energy_ledger": rc.file_digest(rc.ENERGY_LEDGER),
              "jouleledger_tree": rc.tree_digest(rc.JOULELEDGER_DIR)}
    items: dict[str, dict] = {k: {"ok": actual[k] == exp[k], "actual": actual[k], "expected": exp[k]} for k in exp}
    for name, fn in (("original_frozen", original_frozen), ("cpu_only", cpu_only)):
        try:
            fn()
            items[name] = {"ok": True}
        except BaseException as e:  # noqa: BLE001  (check_frozen raises SystemExit)
            items[name] = {"ok": False, "error": str(e)}
    orig = yaml.safe_load(rc.ORIGINAL_CONFIG.read_text(encoding="utf-8"))
    repl = yaml.safe_load((root / rc.REPLICATION_CONFIG.name).read_text(encoding="utf-8"))
    probs = check_config_diff.check(orig, repl)
    items["config_diff"] = {"ok": not probs, "problems": probs,
                            "replication_config_sha256": rc.file_digest(root / rc.REPLICATION_CONFIG.name)}
    mprobs = check_manifest(root)
    items["manifest"] = {"ok": not mprobs, "problems": mprobs}
    tb = torch_build()
    items["torch_build"] = {"ok": tb == PINNED_TORCH, "actual": tb, "expected": PINNED_TORCH}
    return {"passed": all(v["ok"] for v in items.values()), "items": items}


def gate(command: str, log_dir: Path = rc.LOGS, layout: str = rc.LAYOUT, **kw) -> dict:
    """Evaluate the gate, add the layout item, append it to gate.jsonl, and stop the process if it fails."""
    res = evaluate(**kw)
    refusal = rc.layout_refusal(layout)
    res["items"] = {"layout": {"ok": refusal is None, "layout": layout, **({"error": refusal} if refusal else {})},
                    **res["items"]}
    res["passed"] = res["passed"] and refusal is None
    entry = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "command": command, **res}
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "gate.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    if not res["passed"]:
        bad = {k: v for k, v in res["items"].items() if not v["ok"]}
        raise SystemExit(f"replication gate refused '{command}': {json.dumps(bad, indent=1)}")
    return entry


def read_log(log_dir: Path = rc.LOGS) -> list[dict]:
    p = log_dir / "gate.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    res = evaluate()
    print(json.dumps({"layout": rc.LAYOUT, "launch_refusal": rc.layout_refusal(), **res}, indent=1))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
