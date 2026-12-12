"""Configuration-difference guard for the replication (decisions D1 and D2).

The replication configuration may differ from the original `config.yaml` in exactly three keys:
`seeds.confirmatory`, `seeds.replication` and `energy.seeds`, and each must hold its registered value. Every other
key, at every depth, must be equal after YAML parsing (comments are not part of the configuration). The registered
seed lists must also be disjoint from every seed list of the original study.

    python replication/check_config_diff.py      prints the differing keys, the digests, and exits 1 on a violation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

import repl_common as rc


def diff_keys(a: Any, b: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Key paths at which two parsed YAML documents differ. A path is reported at the deepest mapping level."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[tuple[str, ...]] = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(prefix + (str(k),))
            else:
                out += diff_keys(a[k], b[k], prefix + (str(k),))
        return out
    return [] if a == b and type(a) is type(b) else [prefix]


def _get(d: dict, path: tuple[str, ...]) -> Any:
    for k in path:
        d = d[k]
    return d


def original_seed_lists(orig: dict) -> list[int]:
    """Every seed the original study used: all `seeds` lists and the energy seeds."""
    seeds = [int(s) for v in orig["seeds"].values() for s in v]
    return seeds + [int(s) for s in orig["energy"]["seeds"]]


def check(orig: dict, repl: dict) -> list[str]:
    """Violations of the guard (empty list: the replication configuration is admissible)."""
    problems = []
    changed = set(diff_keys(orig, repl))
    allowed = set(rc.ALLOWED_CONFIG_CHANGES)
    for p in sorted(changed - allowed):
        problems.append(f"key {'.'.join(p)} differs from the original configuration")
    for p in sorted(allowed - changed):
        problems.append(f"key {'.'.join(p)} was not changed (fresh seeds are required)")
    for p, registered in rc.ALLOWED_CONFIG_CHANGES.items():
        try:
            value = [int(s) for s in _get(repl, p)]
        except (KeyError, TypeError):
            problems.append(f"key {'.'.join(p)} missing")
            continue
        if value != registered:
            problems.append(f"key {'.'.join(p)} is {value}, registered {registered}")
    used = set(original_seed_lists(orig))
    fresh = set(rc.ALLOWED_CONFIG_CHANGES[("seeds", "confirmatory")]) | set(
        rc.ALLOWED_CONFIG_CHANGES[("seeds", "replication")])
    if used & fresh:
        problems.append(f"replication seeds reuse original seeds {sorted(used & fresh)}")
    if not set(rc.ALLOWED_CONFIG_CHANGES[("energy", "seeds")]) <= set(rc.ALLOWED_CONFIG_CHANGES[("seeds", "confirmatory")]):
        problems.append("energy seeds must be confirmatory seeds, as in the original design")
    return problems


def run(original: Path = rc.ORIGINAL_CONFIG, replication: Path = rc.REPLICATION_CONFIG) -> dict:
    orig = yaml.safe_load(Path(original).read_text(encoding="utf-8"))
    repl = yaml.safe_load(Path(replication).read_text(encoding="utf-8"))
    return {"changed_keys": [".".join(p) for p in diff_keys(orig, repl)], "problems": check(orig, repl),
            "original_config_sha256": rc.file_digest(Path(original)),
            "replication_config_sha256": rc.file_digest(Path(replication)),
            "layout": rc.LAYOUT, "src_tree_sha256": rc.tree_digest(rc.PACKAGE_TREE),
            "src_tree_matches_prefreeze": rc.tree_digest(rc.PACKAGE_TREE) == rc.EXPECTED_DIGESTS["src_tree"]}


def main() -> int:
    res = run()
    print(json.dumps(res, indent=1))
    return 0 if not res["problems"] and res["src_tree_matches_prefreeze"] else 1


if __name__ == "__main__":
    sys.exit(main())
