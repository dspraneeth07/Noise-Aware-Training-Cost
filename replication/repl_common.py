"""Shared paths, hashing and constants for the GAI-007 NoiseCoin replication.

The replication never edits the original study. It imports the unchanged `noisecoin` package from `../src`, reads
the replication configuration `config.replication.yaml` (which differs from `../config.yaml` only in three seed
lists) and writes every output below `replication/results/`. Importing this module sets `NOISECOIN_RESULTS` to that
folder before `noisecoin` is imported, so even a default path inside the package can never point at the original
`results/`.

Two layouts are recognised from the files present, never from a folder name:

    public     the public repository PUBLIC_REPOSITORY_URL, the only place a real stage, energy attempt or analysis
               runs. The repository root is the experiment root: `src/noisecoin`, `src/jouleledger` and
               `shared/energy_ledger.py` sit directly below it. The gate checks PUBLIC_DIGESTS.
    monorepo   the author's working copy, where the experiment folder sits two levels below the repository root,
               `shared/` is at that root and `jouleledger` lives in the instrument study's own `src` folder. The same
               code checks ORIGINAL_DIGESTS there, so the tests and the dry run still verify that copy, but
               `gate.gate` refuses every stage, energy attempt and analysis (`layout_refusal`).

Any other arrangement is `unknown`; paths then resolve as in the public layout and the gate refuses.

Hashing recipe (the preregistration states it in Section 11):
    hashed bytes the file bytes; if the first 8,000 bytes contain no NUL byte the file is text and every CR LF is
                 replaced by LF first (as the original package's own check_frozen does), so digests verify
                 identically on every platform; a file with a NUL byte in its first 8,000 bytes is hashed unchanged
    file digest  SHA-256 of the hashed bytes
    tree digest  SHA-256 over the files below a directory, skipping excluded directory names, sorted by POSIX
                 relative path; for each file: UTF-8 relative path, one zero byte, hashed bytes, one zero byte
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Iterable

REPLICATION_ROOT: Path = Path(__file__).resolve().parent
EXPERIMENT_ROOT: Path = REPLICATION_ROOT.parent
PUBLIC_REPOSITORY_URL: str = "https://github.com/dspraneeth07/Noise-Aware-Training-Cost"
INSTRUMENT_STUDY_DIR: str = "Atlas-AGIL-I-GAI-001-joule-ledger"


def detect_layout(experiment_root: Path) -> str:
    """`public`, `monorepo` or `unknown`, from where `shared/energy_ledger.py` and `jouleledger` are found."""
    root = Path(experiment_root)
    if ((root / "shared" / "energy_ledger.py").is_file() and (root / "src" / "jouleledger").is_dir()
            and (root / "src" / "noisecoin").is_dir()):
        return "public"
    repo = root.parents[1] if len(root.parents) > 1 else root
    if ((repo / "shared" / "energy_ledger.py").is_file()
            and (repo / "experiments" / INSTRUMENT_STUDY_DIR / "src" / "jouleledger").is_dir()):
        return "monorepo"
    return "unknown"


def layout_paths(experiment_root: Path, layout: str) -> dict[str, Path]:
    """The repository root and the four digested items (keys as in the digest tables) for a layout."""
    root = Path(experiment_root)
    if layout == "monorepo":
        repo = root.parents[1]
        return {"repo_root": repo, "src_tree": root / "src", "config_yaml": root / "config.yaml",
                "energy_ledger": repo / "shared" / "energy_ledger.py",
                "jouleledger_tree": repo / "experiments" / INSTRUMENT_STUDY_DIR / "src" / "jouleledger"}
    return {"repo_root": root, "src_tree": root / "src" / "noisecoin", "config_yaml": root / "config.yaml",
            "energy_ledger": root / "shared" / "energy_ledger.py", "jouleledger_tree": root / "src" / "jouleledger"}


LAYOUT: str = detect_layout(EXPERIMENT_ROOT)
_LAYOUT_PATHS: dict[str, Path] = layout_paths(EXPERIMENT_ROOT, LAYOUT)
REPO_ROOT: Path = _LAYOUT_PATHS["repo_root"]
SRC_DIR: Path = EXPERIMENT_ROOT / "src"
PACKAGE_TREE: Path = _LAYOUT_PATHS["src_tree"]
ORIGINAL_CONFIG: Path = EXPERIMENT_ROOT / "config.yaml"
ORIGINAL_RAW: Path = EXPERIMENT_ROOT / "results" / "raw"
REPLICATION_CONFIG: Path = REPLICATION_ROOT / "config.replication.yaml"
RESULTS: Path = REPLICATION_ROOT / "results"
RAW: Path = RESULTS / "raw"
PROCESSED: Path = RESULTS / "processed"
LOGS: Path = RESULTS / "logs"
MANIFEST: Path = REPLICATION_ROOT / "prefreeze_manifest.json"
ENERGY_LEDGER: Path = _LAYOUT_PATHS["energy_ledger"]
JOULELEDGER_DIR: Path = _LAYOUT_PATHS["jouleledger_tree"]

# Pre-freeze digests of the code and configuration the replication runs unchanged, as they stand in the public
# repository, computed 2026-12-12 with the recipe above. `src_tree` is the tree of src/noisecoin, `jouleledger_tree`
# the tree of src/jouleledger, `energy_ledger` the file shared/energy_ledger.py. The gate (gate.py) refuses every
# stage, every energy attempt and the analysis unless the files on disk still have these digests.
PUBLIC_DIGESTS: dict[str, str] = {
    "src_tree": "7e708e9f3e251fa51c93735c355427f1b953c0d40996588d45e02bdb5d19371e",
    "config_yaml": "d53cb4e37b519ddaafaeb61b04b425850899226c29e4568ffb52d7f49226e5dc",
    "energy_ledger": "827456da8ff2c3b67366c5ec341d8700787ffa3776285cf0d9e59d47c5747769",
    "jouleledger_tree": "5cdf37550e3682ab0294c91d490078d96a07ae0682a18c40b7ef115b31c6aa34",
}

# The same four digests of the original study's working copy (the author's monorepo), computed 2026-12-12 with the
# recipe above (`src_tree` is the tree of src/). They are checked only in that layout, where nothing real may run.
ORIGINAL_DIGESTS: dict[str, str] = {
    "src_tree": "35b9e7087dd9cbd526adbc8c5d949175aa32f4c9f9afcf1977b5673ba60eed39",
    "config_yaml": "d53cb4e37b519ddaafaeb61b04b425850899226c29e4568ffb52d7f49226e5dc",
    "energy_ledger": "f73d2b2e6521bc24ef8f9b66101f7ce7e5bd3a2f75af699ac5ccf089780a1827",
    "jouleledger_tree": "6ec09690b15af81459e8dd1267bdde6c2924c0d9608c1841c445059551007bd0",
}

# The expectations and paths of the layout this code runs in.
EXPECTED_DIGESTS: dict[str, str] = ORIGINAL_DIGESTS if LAYOUT == "monorepo" else PUBLIC_DIGESTS
DIGEST_PATHS: dict[str, Path] = {k: _LAYOUT_PATHS[k] for k in EXPECTED_DIGESTS}


def layout_refusal(layout: str = LAYOUT) -> str | None:
    """None in the public repository; otherwise the reason every stage, energy attempt and analysis is refused."""
    if layout == "public":
        return None
    return (f"layout '{layout}': run from the public repository {PUBLIC_REPOSITORY_URL} "
            "(a stage, energy attempt or analysis runs only from its root)")


# Directory names never hashed: interpreter caches, the temporary smoke folder and the run outputs.
TREE_EXCLUDE: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", "_smoke", "results"})

# The three configuration keys the replication may change (D1), and their registered values.
ALLOWED_CONFIG_CHANGES: dict[tuple[str, ...], list[int]] = {
    ("seeds", "confirmatory"): list(range(200, 210)),
    ("seeds", "replication"): list(range(300, 310)),
    ("energy", "seeds"): list(range(200, 205)),
}

os.environ["NOISECOIN_RESULTS"] = str(RESULTS)
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


TEXT_SNIFF_BYTES: int = 8000


def normalized_bytes(path: Path) -> bytes:
    """The bytes that are hashed: CR LF replaced by LF in a text file (no NUL in the first 8,000 bytes)."""
    data = Path(path).read_bytes()
    if b"\0" in data[:TEXT_SNIFF_BYTES]:
        return data
    return data.replace(b"\r\n", b"\n")


def file_digest(path: Path) -> str:
    """SHA-256 of the normalised bytes of one file."""
    return hashlib.sha256(normalized_bytes(path)).hexdigest()


def tree_files(root: Path, exclude: Iterable[str] = ("__pycache__",)) -> list[tuple[str, Path]]:
    """(POSIX relative path, absolute path) of every file below `root`, skipping excluded directory names, sorted."""
    ex = set(exclude)
    out = []
    for p in Path(root).rglob("*"):
        rel = p.relative_to(root)
        if p.is_file() and not any(part in ex for part in rel.parts[:-1]):
            out.append((rel.as_posix(), p))
    return sorted(out)


def tree_digest(root: Path, exclude: Iterable[str] = ("__pycache__",)) -> str:
    """SHA-256 over sorted relative paths and normalised bytes (recipe in the module docstring)."""
    h = hashlib.sha256()
    for rel, p in tree_files(root, exclude):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(normalized_bytes(p))
        h.update(b"\0")
    return h.hexdigest()


def load_replication_config(path: Path = REPLICATION_CONFIG) -> dict:
    """The replication configuration, validated by the package's own `load_config`."""
    from noisecoin.reproducibility import load_config

    return load_config(path)
