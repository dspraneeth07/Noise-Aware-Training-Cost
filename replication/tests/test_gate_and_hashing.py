"""Hashing recipe, the pre-freeze digests of the original code, and the gate."""
import hashlib
import shutil

import pytest

import gate
import repl_common as rc


def _reference_tree(root, exclude):
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*")
                   if p.is_file() and not set(p.relative_to(root).parts[:-1]) & set(exclude))
    h = hashlib.sha256()
    for rel, p in files:
        data = p.read_bytes()
        if b"\0" not in data[:8000]:
            data = data.replace(b"\r\n", b"\n")
        h.update(rel.encode() + b"\0" + data + b"\0")
    return h.hexdigest()


def test_tree_digest_recipe(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b" / "c.txt").write_bytes(b"\x00\x01")
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"junk")
    d = rc.tree_digest(tmp_path)
    assert d == _reference_tree(tmp_path, ["__pycache__"])
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"other junk")
    assert rc.tree_digest(tmp_path) == d
    (tmp_path / "b" / "c.txt").write_bytes(b"\x00\x02")
    assert rc.tree_digest(tmp_path) != d


def _write_small_tree(root, eol):
    """A small tree: two text files with line ending `eol` and one binary file containing CR LF bytes."""
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_bytes(eol.join([b"x = 1", b"y = 2", b""]))
    (root / "notes.txt").write_bytes(eol.join([b"line one", b"line two", b"", b"end", b""]))
    (root / "pkg" / "blob.bin").write_bytes(b"\x00\x01\r\n\x02\r\n")


@pytest.mark.parametrize("helper", ["tree", "file"])
def test_digests_ignore_line_endings_but_not_binary_bytes(tmp_path, helper):
    roots = {}
    for name, eol in (("as_is", b"\n"), ("crlf", b"\r\n"), ("lf", b"\n")):
        roots[name] = tmp_path / name
        _write_small_tree(roots[name], eol)
    # "as is" mixes endings: one text file keeps CR LF, the other LF
    (roots["as_is"] / "notes.txt").write_bytes(b"line one\r\nline two\n\r\nend\n")
    if helper == "tree":
        digests = {k: rc.tree_digest(r) for k, r in roots.items()}
    else:
        digests = {k: rc.file_digest(r / "notes.txt") + rc.file_digest(r / "pkg" / "a.py") for k, r in roots.items()}
    assert digests["as_is"] == digests["crlf"] == digests["lf"]
    blob = roots["crlf"] / "pkg" / "blob.bin"
    assert rc.normalized_bytes(blob) == b"\x00\x01\r\n\x02\r\n"
    assert rc.file_digest(blob) == hashlib.sha256(b"\x00\x01\r\n\x02\r\n").hexdigest()
    assert rc.file_digest(roots["crlf"] / "pkg" / "a.py") == hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()


def test_manifest_ignores_line_endings(tmp_path):
    root = tmp_path / "replication"
    root.mkdir()
    (root / "x.py").write_bytes(b"a = 1\nb = 2\n")
    gate.write_manifest(root)
    (root / "x.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert gate.check_manifest(root) == []


def test_original_code_is_byte_identical_to_prefreeze():
    assert rc.LAYOUT in ("public", "monorepo")
    assert rc.EXPECTED_DIGESTS is (rc.PUBLIC_DIGESTS if rc.LAYOUT == "public" else rc.ORIGINAL_DIGESTS)
    assert rc.tree_digest(rc.PACKAGE_TREE) == rc.EXPECTED_DIGESTS["src_tree"]
    assert rc.file_digest(rc.ORIGINAL_CONFIG) == rc.EXPECTED_DIGESTS["config_yaml"]
    assert rc.file_digest(rc.ENERGY_LEDGER) == rc.EXPECTED_DIGESTS["energy_ledger"]
    assert rc.tree_digest(rc.JOULELEDGER_DIR) == rc.EXPECTED_DIGESTS["jouleledger_tree"]
    assert set(rc.DIGEST_PATHS) == set(rc.PUBLIC_DIGESTS) == set(rc.ORIGINAL_DIGESTS)
    # the configuration is the same file in both layouts
    assert rc.PUBLIC_DIGESTS["config_yaml"] == rc.ORIGINAL_DIGESTS["config_yaml"]


def _public_tree(root):
    (root / "shared").mkdir(parents=True)
    (root / "shared" / "energy_ledger.py").write_text("", encoding="utf-8")
    for pkg in ("noisecoin", "jouleledger"):
        (root / "src" / pkg).mkdir(parents=True)
    return root


def test_layout_detection(tmp_path):
    pub = _public_tree(tmp_path / "pub")
    assert rc.detect_layout(pub) == "public"
    paths = rc.layout_paths(pub, "public")
    assert paths["src_tree"] == pub / "src" / "noisecoin" and paths["jouleledger_tree"] == pub / "src" / "jouleledger"
    assert paths["energy_ledger"] == pub / "shared" / "energy_ledger.py" and paths["repo_root"] == pub
    repo = tmp_path / "mono"
    exp = repo / "experiments" / "study"
    (exp / "src" / "noisecoin").mkdir(parents=True)
    (repo / "shared").mkdir()
    (repo / "shared" / "energy_ledger.py").write_text("", encoding="utf-8")
    (repo / "experiments" / rc.INSTRUMENT_STUDY_DIR / "src" / "jouleledger").mkdir(parents=True)
    assert rc.detect_layout(exp) == "monorepo"
    paths = rc.layout_paths(exp, "monorepo")
    assert paths["src_tree"] == exp / "src" and paths["repo_root"] == repo
    assert paths["jouleledger_tree"] == repo / "experiments" / rc.INSTRUMENT_STUDY_DIR / "src" / "jouleledger"
    bare = tmp_path / "a" / "b" / "bare"
    bare.mkdir(parents=True)
    assert rc.detect_layout(bare) == "unknown"


def test_layout_refusal_names_the_public_repository():
    assert rc.layout_refusal("public") is None
    for layout in ("monorepo", "unknown"):
        msg = rc.layout_refusal(layout)
        assert "run from the public repository https://github.com/dspraneeth07/Noise-Aware-Training-Cost" in msg


def test_manifest_detects_changes(tmp_path):
    root = tmp_path / "replication"
    root.mkdir()
    (root / "x.py").write_text("a = 1\n", encoding="utf-8")
    (root / "dryrun").mkdir()
    (root / "dryrun" / "r.json").write_text("{}", encoding="utf-8")
    gate.write_manifest(root)
    assert gate.check_manifest(root) == []
    (root / "dryrun" / "r.json").write_text("{1}", encoding="utf-8")
    assert gate.check_manifest(root) == []          # the dry-run report is not code
    (root / "x.py").write_text("a = 2\n", encoding="utf-8")
    assert gate.check_manifest(root) == ["x.py: digest differs"]
    (root / "y.py").write_text("", encoding="utf-8")
    assert "y.py: not in the manifest" in gate.check_manifest(root)


def test_gate_refuses_wrong_digest_wrong_build_and_logs(tmp_path):
    bad = dict(rc.EXPECTED_DIGESTS, src_tree="0" * 64)
    res = gate.evaluate(expected=bad, torch_build=lambda: "2.14.0+cpu")
    assert not res["passed"] and not res["items"]["src_tree"]["ok"] and not res["items"]["torch_build"]["ok"]
    try:
        gate.gate("run confirmatory", log_dir=tmp_path, expected=bad)
        raised = False
    except SystemExit:
        raised = True
    assert raised and gate.read_log(tmp_path)[0]["passed"] is False


def test_gate_refuses_outside_the_public_repository(tmp_path):
    for layout in ("monorepo", "unknown"):
        with pytest.raises(SystemExit, match="run from the public repository"):
            gate.gate("run confirmatory", log_dir=tmp_path, layout=layout)
    log = gate.read_log(tmp_path)
    assert len(log) == 2 and all(e["passed"] is False and e["items"]["layout"]["ok"] is False for e in log)


def test_real_gate_passes(tmp_path):
    res = gate.evaluate()
    assert res["passed"], {k: v for k, v in res["items"].items() if not v["ok"]}
    if rc.LAYOUT == "public":
        entry = gate.gate("check", log_dir=tmp_path)
        assert entry["passed"] and entry["items"]["layout"] == {"ok": True, "layout": "public"}
    else:
        with pytest.raises(SystemExit, match="run from the public repository"):
            gate.gate("check", log_dir=tmp_path)
