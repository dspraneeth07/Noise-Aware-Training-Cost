"""The replication analysis chain on the ORIGINAL study's records (read only; outputs go to a temporary folder).

Reference values: the original analysis.json and the original verdicts in metadata.yaml. The recomputation must
reproduce analysis.json exactly at the package's levels, and the six-label verdicts must collapse to the original
labels (SUPPORTED/EQUIVALENT -> SUPPORTED for H7 and S2, REFUTED/EQUIVALENT -> REFUTED for S1, S3 and S7,
NOT IDENTIFIABLE -> MEASUREMENT-LIMITED for S5).
"""
import json

import pytest
import yaml

import leakage_checks
import map_verdicts as mv
import repl_common as rc

ORIG_PROCESSED = rc.EXPERIMENT_ROOT / "results" / "processed" / "analysis.json"
SHORT = {"A_moons": "A_moons", "A_mixture": "A_mixture", "B_mnist": "B", "C_cifar10": "C"}


@pytest.fixture(scope="module")
def mapped(tmp_path_factory, orig_cfg):
    from noisecoin.analysis import run_analysis

    out = tmp_path_factory.mktemp("orig")
    res = run_analysis(orig_cfg, raw=rc.ORIGINAL_RAW, results=out)
    (out / "logs").mkdir()
    (out / "logs" / "gate.jsonl").write_text("\n".join(json.dumps({"command": c, "passed": True}) for c in (
        "run confirmatory", "run replication", "run separation", "energy attempt 2", "analyze")) + "\n")
    leak = leakage_checks.run(out, orig_cfg, raw=rc.ORIGINAL_RAW)
    return res, leak, mv.map_all(orig_cfg, out, {"passed": True}, raw=rc.ORIGINAL_RAW)


def test_reanalysis_reproduces_original_analysis(mapped):
    res, _, _ = mapped
    assert json.loads(json.dumps(res, default=float)) == json.loads(ORIG_PROCESSED.read_text(encoding="utf-8"))


def test_original_passes_leakage_checks(mapped):
    _, leak, _ = mapped
    assert leak["cell_failures"] == {} and leak["global_failures"] == [] and leak["n_runs_checked"] == 1060


def test_recomputation_matches_package_exactly(mapped):
    _, _, out = mapped
    assert out["package_consistency"] == {c: [] for c in SHORT}


def test_six_labels_collapse_to_original_verdicts(mapped):
    _, _, out = mapped
    meta = yaml.safe_load((rc.EXPERIMENT_ROOT / "metadata.yaml").read_text(encoding="utf-8"))
    meta = meta.get("record", meta)  # the public repository keeps the original record under `record`
    original = next(s for s in meta["sessions"] if s["session"] == "confirmatory")["hypothesis_verdicts"]
    thr = {mv.SUP: "SUPPORTED", mv.EQV: "SUPPORTED", mv.REF: "REFUTED", mv.INC: "INCONCLUSIVE"}
    sup = {mv.SUP: "SUPPORTED", mv.EQV: "REFUTED", mv.REF: "REFUTED", mv.INC: "INCONCLUSIVE"}
    ident = {mv.SUP: "SUPPORTED", mv.REF: "REFUTED", mv.INC: "INCONCLUSIVE"}
    for cell, short in SHORT.items():
        v = out["cells"][cell]
        assert thr[v["H7"]["label"]] == original["H7"][short]
        assert thr[v["S2"]["label"]] == original["S2"][short]
        for h in ("S1", "S3", "S7"):
            assert sup[v[h]["label"]] == original[h][short], (cell, h)
        for h in ("S4", "S6"):
            assert ident[v[h]["label"]] == original[h][short], (cell, h)
    assert out["verdict_H7_primary_cell"] == mv.REF
    # S5 on the Level A cells was never measured: not identifiable by design
    assert out["cells"]["A_moons"]["S5"]["label"] == mv.NID and out["cells"]["A_mixture"]["S5"]["label"] == mv.NID
    assert out["cells"]["C_cifar10"]["S5"]["label"] == mv.SUP and out["cells"]["B_mnist"]["S5"]["label"] == mv.SUP


def test_registered_levels_used(mapped):
    _, _, out = mapped
    c = out["cells"]["C_cifar10"]
    assert c["H7"]["level"] == 0.95
    assert all(c[h]["level"] == 0.9875 for h in ("S1", "S2", "S4", "S5", "S6", "S7"))
