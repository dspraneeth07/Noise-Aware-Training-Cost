"""The configuration-difference guard (decisions D1 and D2)."""
import copy

import yaml

import check_config_diff as cd
import repl_common as rc


def _load():
    return (yaml.safe_load(rc.ORIGINAL_CONFIG.read_text(encoding="utf-8")),
            yaml.safe_load(rc.REPLICATION_CONFIG.read_text(encoding="utf-8")))


def test_registered_replication_config_passes():
    orig, repl = _load()
    assert cd.check(orig, repl) == []
    assert sorted(".".join(p) for p in cd.diff_keys(orig, repl)) == ["energy.seeds", "seeds.confirmatory",
                                                                   "seeds.replication"]


def test_any_other_change_is_refused():
    orig, repl = _load()
    for path, value in ((("bootstrap",), 2000), (("analysis", "h7_margin_pp"), 0.5),
                        (("cells", "C_cifar10", "train", "steps"), 3999), (("energy", "max_block_reference_cv"), 0.2),
                        (("arms", "comb_0.1", "sigma"), 0.11)):
        bad = copy.deepcopy(repl)
        d = bad
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
        probs = cd.check(orig, bad)
        assert any(".".join(path) in p for p in probs), path


def test_unregistered_or_missing_seed_change_is_refused():
    orig, repl = _load()
    bad = copy.deepcopy(repl)
    bad["seeds"]["confirmatory"] = list(range(210, 220))
    assert any("registered" in p for p in cd.check(orig, bad))
    bad = copy.deepcopy(repl)
    bad["energy"]["seeds"] = orig["energy"]["seeds"]
    assert any("energy.seeds was not changed" in p for p in cd.check(orig, bad))
    bad = copy.deepcopy(repl)
    del bad["seeds"]["replication"]
    assert cd.check(orig, bad)


def test_diff_keys_types_and_nesting():
    assert cd.diff_keys({"a": {"b": 1}}, {"a": {"b": 1}}) == []
    assert cd.diff_keys({"a": {"b": 1}}, {"a": {"b": 1.0}}) == [("a", "b")]
    assert cd.diff_keys({"a": 1}, {"a": 1, "c": 2}) == [("c",)]


def test_fresh_seeds_disjoint_from_original():
    orig, _ = _load()
    used = set(cd.original_seed_lists(orig))
    for p, seeds in rc.ALLOWED_CONFIG_CHANGES.items():
        assert not used & set(seeds), p
