"""The energy retry rule (decision D5): attempt cap, refusal classes, first valid attempt counts, resumption."""
import json

import pytest

import energy_attempts as ea
from energy_attempts import INTERRUPTED, REFUSED, VALID


def h(k, outcome):
    return {"attempt": k, "outcome": outcome}


@pytest.mark.parametrize("history,action", [
    ([], ("new", 1)),
    ([h(1, VALID)], ("stop_valid", 1)),
    ([h(1, REFUSED)], ("new", 2)),
    ([h(1, REFUSED), h(2, VALID)], ("stop_valid", 2)),
    ([h(1, REFUSED), h(2, REFUSED)], ("new", 3)),
    ([h(1, REFUSED), h(2, REFUSED), h(3, REFUSED)], ("stop_cap", None)),
    ([h(1, INTERRUPTED)], ("resume", 1)),
    ([h(1, REFUSED), h(2, INTERRUPTED)], ("resume", 2)),
])
def test_next_action_truth_table(history, action):
    assert ea.next_action(history) == action


def test_classify():
    assert ea.classify({"valid": True}, None) == (VALID, "")
    assert ea.classify({"valid": False, "reasons": ["no valid physical sensor", "x"]}, None)[0] == REFUSED
    assert ea.classify({"valid": False, "reasons": ["valid block fraction 0.60 below 0.8"]}, None)[0] == REFUSED
    assert ea.classify(None, RuntimeError("the machine did not become quiet")) == (REFUSED,
                                                                                    "quiet-machine wait timed out")
    assert ea.classify(None, KeyboardInterrupt())[0] == INTERRUPTED
    assert ea.classify(None, MemoryError("x"))[0] == INTERRUPTED


class FakeSession:
    """Writes session.json and one block like the package; outcomes are taken from a list."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def __call__(self, cfg, raw):
        self.calls += 1
        o = self.outcomes.pop(0)
        e = raw / "energy"
        if o == "quiet":
            raise RuntimeError(ea.QUIET_TIMEOUT_MESSAGE)
        if o == "crash":
            (e / "block0.json").write_text("{}", encoding="utf-8")
            (e / "block0.done").write_text("done", encoding="utf-8")
            raise KeyboardInterrupt
        s = {"valid": o == "valid", "reasons": [] if o == "valid" else
             (["no valid physical sensor"] if o == "sensor" else ["valid block fraction 0.40 below 0.8"])}
        (e / "block0.json").write_text("{}", encoding="utf-8")
        (e / "session.json").write_text(json.dumps(s), encoding="utf-8")
        print("simulated session", o)
        return s


def _run(tmp_path, fake, gates):
    return ea.run_attempts({}, tmp_path / "raw", tmp_path / "logs", fake, lambda c: gates.append(c),
                           env_fn=lambda k: {"attempt": k})


def test_first_valid_attempt_counts(tmp_path):
    gates, fake = [], FakeSession(["valid", "valid"])
    out = _run(tmp_path, fake, gates)
    assert out["counting_attempt"] == 1 and fake.calls == 1 and gates == ["energy attempt 1"]
    assert (tmp_path / "raw" / "energy" / "session.json").exists()
    assert "simulated session valid" in (tmp_path / "logs" / "energy_attempt1.log").read_text(encoding="utf-8")


def test_retry_after_refusal_archives_files(tmp_path):
    gates, fake = [], FakeSession(["sensor", "valid"])
    out = _run(tmp_path, fake, gates)
    e = tmp_path / "raw" / "energy"
    assert out["counting_attempt"] == 2 and gates == ["energy attempt 1", "energy attempt 2"]
    assert (e / "attempt1" / "session.json").exists() and (e / "attempt1" / "block0.json").exists()
    assert json.loads((e / "session.json").read_text())["valid"] is True
    assert (e / "environment_attempt1.json").exists() and (e / "environment_attempt2.json").exists()


def test_cap_of_three_attempts(tmp_path):
    gates, fake = [], FakeSession(["quiet", "sensor", "blocks", "valid"])
    out = _run(tmp_path, fake, gates)
    assert fake.calls == 3 and out["counting_attempt"] is None
    assert [a["outcome"] for a in out["attempts"]] == [REFUSED] * 3
    assert not (tmp_path / "raw" / "energy" / "session.json").exists()
    rec = json.loads((tmp_path / "raw" / "energy" / "energy_attempts.json").read_text())
    assert rec["counting_attempt"] is None and len(rec["attempts"]) == 3
    # a further call starts nothing
    again = _run(tmp_path, FakeSession(["valid"]), gates)
    assert len(again["attempts"]) == 3


def test_interruption_resumes_the_same_attempt(tmp_path):
    gates, fake = [], FakeSession(["crash"])
    out = _run(tmp_path, fake, gates)
    assert out["attempts"][-1]["outcome"] == INTERRUPTED
    assert (tmp_path / "raw" / "energy" / "block0.done").exists()  # kept: the package resumes after it
    out = _run(tmp_path, FakeSession(["valid"]), gates)
    assert [a["attempt"] for a in out["attempts"]] == [1] and out["counting_attempt"] == 1
    assert gates == ["energy attempt 1", "energy attempt 1"]
