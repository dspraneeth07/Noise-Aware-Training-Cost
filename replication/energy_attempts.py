"""The measured energy session with the registered retry rule (decisions D5 and D6).

Rule (D5). At most 3 session attempts. A new attempt is allowed only if the previous one was refused by a validity
gate: the quiet-machine wait timed out (the package raises "the machine did not become quiet"), the sensor failed
the instrument check (session.json: "no valid physical sensor"), or fewer than 80% of blocks passed their gates
(session.json: "valid block fraction ... below ..."). The first valid attempt counts and no attempt follows it.
An attempt stopped by anything else (a crash, a power cut, Ctrl-C) is "interrupted": it is not a gate refusal, so
it does not open a new attempt; the next call resumes the same attempt, and the package skips the blocks that
already have a .done file, as in the original study.

Record (D6). Before attempt k the script writes results/raw/energy/environment_attempt<k>.json with the active
Windows power scheme (`powercfg /getactivescheme`), the mains-power state (`psutil.sensors_battery()`), the process
CPU affinity mask (`psutil.Process().cpu_affinity()`), the torch build and the start time. It changes none of them.

Files. A refused attempt's session.json, block*.json and block*.done are moved to results/raw/energy/attempt<k>/,
so the next attempt starts with no completed block. The valid attempt's files stay in results/raw/energy/, where
the package's analysis reads them. Each attempt's console output goes to results/logs/energy_attempt<k>.log.
results/raw/energy/energy_attempts.json lists every attempt, its outcome and reason, and which attempt counts.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import repl_common as rc

MAX_ATTEMPTS = 3
VALID, REFUSED, INTERRUPTED = "valid", "refused_by_gate", "interrupted"
QUIET_TIMEOUT_MESSAGE = "the machine did not become quiet"


# ------------------------------------------------------------------ decision logic (pure) -----------------------
def next_action(history: list[dict], max_attempts: int = MAX_ATTEMPTS) -> tuple[str, int | None]:
    """What to do given the attempts so far: ("stop_valid", k) if attempt k was valid, ("stop_cap", None) when
    max_attempts attempts were refused, ("resume", k) to continue an interrupted attempt k, ("new", k) to start
    attempt k."""
    for h in history:
        if h["outcome"] == VALID:
            return "stop_valid", h["attempt"]
    if history and history[-1]["outcome"] == INTERRUPTED:
        return "resume", history[-1]["attempt"]
    closed = [h for h in history if h["outcome"] == REFUSED]
    if len(closed) >= max_attempts:
        return "stop_cap", None
    return "new", len(closed) + 1


def classify(session: dict | None, error: BaseException | None) -> tuple[str, str]:
    """(outcome, reason) of one finished call of the package's energy session."""
    if error is not None:
        if isinstance(error, RuntimeError) and QUIET_TIMEOUT_MESSAGE in str(error):
            return REFUSED, "quiet-machine wait timed out"
        return INTERRUPTED, f"{type(error).__name__}: {error}"
    if session is None:
        return INTERRUPTED, "no session record written"
    if session.get("valid"):
        return VALID, ""
    reasons = [str(r) for r in session.get("reasons") or []]
    if any("no valid physical sensor" in r for r in reasons):
        return REFUSED, "sensor failed the instrument check: " + "; ".join(reasons)
    if any("valid block fraction" in r for r in reasons):
        return REFUSED, "valid-block fraction below the gate: " + "; ".join(reasons)
    return REFUSED, "session invalid: " + "; ".join(reasons)


def counting_attempt(history: list[dict]) -> int | None:
    return next((h["attempt"] for h in history if h["outcome"] == VALID), None)


# ------------------------------------------------------------------ side effects ----------------------------------
def environment_record(k: int) -> dict:
    """The settings D6 records before attempt k (nothing is changed)."""
    import psutil
    import torch

    rec: dict = {"attempt": k, "start": _dt.datetime.now().isoformat(timespec="seconds"),
                 "torch": str(torch.__version__)}
    try:
        rec["powercfg_active_scheme"] = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True,
                                                       text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        rec["powercfg_active_scheme"] = f"unavailable: {e!r}"
    try:
        b = psutil.sensors_battery()
        rec["battery"] = None if b is None else {"percent": b.percent, "power_plugged": b.power_plugged}
    except (AttributeError, NotImplementedError, OSError) as e:
        rec["battery"] = f"unavailable: {e!r}"
    try:
        rec["cpu_affinity"] = psutil.Process().cpu_affinity()
    except (AttributeError, NotImplementedError, OSError) as e:
        rec["cpu_affinity"] = f"unavailable: {e!r}"
    return rec


def archive_attempt(energy_dir: Path, k: int) -> list[str]:
    """Move a refused attempt's session and block files into attempt<k>/."""
    dest = energy_dir / f"attempt{k}"
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for pattern in ("session.json", "block*.json", "block*.done"):
        for p in sorted(energy_dir.glob(pattern)):
            shutil.move(str(p), str(dest / p.name))
            moved.append(p.name)
    return moved


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def run_attempts(cfg: dict, raw: Path, logs: Path, session_fn: Callable[[dict, Path], dict],
                 gate_fn: Callable[[str], dict], env_fn: Callable[[int], dict] = environment_record,
                 max_attempts: int = MAX_ATTEMPTS) -> dict:
    """Run attempts until one is valid, the cap is reached, or an attempt is interrupted (then stop; a later call
    resumes it). `session_fn` is the package's run_energy_session; the tests pass a stand-in."""
    from noisecoin.reproducibility import dump_json

    energy_dir = raw / "energy"
    energy_dir.mkdir(parents=True, exist_ok=True)
    rec_path = energy_dir / "energy_attempts.json"
    history: list[dict] = json.loads(rec_path.read_text(encoding="utf-8"))["attempts"] if rec_path.exists() else []
    while True:
        action, k = next_action(history, max_attempts)
        if action in ("stop_valid", "stop_cap"):
            break
        gate_fn(f"energy attempt {k}")
        if action == "new":
            dump_json(energy_dir / f"environment_attempt{k}.json", env_fn(k))
        else:
            history = history[:-1]
        logs.mkdir(parents=True, exist_ok=True)
        session, error = None, None
        with open(logs / f"energy_attempt{k}.log", "a", encoding="utf-8") as log, \
                contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            try:
                session = session_fn(cfg, raw)
            except BaseException as e:  # noqa: BLE001  (recorded; a KeyboardInterrupt is an interruption)
                error = e
        outcome, reason = classify(session, error)
        entry = {"attempt": k, "outcome": outcome, "reason": reason,
                 "end": _dt.datetime.now().isoformat(timespec="seconds")}
        if outcome == REFUSED:
            entry["archived_to"] = f"attempt{k}/"
            entry["archived_files"] = archive_attempt(energy_dir, k)
        history.append(entry)
        dump_json(rec_path, {"rule": f"at most {max_attempts} attempts; a new attempt only after a gate refusal; "
                                     "the first valid attempt counts", "attempts": history,
                             "counting_attempt": counting_attempt(history)})
        if outcome == INTERRUPTED:
            break
    out = {"attempts": history, "counting_attempt": counting_attempt(history)}
    dump_json(rec_path, {"rule": f"at most {max_attempts} attempts; a new attempt only after a gate refusal; "
                                 "the first valid attempt counts", **out})
    return out


def run(cfg: dict | None = None) -> dict:
    import gate as gate_mod
    from noisecoin.resource_accounting import run_energy_session

    cfg = cfg or rc.load_replication_config()
    return run_attempts(cfg, rc.RAW, rc.LOGS, run_energy_session, lambda c: gate_mod.gate(c))


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
