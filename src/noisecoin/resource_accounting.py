"""Resources: operation counts, noise-generation counts, memory, and the measured energy session.

Three separate kinds of number are produced, and never mixed:
    measured energy      CPU package energy from RAPL through the shared the research programme ledger (label DIRECT_CPU_ENERGY),
                         only from the energy session below, only if its validity gates pass
    computational        CPU seconds (time.process_time), wall seconds, peak resident memory, multiply-accumulate
                         counts and random numbers drawn; CPU seconds are never converted to joules
    modelled proxy       energy_proxy.py, labelled MODELLED ENERGY PROXY: NOT PHYSICALLY MEASURED

Energy session. On a digital CPU, simulated noise can only add work: every perturbation is a random draw and an
extra multiplication. The session measures that cost. Each block is one seed and holds an idle window, reference-
kernel windows, then, in shuffled order, timed windows of: training steps without noise, training steps with combined
noise at sigma_ref, validation passes without noise, validation passes with combined noise at sigma_ref, and the
noise generation alone (drawing the same random tensors without the network), for every cell in `energy.cells`;
then reference windows and a closing idle window. Net energy subtracts the block's mean idle power times the
window's wall time. Block and session validity follow the GAI-006 gates: reference-kernel coefficient of variation
at most `max_block_reference_cv`, median foreign load at most `max_median_foreign_cores`, and at least
`min_valid_block_fraction` valid blocks. Boundary: the CPU package. DRAM, storage, display and power supply are
outside it.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from . import _paths  # noqa: F401  (puts the repository root on the path for shared/)
from .noise_models import NoiseSetting, multiplicative
from .noisy_layers import ForwardContext
from .reproducibility import dump_json, torch_gen

LABELS = ("DIRECT_CPU_ENERGY", "COMPUTATIONAL_PROXY_ONLY", "ENERGY_NOT_AVAILABLE")


# ---------------------------------------------------------------- computational counts ------------------------
def random_numbers_per_forward(model, batch: int, setting: NoiseSetting) -> int:
    """Random numbers one forward call draws: weight-sized per noisy weight tensor, activation-sized per noisy input."""
    sizes = model.input_sizes()
    n = 0
    for l, m in enumerate(model.layers):
        if setting.w(l) > 0:
            n += m.weight.numel()
        if setting.a(l) > 0:
            n += batch * sizes[l]
    return n


def peak_memory_bytes() -> int:
    """Peak resident memory of this process (Windows: peak working set; elsewhere: current RSS as a lower bound)."""
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", 0) or info.rss)


# ---------------------------------------------------------------- the energy session ---------------------------
def _ledger():
    """Import the shared ledger. Its package sets CUDA_VISIBLE_DEVICES to an empty string, which does not hide a
    GPU on Windows; "-1" is restored right after the import."""
    import shared.energy_ledger as ledger

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return ledger


def label_for(source_tag: str | None) -> str:
    if source_tag in _ledger().MEASURED_TAGS:
        return "DIRECT_CPU_ENERGY"
    if source_tag and source_tag.startswith("proxy"):
        return "COMPUTATIONAL_PROXY_ONLY"
    return "ENERGY_NOT_AVAILABLE"


def inspect_energy() -> dict:
    """What can be measured here. Never raises: a missing sensor is a result, not an error."""
    try:
        ledger = _ledger()
        meter, report = ledger.open_meter()
        out = {"label": label_for(meter.source_tag), "source_tag": meter.source_tag, "report": report.to_dict()}
        if meter.backend is not None:
            meter.backend.close()
        return out
    except Exception as e:  # noqa: BLE001
        return {"label": "ENERGY_NOT_AVAILABLE", "source_tag": None, "error": repr(e)}


def _busy() -> float:
    t = psutil.cpu_times()
    return t.user + t.system


def _own() -> float:
    t = psutil.Process().cpu_times()
    return t.user + t.system


def wait_for_quiet(cpu_percent: float, cooldown: float, max_wait: float = 12 * 3600) -> dict:
    """Wait until no browser runs and system CPU use stays below `cpu_percent` for 10 s, then cool down."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        browsers = sorted({p.info["name"] for p in psutil.process_iter(["name"])
                           if (p.info["name"] or "").lower() in ("chrome.exe", "msedge.exe", "firefox.exe")})
        load = psutil.cpu_percent(interval=10)
        if load < cpu_percent and not browsers:
            time.sleep(cooldown)
            return {"waited_seconds": time.time() - t0, "load_percent_at_start": load}
        print(f"waiting for a quiet machine: browsers={browsers} load={load:.0f}%", flush=True)
        time.sleep(20)
    raise RuntimeError("the machine did not become quiet")


def _window(meter, fn, seconds: float, rows: list, **meta) -> dict:
    b0, o0, c0 = _busy(), _own(), time.process_time()
    w = meter.measure(fn, seconds)
    foreign = max((_busy() - b0) - (_own() - o0), 0.0) / max(w.wall_s, 1e-9)
    row = {**meta, "wall_s": w.wall_s, "calls": w.calls, "energy_j": w.energy_total_j, "foreign_cores": foreign,
           "cpu_s": time.process_time() - c0}
    rows.append(row)
    return row


def workload_items(cfg: dict, cell: str, seed: int) -> dict:
    """The callables timed in the session for one cell: each call is one unit (a training step or a pass)."""
    from .datasets import load_data
    from .model_architectures import build_model
    from .reproducibility import seed_for

    cc = cfg["cells"][cell]
    data = load_data(cell, cfg)
    torch.manual_seed(seed_for(cfg["experiment_seed"], cell, seed, "init"))
    model = build_model(cc["model"], data.d_in, data.classes)
    s_ref = float(cfg["energy"]["sigma_ref"])
    noisy = NoiseSetting.uniform_layers("combined", s_ref, len(model.layers))
    gen = torch_gen(cfg["experiment_seed"], cell, seed, "train_noise", "energy")
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.0)
    bs = cc["train"]["batch"]
    g = np.random.default_rng(seed)
    xb_idx = [torch.from_numpy(g.choice(len(data.y_train), bs, replace=False)) for _ in range(16)]
    xv = data.x_val[: cfg["energy"]["infer_examples"]]
    state = {"i": 0}

    def step(ctx):
        def f():
            b = xb_idx[state["i"] % len(xb_idx)]
            state["i"] += 1
            opt.zero_grad()
            F.cross_entropy(model(data.x_train[b], ctx), data.y_train[b]).backward()
            opt.step()
        return f

    def infer(ctx):
        @torch.no_grad()
        def f():
            for i in range(0, len(xv), 1000):
                model(xv[i : i + 1000], ctx)
        return f

    sizes = model.input_sizes()

    ones = [torch.ones(bs, n) for n in sizes]

    def noise_only():
        # the same random tensors one noisy training step draws, multiplied in, without the network
        for l, m in enumerate(model.layers):
            multiplicative(m.weight.detach(), s_ref, "gaussian", gen)
            multiplicative(ones[l], s_ref, "gaussian", gen)

    clean_ctx, noisy_ctx = ForwardContext(), ForwardContext(noise=noisy, gen=gen)
    return {"train_clean": step(clean_ctx), "train_noisy": step(noisy_ctx), "infer_clean": infer(clean_ctx),
            "infer_noisy": infer(noisy_ctx), "noise_only": noise_only}


def run_energy_session(cfg: dict, raw: Path) -> dict:
    ledger = _ledger()
    ec = cfg["energy"]
    out = raw / "energy"
    out.mkdir(parents=True, exist_ok=True)
    quiet = wait_for_quiet(ec["quiet_cpu_percent"], ec["cooldown_seconds"])
    meter, report = ledger.open_meter()
    session = {"quiet": quiet, "label": label_for(meter.source_tag), "source_tag": meter.source_tag,
               "instrument": report.to_dict(), "boundary": (report.sensor or {}).get("boundary"), "blocks": []}
    if meter.source_tag not in ledger.MEASURED_TAGS:
        session.update(valid=False, reasons=["no valid physical sensor"] + list(report.reasons))
        dump_json(out / "session.json", session)
        print("no valid sensor: energy is ENERGY_NOT_AVAILABLE")
        return session
    torch.set_num_threads(int(cfg["threads"]))
    a, b_ = torch.randn(768, 768), torch.randn(768, 768)
    kernel = lambda: a @ b_
    for blk_i, seed in enumerate(ec["seeds"]):
        if (out / f"block{blk_i}.done").exists():
            continue
        rows: list = []
        idle0 = _window(meter, lambda: time.sleep(0.05), ec["idle_seconds"], rows, item="idle", at="start")
        for k in range(ec["reference_windows"]):
            _window(meter, kernel, ec["reference_seconds"], rows, item="reference", window=k, at="start")
        jobs = []
        for cell in ec["cells"]:
            items = workload_items(cfg, cell, int(seed))
            for name, fn in items.items():
                fn()                                              # warm-up, not measured
                jobs.append((cell, name, fn))
        random.Random(f"{cfg['experiment_seed']}-energy-{seed}").shuffle(jobs)
        for cell, name, fn in jobs:
            r = _window(meter, fn, ec["item_seconds"], rows, item="workload", cell=cell, workload=name)
            print(f"  block {blk_i} {cell} {name}: {r['calls']} calls {r['energy_j']:.1f} J gross "
                  f"foreign={r['foreign_cores']:.2f}", flush=True)
        for k in range(ec["reference_windows"]):
            _window(meter, kernel, ec["reference_seconds"], rows, item="reference", window=k, at="end")
        idle1 = _window(meter, lambda: time.sleep(0.05), ec["idle_seconds"], rows, item="idle", at="end")
        ref = [r["energy_j"] / r["calls"] for r in rows if r["item"] == "reference"]
        cv = float(np.std(ref, ddof=1) / np.mean(ref))
        med_foreign = float(np.median([r["foreign_cores"] for r in rows if r["item"] == "workload"]))
        p_idle = 0.5 * (idle0["energy_j"] / idle0["wall_s"] + idle1["energy_j"] / idle1["wall_s"])
        for r in rows:
            r["net_j"] = r["energy_j"] - p_idle * r["wall_s"]
        reasons = []
        if cv > ec["max_block_reference_cv"]:
            reasons.append(f"reference CV {cv:.3f} above {ec['max_block_reference_cv']}")
        if med_foreign > ec["max_median_foreign_cores"]:
            reasons.append(f"median foreign load {med_foreign:.2f} cores above {ec['max_median_foreign_cores']}")
        blk = {"block": blk_i, "seed": int(seed), "reference_cv": cv, "median_foreign_cores": med_foreign,
               "idle_w": p_idle, "valid": not reasons, "reasons": reasons}
        dump_json(out / f"block{blk_i}.json", {"block": blk, "rows": rows})
        (out / f"block{blk_i}.done").write_text("done", encoding="utf-8")
        print(f"block {blk_i}: {'VALID' if blk['valid'] else 'INVALID ' + str(reasons)} cv={cv:.3f}", flush=True)
    blocks = [json.loads(p.read_text(encoding="utf-8"))["block"] for p in sorted(out.glob("block*.json"))]
    frac = float(np.mean([b["valid"] for b in blocks])) if blocks else 0.0
    session.update(blocks=blocks, valid_block_fraction=frac, valid=frac >= ec["min_valid_block_fraction"],
                   reasons=[] if frac >= ec["min_valid_block_fraction"] else
                   [f"valid block fraction {frac:.2f} below {ec['min_valid_block_fraction']}"])
    meter.backend.close()
    dump_json(out / "session.json", session)
    print("energy session", "VALID" if session["valid"] else f"INVALID: {session['reasons']}", flush=True)
    return session
