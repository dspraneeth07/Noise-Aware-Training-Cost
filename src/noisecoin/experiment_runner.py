"""One run and stage execution.

A run is (stage, cell, arm, seed). It builds the network from the seed's initial weights, trains it as the arm says,
evaluates every validation surface (noise_sensitivity.py), runs the precision allocation for the arms listed in
`aptc.arms`, and finally evaluates the sealed test set at the settings in `test_settings`. The test results are
written to a separate file under sealed/ and are read only by `analyze --unseal`, after the analysis is written.

Files per run (results/raw/<stage>/):
    <id>.json   configuration of the run, training record and diagnostics, CPU times, allocation results, checksums
    <id>.npz    the evaluation surfaces, [levels, draws] per family and split
    sealed/<id>.json   test accuracy
A run that diverges is kept: its record says so, and its surfaces are evaluated as they are.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from . import assert_cpu_only
from ._paths import RAW
from .aptc_controller import allocate
from .datasets import load_data
from .evaluation_engine import evaluate
from .model_architectures import build_model, n_parameters
from .noise_models import NoiseSetting
from .noise_sensitivity import surfaces
from .reproducibility import checksum, dump_json, environment, seed_for
from .resource_accounting import peak_memory_bytes, random_numbers_per_forward
from .training_engine import train


def set_threads(n: int) -> None:
    torch.set_num_threads(int(n))
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(int(n))
    except ImportError:
        pass


def run_id(stage: str, cell: str, arm: str, seed: int) -> str:
    return f"{cell}-{stage}-{arm}-s{seed}"


def run_one(spec: dict, cfg: dict, raw: Path = RAW, sealed: bool = True) -> dict:
    assert_cpu_only()
    set_threads(cfg["threads"])
    cell, arm_name, seed, stage = spec["cell"], spec["arm"], int(spec["seed"]), spec["stage"]
    arm = cfg["arms"][arm_name]
    cc = cfg["cells"][cell]
    data = load_data(cell, cfg)
    torch.manual_seed(seed_for(cfg["experiment_seed"], cell, seed, "init"))
    model = build_model(cc["model"], data.d_in, data.classes)
    init_sum = checksum(*[p for p in model.parameters()])
    w0 = time.perf_counter()
    tr = train(model, data, arm, cc["train"], cfg, cell, seed, arm_name)
    qb = arm.get("quant_bits")
    surf, eval_cpu = surfaces(model, data, cfg, cell, seed, qb)
    record = {"run_id": run_id(stage, cell, arm_name, seed), "stage": stage, "cell": cell, "arm": arm_name,
              "seed": seed, "arm_config": arm, "data": data.info, "n_parameters": n_parameters(model),
              "macs": model.macs(), "init_checksum": init_sum,
              "final_checksum": checksum(*[p for p in model.parameters()]), "training": tr,
              "eval_cpu_s": eval_cpu,
              "random_numbers_per_step": random_numbers_per_forward(
                  model, tr["batch"], NoiseSetting.uniform_layers(arm.get("mode", "none"), float(arm.get("sigma", 0.0)),
                                                                  len(model.layers)))}
    if arm_name in cfg["aptc"]["arms"] and stage in cfg["aptc"]["stages"]:
        a0 = time.process_time()
        record["allocation"] = allocate(model, data, cfg, cell, seed, qb)
        record["allocation"]["cpu_s"] = time.process_time() - a0
    record["wall_s"] = time.perf_counter() - w0
    record["peak_memory_bytes"] = peak_memory_bytes()
    record["environment"] = environment()
    out = raw / stage
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{record['run_id']}.npz", **surf)
    dump_json(out / f"{record['run_id']}.json", record)
    if sealed:
        ec = cc["eval"]
        test = {}
        half = len(data.y_test)
        for st in cfg["test_settings"]:
            setting = {"key": f"test-{st['mode']}-{st['sigma']}", "quant_bits": qb,
                       "noise": NoiseSetting.uniform_layers(st["mode"], float(st["sigma"]), len(model.layers))}
            r = evaluate(model, data.x_test, data.y_test, half, ec["chunk"], setting, ec["draws"], cfg, cell, seed)
            test[f"{st['mode']}@{st['sigma']}"] = float(np.mean(r["full"]))
        dump_json(out / "sealed" / f"{record['run_id']}.json", {"run_id": record["run_id"], "test_accuracy": test})
    return record


def _worker(spec: dict, cfg: dict, raw: str) -> tuple[str, str | None, float]:
    t0 = time.perf_counter()
    try:
        r = run_one(spec, cfg, Path(raw))
        clean = float(np.nanmean(np.load(Path(raw) / spec["stage"] / f"{r['run_id']}.npz")["gauss_combined_full"][0]))
        return r["run_id"], None, clean
    except Exception:  # noqa: BLE001  (the failure is recorded, never hidden)
        return run_id(spec["stage"], spec["cell"], spec["arm"], spec["seed"]), traceback.format_exc(), \
            time.perf_counter() - t0


def stage_specs(cfg: dict, stage: str, cells: list[str] | None = None) -> list[dict]:
    st = cfg["stages"][stage]
    seeds = cfg["seeds"][st["seeds"]]
    specs = []
    for cell in cells or st.get("cells", list(cfg["cells"])):
        for arm in st["arms"]:
            for s in seeds:
                specs.append({"stage": stage, "cell": cell, "arm": arm, "seed": int(s)})
    # the slowest cell first, so the pool stays busy at the end
    order = {c: i for i, c in enumerate(reversed(list(cfg["cells"])))}
    return sorted(specs, key=lambda s: (order[s["cell"]], s["seed"], s["arm"]))


def execute(cfg: dict, stage: str, cells: list[str] | None = None, workers: int | None = None,
            raw: Path = RAW) -> list[str]:
    specs = [s for s in stage_specs(cfg, stage, cells)
             if not (raw / stage / f"{run_id(stage, s['cell'], s['arm'], s['seed'])}.json").exists()]
    workers = workers or default_workers(cfg)
    print(f"{stage}: {len(stage_specs(cfg, stage, cells))} runs, {len(specs)} to do, {workers} workers", flush=True)
    failures = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker, s, cfg, str(raw)) for s in specs]
        for i, f in enumerate(as_completed(futs), 1):
            rid, err, val = f.result()
            if err:
                failures.append(rid)
                (raw / stage / "failed").mkdir(parents=True, exist_ok=True)
                (raw / stage / "failed" / f"{rid}.txt").write_text(err, encoding="utf-8")
                print(f"  [{i}/{len(specs)}] {rid} FAILED", flush=True)
            else:
                print(f"  [{i}/{len(specs)}] {rid} clean acc={val:.4f} elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
    return failures


def default_workers(cfg: dict) -> int:
    return max(1, min(int(cfg.get("workers", 10)), (os.cpu_count() or 2) // int(cfg["threads"])))


def load_runs(stage_dir: Path) -> dict[str, dict]:
    runs = {}
    for p in sorted(stage_dir.glob("*.json")):
        if not (stage_dir / f"{p.stem}.npz").exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        r["surfaces"] = dict(np.load(stage_dir / f"{p.stem}.npz"))
        runs[r["run_id"]] = r
    return runs
