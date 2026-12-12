"""Simulated run records and energy files in exactly the format the replication will write (for the dry-run).

Format. Each simulated run is a copy of one ORIGINAL run record of the same stage, cell and arm (the original
study's results/raw, read only), with these fields replaced: run_id, seed, init_checksum, final_checksum, the
accuracy surfaces of the npz file (every family's _v1, _v2 and _full arrays, all draws set to the planted value),
and, for the allocation arm at the H7 noise level, the 'global' and 'aptc' plan savings. The run's .json, .npz and
sealed/<id>.json are written with the package's own dump_json and numpy.savez_compressed, as experiment_runner
does. Energy blocks and session.json copy the original session's files with the per-unit net energies replaced.

Planted effects (per cell, `CellPlan`). Per seed s, with seed-level accuracy u_s (pp):
    clean arm, combined family:   A(0, 0) = u_s,  A(0, 0.1) = u_s + H7_s - S1_s
    noisy arm (comb_0.1):         A(0.1, 0) = u_s + S2_s,  A(0.1, 0.1) = u_s + H7_s
    S3 baseline b at 0.1:         A_b(0.1) = u_s + H7_s - S3b_s
    clean, weight-only at 0.1:    u_s - 0.3 - S4_s;  activation-only at 0.1: u_s - 0.3
    APTC minus global saving:     S7_s (global saving 0.05)
    crossover: the comb_0.05 arm scores u_s - 0.3 at every evaluation level up to the planted sigma*, and u_s - 20
    above it; every other value of the surface is u_s - 20 or lower, so sigma* is the planted grid value.
Each effect X_s = mean + sd * z_s, where z is a standard-normal vector rescaled to sample mean 0 and sample s.d. 1,
so the sample mean and s.d. over seeds equal the planted values exactly. Generators are seeded from the scenario
name, cell, stage and quantity, so every simulated file is deterministic.
"""
from __future__ import annotations

import copy
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import repl_common as rc

FAMILIES = ("gauss_combined", "gauss_weight", "gauss_activation", "uniform_combined")
LOW = 20.0  # pp below u_s: never feasible, never chosen


@dataclass(frozen=True)
class CellPlan:
    """Planted (mean, s.d.) over seeds for each estimand; units as in the preregistration."""
    h7: tuple[float, float]
    s1: tuple[float, float]
    s2: tuple[float, float]
    s3: dict[str, tuple[float, float]]
    s4: tuple[float, float]
    s7: tuple[float, float]
    sigma_star: float
    base_acc: float = 70.0


@dataclass(frozen=True)
class EnergyPlan:
    """Per-cell planted percent increase of net energy per training step (mean, s.d. over blocks)."""
    valid: bool = True
    increase_pct: dict[str, tuple[float, float]] = field(default_factory=dict)
    invalid_blocks: tuple[int, ...] = ()
    sensor_refused: bool = False


def _seed(*keys: str) -> int:
    return zlib.crc32("|".join(keys).encode())


def standard(n: int, *keys: str) -> np.ndarray:
    """A deterministic vector with sample mean exactly 0 and sample s.d. exactly 1."""
    z = np.random.default_rng(_seed(*keys)).standard_normal(n)
    return (z - z.mean()) / z.std(ddof=1)


def planted(mean_sd: tuple[float, float], n: int, *keys: str) -> np.ndarray:
    return mean_sd[0] + mean_sd[1] * standard(n, *keys)


class Templates:
    """One original record (json + npz + sealed) per stage, cell and arm, read from the original results."""

    def __init__(self, original_raw: Path = rc.ORIGINAL_RAW):
        self.raw = Path(original_raw)
        self._cache: dict[tuple[str, str, str], tuple[dict, dict, dict | None]] = {}

    def get(self, stage: str, cell: str, arm: str) -> tuple[dict, dict, dict | None]:
        key = (stage, cell, arm)
        if key not in self._cache:
            d = self.raw / stage
            seed = {"confirmatory": 0, "replication": 100, "separation": 0}[stage]
            rid = f"{cell}-{stage}-{arm}-s{seed}"
            rec = json.loads((d / f"{rid}.json").read_text(encoding="utf-8"))
            with np.load(d / f"{rid}.npz") as z:
                arrays = {k: z[k].copy() for k in z.files}
            sp = d / "sealed" / f"{rid}.json"
            sealed = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
            self._cache[key] = (rec, arrays, sealed)
        rec, arrays, sealed = self._cache[key]
        return copy.deepcopy(rec), {k: v.copy() for k, v in arrays.items()}, copy.deepcopy(sealed)

    def energy(self) -> tuple[dict, dict]:
        e = self.raw / "energy"
        return (json.loads((e / "block0.json").read_text(encoding="utf-8")),
                json.loads((e / "session.json").read_text(encoding="utf-8")))


def surfaces_for(plan: CellPlan, cfg: dict, arms: list[str], seeds: list[int], *keys: str) -> dict:
    """{arm: [seeds, families, levels]} planted accuracies in pp, following the module docstring."""
    from noisecoin.analysis import _ei, train_arms

    n, grid = len(seeds), cfg["noise"]["sigma_eval"]
    i7 = _ei(cfg, cfg["analysis"]["h7_sigma"])
    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(cfg["analysis"]["h7_sigma"])]
    u = plan.base_acc + 0.5 * standard(n, *keys, "u")
    h7, s1, s2 = (planted(plan.h7, n, *keys, "h7"), planted(plan.s1, n, *keys, "s1"),
                  planted(plan.s2, n, *keys, "s2"))
    s4 = planted(plan.s4, n, *keys, "s4")
    levels = np.arange(len(grid))
    out = {}
    for arm in arms:
        a = np.empty((n, len(FAMILIES), len(grid)))
        for f in range(len(FAMILIES)):
            a[:, f, :] = (u - LOW)[:, None] - levels[None, :]
        if arm == "clean":
            a[:, :, 0] = u[:, None]
            a[:, 0, i7] = u + h7 - s1
            a[:, 3, i7] = a[:, 0, i7]
            a[:, 1, i7] = u - 0.3 - s4
            a[:, 2, i7] = u - 0.3
        elif arm == arm7:
            a[:, :, 0] = (u + s2)[:, None]
            a[:, :, i7] = (u + h7)[:, None]
        elif arm in plan.s3:
            a[:, :, 0] = (u + 1.0)[:, None]
            a[:, :, i7] = (u + h7 - planted(plan.s3[arm], n, *keys, "s3", arm))[:, None]
        elif arm == "comb_0.05":
            for j, s in enumerate(grid):
                a[:, :, j] = (u - (0.3 if s <= plan.sigma_star + 1e-12 else LOW))[:, None]
        else:
            a[:, :, 0] = (u - 1.0)[:, None]
        out[arm] = a
    return out


def write_stage(out_raw: Path, cfg: dict, stage: str, cells: list[str], arms: list[str], seeds: list[int],
                plans: dict[str, CellPlan], tpl: Templates, scenario: str) -> int:
    """Write every simulated run of one stage; returns the number of runs written."""
    from noisecoin.analysis import train_arms
    from noisecoin.reproducibility import dump_json

    arm7 = train_arms(cfg)[cfg["noise"]["sigma_train"].index(cfg["analysis"]["h7_sigma"])]
    d = out_raw / stage
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for cell in cells:
        plan = plans[cell]
        surf = surfaces_for(plan, cfg, arms, seeds, scenario, stage, cell)
        s7 = planted(plan.s7, len(seeds), scenario, stage, cell, "s7")
        for arm in arms:
            for i, seed in enumerate(seeds):
                rec, arrays, sealed = tpl.get(stage, cell, arm)
                rid = f"{cell}-{stage}-{arm}-s{seed}"
                rec.update(run_id=rid, seed=int(seed), init_checksum=f"sim{_seed(scenario, cell, str(seed)):08x}",
                           final_checksum=f"sim{_seed(scenario, cell, arm, str(seed)):08x}")
                for f, fam in enumerate(FAMILIES):
                    for split in ("v1", "v2", "full"):
                        key = f"{fam}_{split}"
                        arrays[key] = np.broadcast_to(surf[arm][i, f, :, None] / 100.0, arrays[key].shape).copy()
                if arm == arm7 and "allocation" in rec:
                    rec["allocation"]["plans"]["global"]["saving"] = 0.05
                    rec["allocation"]["plans"]["aptc"]["saving"] = float(0.05 + s7[i])
                np.savez_compressed(d / f"{rid}.npz", **arrays)
                dump_json(d / f"{rid}.json", rec)
                if sealed is not None:
                    sealed["run_id"] = rid
                    dump_json(d / "sealed" / f"{rid}.json", sealed)
                n += 1
    return n


def write_energy(out_raw: Path, cfg: dict, plan: EnergyPlan, tpl: Templates, scenario: str) -> dict:
    """Blocks and session.json as the package's run_energy_session writes them, with planted per-step energies."""
    from noisecoin.reproducibility import dump_json

    out = out_raw / "energy"
    out.mkdir(parents=True, exist_ok=True)
    block_t, session_t = tpl.energy()
    session = {k: v for k, v in session_t.items()}
    if plan.sensor_refused:
        session.update(label="ENERGY_NOT_AVAILABLE", source_tag="NOT_MEASURED", blocks=[], valid=False,
                       reasons=["no valid physical sensor", "simulated instrument-check refusal"])
        session.pop("valid_block_fraction", None)
        dump_json(out / "session.json", session)
        return session
    seeds = [int(s) for s in cfg["energy"]["seeds"]]
    blocks = []
    for b, seed in enumerate(seeds):
        blk = copy.deepcopy(block_t)
        idle_w = blk["block"]["idle_w"]
        for r in blk["rows"]:
            if r["item"] != "workload":
                continue
            base_unit = r["net_j"] / r["calls"]
            if r["workload"] in ("train_clean", "train_noisy"):
                clean_row = next(x for x in block_t["rows"] if x.get("cell") == r["cell"]
                                 and x.get("workload") == "train_clean")
                base_unit = clean_row["net_j"] / clean_row["calls"]
                if r["workload"] == "train_noisy":
                    p = planted(plan.increase_pct.get(r["cell"], (0.0, 0.0)), len(seeds), scenario, "energy",
                                r["cell"])[b]
                    base_unit *= 1.0 + p / 100.0
            r["net_j"] = base_unit * r["calls"]
            r["energy_j"] = r["net_j"] + idle_w * r["wall_s"]
        valid = b not in plan.invalid_blocks
        blk["block"].update(block=b, seed=seed, valid=valid,
                            reasons=[] if valid else ["reference CV 0.150 above 0.1"],
                            reference_cv=blk["block"]["reference_cv"] if valid else 0.15)
        dump_json(out / f"block{b}.json", blk)
        (out / f"block{b}.done").write_text("done", encoding="utf-8")
        blocks.append(blk["block"])
    frac = float(np.mean([x["valid"] for x in blocks]))
    ok = plan.valid and frac >= cfg["energy"]["min_valid_block_fraction"]
    session.update(blocks=blocks, valid_block_fraction=frac, valid=ok,
                   reasons=[] if ok else [f"valid block fraction {frac:.2f} below "
                                          f"{cfg['energy']['min_valid_block_fraction']}"])
    dump_json(out / "session.json", session)
    return session
