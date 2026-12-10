"""The figures, drawn only from analysis.json (which is built from the saved run files and the energy session).

Colours follow an Okabe-Ito based palette and every series also has its own line style or marker, so identity never
rests on colour alone. Joules appear only in panels built from a valid measured session. Every panel that shows the
energy proxy says MODELLED ENERGY PROXY in its axis label.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .energy_proxy import digital_bits_equivalent, proxy, thermal  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
SEQ = ["#1f2328", "#56B4E9", "#009E73", "#E69F00", "#0072B2", "#D55E00", "#CC79A7", "#8C510A"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-", "--"]
MK = ["o", "s", "^", "v", "D", "P", "X", "*"]
CELLS = ["A_moons", "A_mixture", "B_mnist", "C_cifar10"]
CELL_NAME = {"A_moons": "Level A, two-moons", "A_mixture": "Level A, Gaussian mixture", "B_mnist": "Level B, MNIST MLP",
             "C_cifar10": "Level C, CIFAR-10 CNN", "A_mixture_hard": "mixture, low separation",
             "A_mixture_easy": "mixture, high separation"}
ARM_NAME = {"clean": "noise-free", "dropout_0.1": "dropout 0.1", "dropout_0.3": "dropout 0.3",
            "dropout_0.1_comb_0.1": "dropout 0.1 + noise 0.1", "wd_x5": "weight decay x5", "long_x1.5": "1.5x steps",
            "swa": "SWA", "batch_small": "batch 32", "qat_4bit": "4-bit QAT"}
for _s in ("0.01", "0.025", "0.05", "0.075", "0.1", "0.15", "0.2"):
    ARM_NAME[f"comb_{_s}"] = f"noise-trained {_s}"
    ARM_NAME[f"weight_{_s}"] = f"weight-noise {_s}"
    ARM_NAME[f"act_{_s}"] = f"activation-noise {_s}"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "savefig.dpi": 300, "font.family": "DejaVu Sans", "lines.linewidth": 1.3,
})
PROXY_AXIS = "modelled energy E/E0 (MODELLED ENERGY PROXY)"


def _save(fig, out: Path, n: int, slug: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"GAI-007_fig{n:02d}_{slug}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _panels(n, h=2.5, w=2.6):
    fig, axes = plt.subplots(1, n, figsize=(w * n + 0.4, h), squeeze=False)
    return fig, axes[0]


def _cells(an):
    return [c for c in CELLS if c in an["cells"]]


def _curve(ax, x, fam: dict, i: int, label: str, band: bool = True):
    m = np.asarray(fam["mean"])
    ax.plot(x, m, color=SEQ[i % 8], ls=LS[i % 8], marker=MK[i % 8], ms=2.5, label=label)
    if band:
        ax.fill_between(x, fam["ci_low"], fam["ci_high"], color=SEQ[i % 8], alpha=0.12, lw=0)


def fig_eval_noise(an, cfg, out, n):
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        sm = an["cells"][cell]["summary"]
        for i, arm in enumerate(["clean", "comb_0.05", "comb_0.1", "comb_0.2"]):
            _curve(ax, se, sm[arm]["gauss_combined"], i, ARM_NAME[arm])
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("evaluation noise sigma_eval")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, n, "accuracy-vs-eval-noise")


def fig_train_noise(an, cfg, out, n):
    st_ = cfg["noise"]["sigma_train"]
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        c = an["cells"][cell]
        arms = c["crossover"]["train_arms"]
        for i, e in enumerate([0.0, 0.1, 0.2, 0.3]):
            j = se.index(e)
            m = [c["summary"][a]["gauss_combined"]["mean"][j] for a in arms]
            lo = [c["summary"][a]["gauss_combined"]["ci_low"][j] for a in arms]
            hi = [c["summary"][a]["gauss_combined"]["ci_high"][j] for a in arms]
            _curve(ax, st_, {"mean": m, "ci_low": lo, "ci_high": hi}, i, f"evaluated at {e:g}")
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("training noise sigma_train")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, n, "accuracy-vs-train-noise")


def fig_heatmap(an, cfg, out, n):
    st_, se = cfg["noise"]["sigma_train"], cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4, h=2.7, w=2.7)
    for ax, cell in zip(axes, _cells(an)):
        c = an["cells"][cell]
        ref = c["summary"]["clean"]["gauss_combined"]["mean"][0]
        m = np.array([c["summary"][a]["gauss_combined"]["mean"] for a in c["crossover"]["train_arms"]]) - ref
        im = ax.imshow(m, cmap="RdBu", vmin=-max(5, np.abs(m).max()), vmax=max(5, np.abs(m).max()), aspect="auto",
                       origin="lower")
        ax.set_xticks(range(len(se)), [f"{s:g}" for s in se], rotation=90)
        ax.set_yticks(range(len(st_)), [f"{s:g}" for s in st_])
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=4.5, color=INK)
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("sigma_eval")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="points vs noise-free, clean")
    axes[0].set_ylabel("sigma_train")
    fig.tight_layout()
    _save(fig, out, n, "accuracy-surface-heatmap")


def fig_clean_vs_noisy(an, cfg, out, n):
    st_, se = cfg["noise"]["sigma_train"], cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        c = an["cells"][cell]
        arms = c["crossover"]["train_arms"]
        clean = [c["summary"][a]["gauss_combined"]["mean"][0] for a in arms]
        matched = [c["summary"][a]["gauss_combined"]["mean"][se.index(s)] for a, s in zip(arms, st_)]
        free = [c["summary"]["clean"]["gauss_combined"]["mean"][se.index(s)] for s in st_]
        ax.plot(st_, clean, color=SEQ[0], marker="o", ms=2.5, label="noise-trained, clean evaluation")
        ax.plot(st_, matched, color=SEQ[5], ls="--", marker="s", ms=2.5, label="noise-trained, evaluated at sigma_train")
        ax.plot(st_, free, color=SEQ[4], ls=":", marker="^", ms=2.5, label="noise-free, evaluated at sigma")
        ax.axhline(clean[0] - cfg["analysis"]["h7_margin_pp"], color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("sigma")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, out, n, "clean-vs-noisy-evaluation")


def _arm_compare(an, cfg, out, n, slug, arms):
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        sm = an["cells"][cell]["summary"]
        for i, arm in enumerate(a for a in arms if a in sm):
            _curve(ax, se, sm[arm]["gauss_combined"], i, ARM_NAME[arm], band=arm in ("clean", "comb_0.1"))
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("evaluation noise sigma_eval (combined)")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, out, n, slug)


def fig_modes(an, cfg, out, n):
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        sm = an["cells"][cell]["summary"]
        k = 0
        for arm in ("clean", "comb_0.1"):
            for fam, lab in (("gauss_weight", "weight-only"), ("gauss_activation", "activation-only"),
                             ("gauss_combined", "combined")):
                _curve(ax, se, sm[arm][fam], k, f"{ARM_NAME[arm]}, {lab}", band=False)
                k += 1
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("evaluation noise sigma_eval")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=5.5)
    fig.tight_layout()
    _save(fig, out, n, "weight-vs-activation-noise")


def fig_train_overhead(an, cfg, out, n):
    st_ = cfg["noise"]["sigma_train"]
    fig, axes = _panels(2, w=3.3)
    for i, cell in enumerate(_cells(an)):
        c = an["cells"][cell]
        arms = c["crossover"]["train_arms"]
        base = c["summary"]["clean"]["train_cpu_per_step"]
        axes[0].plot(st_, [100 * (c["summary"][a]["train_cpu_per_step"] / base - 1) for a in arms], color=SEQ[i],
                     ls=LS[i], marker=MK[i], ms=3, label=CELL_NAME[cell])
    axes[0].axhline(0, color=MUTED, lw=0.7)
    axes[0].set_xlabel("training noise sigma_train (combined)")
    axes[0].set_ylabel("CPU time per step vs noise-free (%)\n(parallel runs; computational measure)")
    axes[0].legend(frameon=False)
    e = an.get("energy", {})
    ax = axes[1]
    if e.get("valid") and e.get("cells"):
        names, xs = [], 0
        for cell, d in e["cells"].items():
            for kind in ("train", "infer"):
                ci = d[f"{kind}_j_increase_pct"]
                ax.bar(xs, ci["estimate"], color=SEQ[4 if kind == "train" else 5], hatch="" if kind == "train" else "//")
                ax.errorbar(xs, ci["estimate"], yerr=[[ci["estimate"] - ci["ci_low"]], [ci["ci_high"] - ci["estimate"]]],
                            color=INK, capsize=2, lw=0.8)
                names.append(f"{CELL_NAME[cell].split(', ')[1]}\n{'training' if kind == 'train' else 'inference'}")
                xs += 1
        ax.set_xticks(range(len(names)), names, fontsize=6)
        ax.set_ylabel("measured CPU package energy\nnoise 0.1 vs noise-free (%)")
        ax.axhline(0, color=MUTED, lw=0.7)
    else:
        ax.text(0.5, 0.5, "no valid measured session", transform=ax.transAxes, ha="center", color=MUTED)
    fig.tight_layout()
    _save(fig, out, n, "noise-overhead")


def fig_inference_overhead(an, cfg, out, n):
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(1, w=3.6)
    ax = axes[0]
    for i, cell in enumerate(_cells(an)):
        cp = np.asarray(an["cells"][cell]["summary"]["clean"]["eval_wall_per_pass"])
        ax.plot(se, 100 * (cp / cp[0] - 1), color=SEQ[i], ls=LS[i], marker=MK[i], ms=3, label=CELL_NAME[cell])
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xlabel("evaluation noise sigma_eval (combined)")
    ax.set_ylabel("time per validation pass\nvs noise-free pass (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, n, "inference-overhead")


def fig_resource_frontier(an, cfg, out, n):
    """Accuracy against measured CPU time per inference: on a CPU, every noisy setting costs more than the clean one."""
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        c = an["cells"][cell]
        for i, arm in enumerate(["clean", "comb_0.1", "comb_0.2"]):
            cp = np.asarray(c["summary"][arm]["eval_wall_per_pass"])
            acc = np.asarray(c["summary"][arm]["gauss_combined"]["mean"])
            ax.plot(cp / cp[0], acc, color=SEQ[i], ls=LS[i], marker=MK[i], ms=3, label=ARM_NAME[arm])
            for s, x, y in zip(se, cp / cp[0], acc):
                if s in (0.0, 0.1, 0.3) and arm == "clean":
                    ax.annotate(f"{s:g}", (x, y), fontsize=5, color=MUTED, xytext=(2, 2), textcoords="offset points")
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel("time per inference pass / noise-free pass")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, out, n, "accuracy-resource-frontier")


def fig_proxy(an, cfg, out, n):
    pc = cfg["proxy"]
    s = np.linspace(0, pc["sigma_top"], 300)
    fig, axes = _panels(1, w=4.0, h=2.8)
    ax = axes[0]
    i = 0
    for name, sc in pc["scenarios"].items():
        kv = digital_bits_equivalent(sc["bits_reference"]) if "bits_reference" in sc else sc
        e = 1 - kv["kappa"] * np.log1p(s / kv["sigma0"])
        ok = e > 0
        ax.plot(s[ok], e[ok], color=SEQ[i % 8], ls=LS[i % 8], label=f"{name} ({sc['class']})")
        if not ok.all():
            ax.plot(s[~ok], np.zeros((~ok).sum()), color=SEQ[i % 8], lw=0.6, ls=":")
            ax.annotate("leaves its domain", (s[ok][-1], 0.02), fontsize=5.5, color=SEQ[i % 8])
        i += 1
    for r in pc["thermal_sigma_ref"]:
        ax.plot(s[1:], thermal(s[1:], r), color=MUTED, lw=0.8, ls=(0, (1, 1)))
    ax.annotate("thermal limit, E ~ 1/sigma^2", (0.3, thermal(0.3, pc["thermal_sigma_ref"][-1]) + 0.03), fontsize=5.5,
                color=MUTED)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("noise sigma")
    ax.set_ylabel(PROXY_AXIS)
    ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    fig.tight_layout()
    _save(fig, out, n, "energy-proxy")


def fig_sensitivity(an, cfg, out, n):
    pc = cfg["proxy"]
    ks, s0s = pc["kappa_grid"], pc["sigma0_grid"]
    fig, axes = _panels(4, h=2.5, w=2.5)
    for ax, cell in zip(axes, _cells(an)):
        rows = [r for r in an["cells"][cell]["crossover"]["sensitivity"] if r["name"] == "grid"]
        m = np.full((len(ks), len(s0s)), np.nan)
        for r in rows:
            if r["saving"] is not None:
                m[ks.index(r["kappa"]), s0s.index(r["sigma0"])] = r["saving"]["estimate"]
        im = ax.imshow(m, cmap="viridis", vmin=0, vmax=max(0.3, np.nanmax(m)), origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if (np.isnan(v) or v < 0.15) else INK)
        ax.set_xticks(range(len(s0s)), [f"{s:g}" for s in s0s])
        ax.set_yticks(range(len(ks)), [f"{k:g}" for k in ks])
        ax.set_xlabel("sigma0")
        ax.set_title(f"{CELL_NAME[cell]}\nsigma* = {an['cells'][cell]['crossover']['point']['sigma_star']:g}")
        ax.grid(False)
    axes[0].set_ylabel("kappa")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="modelled saving at sigma* (PROXY)")
    _save(fig, out, n, "proxy-sensitivity")


def fig_crossover(an, cfg, out, n):
    se = np.asarray(cfg["noise"]["sigma_eval"])
    k, s0 = cfg["proxy"]["default"]["kappa"], cfg["proxy"]["default"]["sigma0"]
    fig, axes = _panels(4)
    for ax, cell in zip(axes, _cells(an)):
        p = an["cells"][cell]["crossover"]["point"]
        e = proxy(se, k, s0)
        ax.plot(e, p["policy"], color=SEQ[4], marker="o", ms=3)
        ax.axhline(p["reference"] - cfg["analysis"]["crossover_delta_pp"], color=SEQ[5], ls="--", lw=0.9,
                   label="noise-free accuracy - 1 point")
        i = p["index"]
        ax.plot([e[i]], [p["policy"][i]], marker="*", ms=9, color=SEQ[5], label=f"sigma* = {se[i]:g}")
        for s, x, y in zip(se, e, p["policy"]):
            ax.annotate(f"{s:g}", (x, y), fontsize=5, color=MUTED, xytext=(2, -7), textcoords="offset points")
        ax.invert_xaxis()
        ax.set_title(CELL_NAME[cell])
        ax.set_xlabel(PROXY_AXIS.replace(" (MODELLED", "\n(MODELLED"), fontsize=6.5)
        ax.legend(frameon=False, loc="lower left")
    axes[0].set_ylabel("accuracy of the deployed network (%, V2)")
    fig.tight_layout()
    _save(fig, out, n, "accuracy-proxy-crossover")


def fig_crossover_stability(an, cfg, out, n):
    se = cfg["noise"]["sigma_eval"]
    fig, axes = _panels(1, w=4.0)
    ax = axes[0]
    w = 0.2
    for i, cell in enumerate(_cells(an)):
        d = an["cells"][cell]["crossover"]["sigma_star_distribution"]
        ax.bar(np.arange(len(se)) + (i - 1.5) * w, [d[f"{s:g}"] for s in se], width=w, color=SEQ[i],
               hatch=["", "//", "..", "xx"][i], label=CELL_NAME[cell])
    ax.set_xticks(range(len(se)), [f"{s:g}" for s in se])
    ax.set_xlabel("crossover sigma* (largest tolerated noise within 1 point)")
    ax.set_ylabel("bootstrap frequency over seeds")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, n, "crossover-stability")


def fig_allocation(an, cfg, out, n):
    fig, axes = _panels(4, h=2.6)
    for ax, cell in zip(axes, _cells(an)):
        sm = an["cells"][cell]["summary"]
        arms = [a for a in cfg["aptc"]["arms"] if "allocation" in sm.get(a, {})]
        x = np.arange(len(arms))
        for j, (plan, hatch) in enumerate((("global", ""), ("sensitivity", "//"), ("aptc", ".."))):
            vals = [sm[a]["allocation"][plan]["saving"] for a in arms]
            ax.bar(x + (j - 1) * 0.27, vals, width=0.27, color=SEQ[j + 3], hatch=hatch, label=plan)
            for xi, a in zip(x, arms):
                okf = sm[a]["allocation"][plan]["within_budget_v2"]
                ax.text(xi + (j - 1) * 0.27, sm[a]["allocation"][plan]["saving"] + 0.005, f"{okf:.0%}", fontsize=4.5,
                        ha="center", rotation=90)
        ax.set_xticks(x, [ARM_NAME[a].replace("noise-trained", "trained") for a in arms], rotation=30, fontsize=6)
        ax.set_title(CELL_NAME[cell])
    axes[0].set_ylabel("modelled saving (PROXY, default)")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    _save(fig, out, n, "precision-allocation")


def fig_error_models(an, cfg, out, n):
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 4.8), squeeze=False)
    rates, bits = cfg["noise"]["bitflip_rates"], cfg["noise"]["ptq_bits"]
    se = cfg["noise"]["sigma_eval"]
    for col, cell in enumerate(_cells(an)):
        sm = an["cells"][cell]["summary"]
        for i, arm in enumerate(a for a in ["clean", "comb_0.1", "comb_0.2", "qat_4bit"] if a in sm):
            axes[0, col].plot(range(len(rates)), sm[arm]["bitflip"]["mean"], color=SEQ[i], ls=LS[i], marker=MK[i], ms=3,
                              label=ARM_NAME[arm])
            axes[1, col].plot(se, np.asarray(sm[arm]["uniform_combined"]["mean"]) - np.asarray(sm[arm]["gauss_combined"]["mean"]),
                              color=SEQ[i], ls=LS[i], marker=MK[i], ms=3)
        axes[0, col].set_xticks(range(len(rates)), [f"{r:g}" for r in rates])
        axes[0, col].set_xlabel("int8 bit-flip rate per bit")
        axes[0, col].set_title(CELL_NAME[cell])
        axes[1, col].axhline(0, color=MUTED, lw=0.7)
        axes[1, col].set_xlabel("sigma_eval")
    axes[0, 0].set_ylabel("accuracy under bit flips (%)")
    axes[1, 0].set_ylabel("uniform minus Gaussian\naccuracy (points)")
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    _save(fig, out, n, "other-error-models")


def fig_replication(an, cfg, out, n):
    fig, axes = _panels(1, w=4.4, h=2.6)
    ax = axes[0]
    rows = []
    for cell in _cells(an):
        for stage, src in (("confirmatory", an["cells"][cell]["hypotheses"]), ("replication", an["replication"].get(cell, {}))):
            if "H7" in src:
                rows.append((f"{CELL_NAME[cell]}, {stage}", src["H7"], stage))
    for i, (lab, ci, stage) in enumerate(rows):
        ax.errorbar(ci["estimate"], i, xerr=[[ci["estimate"] - ci["ci_low"]], [ci["ci_high"] - ci["estimate"]]],
                    fmt="o" if stage == "confirmatory" else "s", color=SEQ[4 if stage == "confirmatory" else 5], capsize=2)
    ax.axvline(-cfg["analysis"]["h7_margin_pp"], color=SEQ[5], ls="--", lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("H7: A(0.1, 0.1) - A(0, 0), points (interval at the cell's level)")
    fig.tight_layout()
    _save(fig, out, n, "replication")


def make_all(an: dict, cfg: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig_eval_noise(an, cfg, out, 1)
    fig_train_noise(an, cfg, out, 2)
    fig_heatmap(an, cfg, out, 3)
    fig_clean_vs_noisy(an, cfg, out, 4)
    fig_modes(an, cfg, out, 5)
    _arm_compare(an, cfg, out, 6, "noise-vs-dropout", ["clean", "comb_0.1", "dropout_0.1", "dropout_0.3",
                                                        "dropout_0.1_comb_0.1"])
    _arm_compare(an, cfg, out, 7, "noise-vs-posthoc", ["clean", "comb_0.1", "swa", "long_x1.5", "wd_x5", "batch_small",
                                                        "qat_4bit"])
    fig_train_overhead(an, cfg, out, 8)
    fig_inference_overhead(an, cfg, out, 9)
    fig_resource_frontier(an, cfg, out, 10)
    fig_proxy(an, cfg, out, 11)
    fig_sensitivity(an, cfg, out, 12)
    fig_crossover(an, cfg, out, 13)
    fig_crossover_stability(an, cfg, out, 14)
    fig_allocation(an, cfg, out, 15)
    fig_error_models(an, cfg, out, 16)
    if an.get("replication"):
        fig_replication(an, cfg, out, 17)
