"""Write every number, table and the Results section of the GAI-007 paper from results/processed/analysis.json.

    python paper/generate.py            (after `python -m noisecoin.cli analyze`, `unseal` and `report`)

Outputs: paper/values.tex (\\V... macros), paper/results.tex, paper/tables/*.tex, paper/figures/ (copies of the PDF
and PNG figures), paper/figures_support.tex and ../RESULTS.md. Nothing here is typed by hand.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import os  # noqa: E402

from noisecoin._paths import RESULTS  # noqa: E402
from noisecoin.reproducibility import load_config, preregistration_hash  # noqa: E402

FIGDIR = Path(os.environ.get("NOISECOIN_FIGURES", ROOT / "figures"))
CELLS = ["A_moons", "A_mixture", "B_mnist", "C_cifar10"]
SHORT = {"A_moons": "Moons", "A_mixture": "Mixture", "B_mnist": "Mnist", "C_cifar10": "Cifar",
         "A_mixture_hard": "Hard", "A_mixture_easy": "Easy"}
NAME = {"A_moons": "Level A, two-moons", "A_mixture": "Level A, mixture", "B_mnist": "Level B, MNIST",
        "C_cifar10": "Level C, CIFAR-10", "A_mixture_hard": "mixture, radius 2", "A_mixture_easy": "mixture, radius 4"}
HNAME = {"H7": "Hseven", "S1": "Sone", "S2": "Stwo", "S3": "Sthree", "S4": "Sfour", "S5": "Sfive", "S6": "Ssix",
         "S7": "Sseven"}
WORD = {"SUPPORTED": "supported", "REFUTED": "refuted", "INCONCLUSIVE": "inconclusive",
        "MEASUREMENT-LIMITED": "measurement-limited"}
ARM_LABEL = {"clean": "noise-free", "dropout_0.1": "dropout 0.1", "dropout_0.3": "dropout 0.3",
             "dropout_0.1_comb_0.1": "dropout 0.1 + noise 0.1", "wd_x5": "weight decay $\\times5$",
             "long_x1.5": "$1.5\\times$ steps", "swa": "SWA", "batch_small": "batch 32", "qat_4bit": "4-bit QAT"}
for _s in ("0.01", "0.025", "0.05", "0.075", "0.1", "0.15", "0.2"):
    ARM_LABEL[f"comb_{_s}"] = f"combined {_s}"
    ARM_LABEL[f"weight_{_s}"] = f"weight {_s}"
    ARM_LABEL[f"act_{_s}"] = f"activation {_s}"
BASE_MACRO = {"dropout_0.1": "DropLow", "dropout_0.3": "DropHigh", "wd_x5": "Wd", "long_x1.5": "Long", "swa": "Swa",
              "batch_small": "Batch"}
FIGS = {  # number: (slug, width, caption)
    1: ("accuracy-vs-eval-noise", "full", "Validation accuracy against evaluation noise (combined) for networks trained without noise and with combined noise at 0.05, 0.1 and 0.2; mean and 95\\% interval over the \\VSeeds{} seeds."),
    2: ("accuracy-vs-train-noise", "full", "Validation accuracy against training noise, evaluated without noise and at 0.1, 0.2 and 0.3; mean and 95\\% interval over seeds."),
    3: ("accuracy-surface-heatmap", "full", "The accuracy surface $A(\\sigma_\\mathrm{train},\\sigma_\\mathrm{eval})$ minus the noise-free network's clean accuracy, in points (mean over seeds)."),
    4: ("clean-vs-noisy-evaluation", "full", "Clean accuracy of noise-trained networks, their accuracy when evaluated at their own training noise, and the noise-free network evaluated at the same noise. Dashed: noise-free clean accuracy minus one point, the H7 threshold."),
    5: ("weight-vs-activation-noise", "full", "Accuracy under weight-only, activation-only and combined evaluation noise, for the noise-free network and the network trained with combined noise at 0.1."),
    6: ("noise-vs-dropout", "full", "Noise-aware training against Bernoulli dropout, evaluated under combined noise; mean over seeds (intervals shown for the noise-free and noise-trained networks)."),
    7: ("noise-vs-posthoc", "full", "Noise-aware training against weight decay, longer training, SWA, a smaller batch and 4-bit quantization-aware training, evaluated under combined noise."),
    8: ("noise-overhead", "full", "Cost of simulating noise. Left: CPU time per training step against training noise, relative to noise-free training (parallel runs). Right: measured CPU package energy per training step and per inference pass with combined noise at 0.1, relative to noise-free (energy session; mean and 98.75\\% interval over valid blocks)."),
    9: ("inference-overhead", "narrow", "Wall time per validation pass against evaluation noise, relative to the noise-free pass, for the noise-free network (within one worker)."),
    10: ("accuracy-resource-frontier", "full", "Accuracy against time per inference pass relative to the noise-free pass. On a CPU every noisy setting lies to the right of the noise-free point: simulated noise costs time and buys no accuracy."),
    11: ("energy-proxy", "narrow", "The declared energy proxy (MODELLED, NOT MEASURED) under the named scenarios, with the thermal-noise power law for comparison. The stress-test scenario leaves its admissible domain before $\\sigma=0.3$."),
    12: ("proxy-sensitivity", "full", "Modelled saving at the crossover over the $\\kappa\\times\\sigma_0$ grid (MODELLED ENERGY PROXY); n/a marks the inadmissible pair."),
    13: ("accuracy-proxy-crossover", "full", "Accuracy of the deployed network (best training arm chosen on V1, scored on V2) against modelled energy (PROXY). The star marks the constrained crossover $\\sigma^*$; dashed: noise-free accuracy minus one point."),
    14: ("crossover-stability", "narrow", "Bootstrap distribution of the crossover $\\sigma^*$ over seeds, per cell."),
    15: ("precision-allocation", "full", "Modelled saving (PROXY, default) of the global, sensitivity-based and APTC allocations, for the noise-free network and networks trained at 0.05, 0.1 and 0.2. Numbers: fraction of seeds whose chosen allocation stayed within the one-point budget on V2."),
    16: ("other-error-models", "full", "Transfer to other error models. Top: accuracy under int8 weight bit flips. Bottom: accuracy under uniform noise minus accuracy under Gaussian noise of the same variance."),
    17: ("replication", "narrow", "H7 on the confirmatory and the fresh replication seeds: $A(0.1,0.1)-A(0,0)$ with its interval. Dashed: the $-1$ point threshold."),
}
SUPPORT = [9, 14, 16, 17]


def f(x, nd=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    ax = abs(x)
    if ax != 0 and (ax >= 1e6 or ax < 1e-3):
        m, e = f"{x:.{nd}e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    s = f"{x:.{nd}f}"
    return s.replace("-", "\\ensuremath{-}") if s.startswith("-") else s


def md(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def adapt(d, nd):
    """Two decimals for accuracy-point intervals that would otherwise round to 0.0."""
    if nd == 1 and d and all(d.get(k) is not None and math.isfinite(d[k]) and abs(d[k]) < 0.25
                             for k in ("estimate", "ci_low", "ci_high")):
        return 2
    return nd


def ci(d, nd=1):
    if not d or d.get("estimate") is None or not math.isfinite(d["estimate"]):
        return "n/a"
    nd = adapt(d, nd)
    return f"{f(d['estimate'], nd)}~[{f(d['ci_low'], nd)}, {f(d['ci_high'], nd)}]"


def cimd(d, nd=1):
    if not d or d.get("estimate") is None or not math.isfinite(d["estimate"]):
        return "n/a"
    return f"{md(d['estimate'], nd)} [{md(d['ci_low'], nd)}, {md(d['ci_high'], nd)}]"


def tabular(path, caption, label, cols, header, rows, wide=False, size="\\footnotesize"):
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
           "\\begin{adjustbox}{max width=\\textwidth}" if wide else "\\begin{adjustbox}{max width=\\columnwidth}",
           f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", f"\\end{{{env}}}", ""]
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    cfg = load_config(os.environ.get("NOISECOIN_CONFIG"))
    an = json.loads((RESULTS / "processed" / "analysis.json").read_text(encoding="utf-8"))
    sealed_p = RESULTS / "processed" / "sealed_test.json"
    sealed = json.loads(sealed_p.read_text(encoding="utf-8")) if sealed_p.exists() else {}
    meta = yaml.safe_load((ROOT / "metadata.yaml").read_text(encoding="utf-8"))
    cells = [c for c in CELLS if c in an["cells"]]
    se = cfg["noise"]["sigma_eval"]
    i1, i2 = se.index(0.1), se.index(0.2)
    v: list[str] = ["% Generated by paper/generate.py from analysis.json. Never edit by hand."]

    def V(name, val):
        v.append(f"\\newcommand{{\\V{name}}}{{{val}}}")

    def VCI(name, d, nd=1):
        V(name, ci(d, nd))
        nd = adapt(d, nd)
        ok = d and d.get("estimate") is not None and math.isfinite(d["estimate"])
        V(name.replace("CI", "Pt", 1), f(d["estimate"], nd) if ok else "n/a")
        V(name.replace("CI", "Abs", 1), f(abs(d["estimate"]), nd) if ok else "n/a")
        V(name.replace("CI", "Int", 1), f"[{f(d['ci_low'], nd)}, {f(d['ci_high'], nd)}]" if ok else "n/a")

    sha = meta["preregistration"]["sha256"] or preregistration_hash()
    conf = cfg["stages"]["confirmatory"]
    V("HashShort", sha[:12])
    V("Seeds", len(cfg["seeds"]["confirmatory"]))
    V("RepSeeds", len(cfg["seeds"]["replication"]))
    V("Arms", len(conf["arms"]))
    V("ConfRuns", len(conf["arms"]) * len(cfg["seeds"]["confirmatory"]) * len(conf["cells"]))
    rep = cfg["stages"]["replication"]
    V("RepRuns", len(rep["arms"]) * len(cfg["seeds"]["replication"]) * len(rep["cells"]))
    sep = cfg["stages"]["separation"]
    V("SepRuns", len(sep["arms"]) * len(cfg["seeds"][sep["seeds"]]) * len(sep["cells"]))
    V("Failed", len(an["failed_runs"]))
    V("Level", f(100 * cfg["analysis"]["level"], 2))
    for cell in cells:
        c, X = an["cells"][cell], SHORT[cell]
        sm, h = c["summary"], c["hypotheses"]
        acc = lambda arm, i, fam="gauss_combined": sm[arm][fam]["mean"][i]
        if c["data"].get("bayes_test_accuracy") is not None:
            V(f"Bayes{X}", f(100 * c["data"]["bayes_test_accuracy"]))
        V(f"Params{X}", f"{c['n_parameters']:,}".replace(",", "{,}"))
        for key, d in h.items():
            if "ci_low" in d:
                VCI(f"CI{X}{HNAME[key]}", d, 3 if key in ("S6", "S7") else 1)
            V(f"Out{X}{HNAME[key]}", WORD.get(d["outcome"], d["outcome"]))
        V(f"AccClean{X}", f(acc("clean", 0)))
        V(f"AccCleanTen{X}", f(acc("clean", i1)))
        V(f"AccCleanTwenty{X}", f(acc("clean", i2)))
        V(f"AccCleanFifty{X}", f(acc("clean", len(se) - 1)))
        V(f"AccNoisyTen{X}", f(acc("comb_0.1", i1)))
        V(f"AccNoisyClean{X}", f(acc("comb_0.1", 0)))
        V(f"AccNoisyTwenty{X}", f(acc("comb_0.2", i2)))
        V(f"AccNoisyFifty{X}", f(acc("comb_0.2", len(se) - 1)))
        V(f"AccNoisyTenTwenty{X}", f(acc("comb_0.1", i2)))
        for arm, nm in (("dropout_0.1", "DropLow"), ("dropout_0.3", "DropHigh"), ("wd_x5", "Wd"),
                        ("dropout_0.1_comb_0.1", "DropNoise"), ("act_0.2", "ActTwenty")):
            if arm in sm:
                V(f"Arm{nm}Clean{X}", f(acc(arm, 0)))
                V(f"Arm{nm}Ten{X}", f(acc(arm, i1)))
                V(f"Arm{nm}Twenty{X}", f(acc(arm, i2)))
        V(f"DegW{X}", f(h["S4"]["weight_degradation"], 2))
        V(f"DegA{X}", f(h["S4"]["activation_degradation"], 2))
        best = max(h["S3"]["per_baseline"].items(), key=lambda kv: kv[1]["base_mean"])
        V(f"BestBase{X}", ARM_LABEL[best[0]])
        VCI(f"CIBest{X}", best[1])
        for b, d in h["S3"]["per_baseline"].items():
            VCI(f"CIS{X}{BASE_MACRO[b]}", d)
        x = c["crossover"]
        V(f"Star{X}", f"{x['point']['sigma_star']:g}")
        V(f"StarLo{X}", f"{x['sigma_star']['ci_low']:g}")
        V(f"StarHi{X}", f"{x['sigma_star']['ci_high']:g}")
        V(f"StarAcc{X}", f(x["point"]["accuracy_at_star"]))
        V(f"StarInterval{X}", "an interval" if x["point"]["feasible_is_interval"] else "not an interval")
        VCI(f"CISave{X}", x["saving"], 3)
        sc = {r["name"]: r for r in x["sensitivity"] if r["name"] != "grid"}
        for nm in ("digital_bits_8", "digital_bits_4", "low_saving", "high_saving"):
            r = sc.get(nm)
            V(f"Save{nm.replace('_', '').replace('8', 'Eight').replace('4', 'Four')}{X}",
              f(r["saving"]["estimate"], 3) if r and r["saving"] else "n/a")
        th = x["thermal"]
        V(f"ThermalLo{X}", f(min(t["estimate"] for t in th), 3))
        V(f"ThermalHi{X}", f(max(t["estimate"] for t in th), 3))
        fr = x["fraction_admissible_grid_reaching_threshold"]
        V(f"GridFrac{X}", f(100 * fr, 0) if fr is not None else "n/a")
        ut = {u["lambda"]: u["sigma_star"] for u in x["utility"]}
        V(f"UtilFive{X}", f"{ut.get(5.0, float('nan')):g}")
        V(f"UtilTwenty{X}", f"{ut.get(20.0, float('nan')):g}")
        V(f"UtilFifty{X}", f"{ut.get(50.0, float('nan')):g}")
        o = c["overhead_cpu"]
        VCI(f"CITrainOv{X}", o["train_increase_pct"], 0)
        VCI(f"CIEvalOv{X}", o["eval_increase_pct"], 0)
        al = sm["comb_0.1"].get("allocation")
        if al:
            for p in ("global", "sensitivity", "aptc"):
                V(f"Alloc{p.capitalize()}{X}", f(al[p]["saving"], 3))
                V(f"AllocOk{p.capitalize()}{X}", f(100 * al[p]["within_budget_v2"], 0))
                V(f"AllocLoss{p.capitalize()}{X}", f(al[p]["loss_v2_pp"], 2))
        gv = sm["comb_0.1"]
        V(f"GradRatio{X}", f(gv["grad_var_noise"] / gv["grad_var_sampling"], 2) if gv["grad_var_sampling"] else "n/a")
        V(f"UpdClean{X}", f(sm["clean"]["mean_update_ratio"] * 1e3, 2))
        V(f"UpdNoisy{X}", f(sm["comb_0.1"]["mean_update_ratio"] * 1e3, 2))
        r = an.get("replication", {}).get(cell)
        if r:
            for key in ("H7", "S1", "S2"):
                VCI(f"RepCI{X}{HNAME[key]}", r[key])
                V(f"RepOut{X}{HNAME[key]}", WORD[r[key]["outcome"]])
        # error-model transfer: accuracy gain of the noise-trained network under bit flips 1e-3 and 4-bit PTQ
        bf = cfg["noise"]["bitflip_rates"].index(0.001)
        pq = cfg["noise"]["ptq_bits"].index(4)
        V(f"FlipClean{X}", f(sm["clean"]["bitflip"]["mean"][bf]))
        V(f"FlipNoisy{X}", f(sm["comb_0.1"]["bitflip"]["mean"][bf]))
        V(f"FlipQat{X}", f(sm["qat_4bit"]["bitflip"]["mean"][bf]))
        V(f"PtqClean{X}", f(sm["clean"]["ptq"]["mean"][pq]))
        V(f"PtqNoisy{X}", f(sm["comb_0.1"]["ptq"]["mean"][pq]))
        V(f"PtqQat{X}", f(sm["qat_4bit"]["ptq"]["mean"][pq]))
        V(f"UniGapClean{X}", f(sm["clean"]["uniform_combined"]["mean"][i2] - sm["clean"]["gauss_combined"]["mean"][i2], 2))
    e = an.get("energy", {})
    V("EnergyValid", "valid" if e.get("valid") else "not valid")
    blocks = e.get("blocks") or []
    V("BlocksValid", sum(1 for b in blocks if b.get("valid")))
    V("Blocks", len(blocks))
    V("BlockCVMax", f(max([b["reference_cv"] for b in blocks]), 3) if blocks else "n/a")
    V("IdleW", f(sum(b["idle_w"] for b in blocks) / len(blocks)) if blocks else "n/a")
    for cell, d in (e.get("cells") or {}).items():
        X = SHORT[cell]
        for kind in ("train", "infer"):
            K = kind.capitalize()
            V(f"EJ{K}Clean{X}", f(d[f"{kind}_j_clean"], 3))
            V(f"EJ{K}Noisy{X}", f(d[f"{kind}_j_noisy"], 3))
            VCI(f"CIEJ{K}{X}", d[f"{kind}_j_increase_pct"], 0)
            VCI(f"CIECpu{K}{X}", d[f"{kind}_cpu_increase_pct"], 0)
        V(f"ENoiseOnly{X}", f(d["noise_only_j"], 3))
        V(f"ENoiseShare{X}", f(100 * d["noise_only_j"] / max(d["train_j_noisy"] - d["train_j_clean"], 1e-12), 0))
    for cell, d in an.get("separation", {}).items():
        X = SHORT[cell]
        V(f"SepBayes{X}", f(100 * d["bayes"]))
        V(f"SepClean{X}", f(d["clean"]["clean"]))
        V(f"SepCleanTen{X}", f(d["clean"]["at_h7"]))
        V(f"SepNoisyTen{X}", f(d["comb_0.1"]["at_h7"]))
    p = an["cells"].get(cfg["analysis"]["primary_cell"])
    V("Verdict", WORD.get(p["hypotheses"]["H7"]["outcome"], "n/a") if p else "n/a")
    if sealed:
        for cell, arms in sealed.get("confirmatory", {}).items():
            X = SHORT.get(cell)
            if X and "clean" in arms and "comb_0.1" in arms:
                V(f"TestClean{X}", f(arms["clean"]["none@0.0"]["mean"]))
                V(f"TestNoisyTen{X}", f(arms["comb_0.1"]["combined@0.1"]["mean"]))
                V(f"TestCleanTen{X}", f(arms["clean"]["combined@0.1"]["mean"]))
    bad = [line for line in v[1:] if any(ch.isdigit() for ch in line.split("}")[0])]
    if bad:
        raise SystemExit(f"macro names with digits: {bad[:3]}")
    (HERE / "values.tex").write_text("\n".join(v) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ tables
    tabs = HERE / "tables"
    tabs.mkdir(exist_ok=True)
    rows = []
    for cell in cells:
        cc, c = cfg["cells"][cell], an["cells"][cell]
        dc, mc, tc = cc["data"], cc["model"], cc["train"]
        model = (f"MLP {c['data'].get('task') and ''}{mc['hidden']}-{mc['hidden']}" if mc["kind"] == "mlp"
                 else f"CNN {mc['c1']}/{mc['c2']}/{mc['hidden']}")
        bayes = c["data"].get("bayes_test_accuracy")
        rows.append([NAME[cell], model, f"{c['n_parameters']:,}", f"{dc['n_train']:,}", f"{dc['n_val']:,}",
                     str(tc["steps"]), str(tc["batch"]), str(cc["eval"]["draws"]),
                     md(100 * bayes) if bayes is not None else "n/a"])
    tabular(tabs / "design.tex", "The four cells. Every arm of a cell uses the same network, data, optimiser, schedule, initial weights and minibatches. Draws: noise draws per evaluation setting.",
            "tab:design", "@{}lllrrrrrr@{}", ["Cell", "Network", "Parameters", "Train", "Validation", "Steps", "Batch",
                                                "Draws", "Bayes acc.\\ (\\%)"], rows, wide=True)
    rows = []
    for cell in cells:
        h, X = an["cells"][cell]["hypotheses"], SHORT[cell]
        cell_rows = [NAME[cell] + f" ({100 * an['cells'][cell]['level']:g}\\%)"]
        for key in ("H7", "S1", "S2", "S4", "S6", "S7"):
            d = h[key]
            cell_rows.append(f"{ci(d, 3 if key in ('S6', 'S7') else 1)} \\emph{{{WORD[d['outcome']]}}}")
        cell_rows.append(f"\\emph{{{WORD[h['S3']['outcome']]}}}")
        cell_rows.append(f"{ci(h['S5'], 0) if 'ci_low' in h['S5'] else 'n/a'} \\emph{{{WORD[h['S5']['outcome']]}}}")
        rows.append(cell_rows)
    tabular(tabs / "hypotheses.tex", "Preregistered outcomes: estimate, paired bootstrap interval over seeds (95\\% on the primary cell C, 98.75\\% elsewhere) and classification. H7, S1, S2 and S4 in accuracy points; S6 and S7 in modelled saving (fraction of $E_0$, PROXY); S5 in per cent of measured energy per training step.",
            "tab:hypotheses", "@{}lllllllll@{}", ["Cell", "H7", "S1", "S2", "S4", "S6", "S7", "S3", "S5"], rows, wide=True)
    bf = cfg["noise"]["bitflip_rates"].index(0.001)
    pq = cfg["noise"]["ptq_bits"].index(4)
    for cell in cells:
        sm = an["cells"][cell]["summary"]
        rows = []
        for arm in conf["arms"]:
            d = sm[arm]
            g = d["gauss_combined"]["mean"]
            rows.append([ARM_LABEL[arm], md(g[0]), md(g[i1]), md(g[i2]), md(g[se.index(0.3)]), md(g[-1]),
                         md(d["gauss_weight"]["mean"][i2]), md(d["gauss_activation"]["mean"][i2]),
                         md(d["bitflip"]["mean"][bf]), md(d["ptq"]["mean"][pq]),
                         f"{1e3 * d['train_cpu_per_step']:.2f}"])
        tabular(tabs / f"arms_{cell}.tex",
                f"{NAME[cell]}: validation accuracy (\\%, mean over \\VSeeds{{}} seeds) of every arm under combined noise at 0, 0.1, 0.2, 0.3 and 0.5, weight-only and activation-only noise at 0.2, int8 bit flips at $10^{{-3}}$ per bit and 4-bit post-training quantization; CPU milliseconds per training step (parallel runs).",
                f"tab:arms{SHORT[cell]}", "@{}lrrrrrrrrrr@{}",
                ["Arm", "0", "0.1", "0.2", "0.3", "0.5", "W 0.2", "A 0.2", "flips", "4-bit", "ms/step"], rows, wide=True)
    rows = []
    for cell in cells:
        x = an["cells"][cell]["crossover"]
        sc = {r["name"]: r for r in x["sensitivity"] if r["name"] != "grid"}
        g = lambda nm: md(sc[nm]["saving"]["estimate"], 3) if sc.get(nm) and sc[nm]["saving"] else "n/a"
        ut = {u["lambda"]: u["sigma_star"] for u in x["utility"]}
        fr = x["fraction_admissible_grid_reaching_threshold"]
        rows.append([NAME[cell], f"{x['point']['sigma_star']:g} [{x['sigma_star']['ci_low']:g}, {x['sigma_star']['ci_high']:g}]",
                     md(x["point"]["accuracy_at_star"]), cimd(x["saving"], 3), g("digital_bits_8"), g("digital_bits_4"),
                     g("high_saving"), f"{md(min(t['estimate'] for t in x['thermal']), 2)} to {md(max(t['estimate'] for t in x['thermal']), 2)}",
                     md(100 * fr, 0) if fr is not None else "n/a", f"{ut.get(5.0):g} / {ut.get(20.0):g} / {ut.get(50.0):g}"])
    tabular(tabs / "crossover.tex", "The constrained crossover $\\sigma^*$ (largest evaluation noise whose deployed accuracy stays within one point of the noise-free network), its accuracy on V2, and the MODELLED saving at it: default proxy with interval, the two digital-bits scenarios, the high-saving scenario, the thermal form over $\\sigma_\\mathrm{ref}\\in\\{0.01,0.03,0.1\\}$, and the share of admissible grid pairs whose saving interval clears 0.10. Last column: utility crossover for $\\lambda=5$, 20 and 50 points per $E_0$.",
            "tab:crossover", "@{}llrlrrrlrl@{}", ["Cell", "$\\sigma^*$", "Acc.", "Default", "8-bit", "4-bit", "High", "Thermal",
                                                  "Grid \\%", "$\\sigma^*_\\lambda$"], rows, wide=True)
    if e.get("valid") and e.get("cells"):
        rows = []
        for cell, d in e["cells"].items():
            for kind, lab in (("train", "training step"), ("infer", "validation pass")):
                rows.append([NAME[cell], lab, md(d[f"{kind}_j_clean"], 3), md(d[f"{kind}_j_noisy"], 3),
                             cimd(d[f"{kind}_j_increase_pct"], 0), cimd(d[f"{kind}_cpu_increase_pct"], 0)])
            rows.append([NAME[cell], "noise generation only", "", md(d["noise_only_j"], 3), "", ""])
        tabular(tabs / "energy.tex", f"Measured CPU package energy (net of idle) per unit of work, noise-free against combined noise at 0.1, from the \\VBlocksValid{{}} valid blocks of the energy session; increase with 98.75\\% interval over blocks, in energy and in CPU time.",
                "tab:energy", "@{}llrrll@{}", ["Cell", "Unit", "J, noise-free", "J, noisy", "Energy +\\%", "CPU time +\\%"], rows)
    else:
        (tabs / "energy.tex").write_text("% no valid energy session\n", encoding="utf-8")
    rows = []
    for cell in cells:
        sm = an["cells"][cell]["summary"]
        for arm in cfg["aptc"]["arms"]:
            al = sm.get(arm, {}).get("allocation")
            if not al:
                continue
            for pl in ("global", "sensitivity", "aptc"):
                rows.append([NAME[cell] if arm == cfg["aptc"]["arms"][0] and pl == "global" else "",
                             ARM_LABEL[arm] if pl == "global" else "", pl,
                             ", ".join(f"{s:.2f}" for s in al[pl]["sigmas"]), md(al[pl]["saving"], 3),
                             md(al[pl]["loss_v2_pp"], 2), md(100 * al[pl]["within_budget_v2"], 0)])
    tabular(tabs / "allocation.tex", "Precision allocations (budget one point on V1): mean per-layer noise level over seeds, MODELLED saving (default proxy, MAC-weighted), accuracy loss on V2 with fresh noise, and the share of seeds within budget on V2.",
            "tab:allocation", "@{}lllllrr@{}", ["Cell", "Trained", "Plan", "$\\bar\\sigma_l$ per layer", "Saving", "V2 loss", "\\% ok"], rows, wide=True)
    rows = []
    for cell in cells:
        r = an.get("replication", {}).get(cell)
        if r:
            h = an["cells"][cell]["hypotheses"]
            rows.append([NAME[cell]] + [f"{ci(h[k])} \\emph{{{WORD[h[k]['outcome']]}}}" for k in ("H7", "S1", "S2")]
                        + [f"{ci(r[k])} \\emph{{{WORD[r[k]['outcome']]}}}" for k in ("H7", "S1", "S2")])
    tabular(tabs / "replication.tex", "H7, S1 and S2 on the confirmatory seeds (0 to 9) and on fresh replication seeds (100 to 109).",
            "tab:replication", "@{}lllllll@{}", ["Cell", "H7", "S1", "S2", "H7 rep.", "S1 rep.", "S2 rep."], rows, wide=True)
    rows = []
    for cell in cells:
        arms = sealed.get("confirmatory", {}).get(cell, {})
        if "clean" in arms:
            g = lambda a, k: md(arms[a][k]["mean"]) if a in arms and k in arms[a] else "n/a"
            rows.append([NAME[cell], g("clean", "none@0.0"), g("clean", "combined@0.1"), g("comb_0.1", "none@0.0"),
                         g("comb_0.1", "combined@0.1"), g("comb_0.2", "combined@0.2")])
    if rows:
        tabular(tabs / "test.tex", "Sealed test sets, read once after the analysis was written: accuracy (\\%, mean over seeds) of the noise-free network clean and at noise 0.1, the network trained at 0.1 clean and at 0.1, and the network trained at 0.2 at 0.2.",
                "tab:test", "@{}lrrrrr@{}", ["Cell", "free, 0", "free, 0.1", "0.1, 0", "0.1, 0.1", "0.2, 0.2"], rows)
    else:
        (tabs / "test.tex").write_text("% test set not unsealed\n", encoding="utf-8")
    rows = []
    for cell, d in an.get("separation", {}).items():
        rows.append([NAME[cell], f"{d['radius']:g}", md(100 * d["bayes"]), md(d["clean"]["clean"]), md(d["clean"]["at_h7"]),
                     md(d["comb_0.1"]["clean"]), md(d["comb_0.1"]["at_h7"]), md(d["comb_0.2"]["at_h7"])])
    tabular(tabs / "separation.tex", "Exploratory: class separation. Mixtures with class-mean radius 2, 3 (the confirmatory cell) and 4; accuracy (\\%) of the noise-free network and of networks trained at 0.1 and 0.2, clean and at noise 0.1.",
            "tab:separation", "@{}lrrrrrrr@{}", ["Mixture", "Radius", "Bayes", "free, 0", "free, 0.1", "0.1, 0", "0.1, 0.1", "0.2, 0.1"], rows)

    # ------------------------------------------------------------------ figures and results.tex
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    have = set()
    for n, (slug, _, _) in FIGS.items():
        src = FIGDIR / f"GAI-007_fig{n:02d}_{slug}.pdf"
        if src.exists():
            shutil.copy2(src, figdir / src.name)
            png = src.with_suffix(".png")
            if png.exists():
                shutil.copy2(png, figdir / png.name)
            have.add(n)

    def fig(n):
        if n not in have:
            return ""
        slug, width, cap = FIGS[n]
        env = "figure*" if width == "full" else "figure"
        w = "\\textwidth" if width == "full" else "\\NarrowFigWidth"
        return (f"\\begin{{{env}}}[!t]\n\\centering\n\\includegraphics[width={w}]{{figures/GAI-007_fig{n:02d}_{slug}.pdf}}\n"
                f"\\caption{{{cap}}}\n\\label{{fig:fig{n:02d}}}\n\\end{{{env}}}\n")

    (HERE / "figures_support.tex").write_text("% Generated by paper/generate.py.\n" + "".join(fig(n) for n in SUPPORT),
                                              encoding="utf-8")
    out = ["% Generated by paper/generate.py from analysis.json. Never edit by hand.", ""]
    out.append("\\subsection{Runs and the energy session}")
    ev = ("The energy session was valid: \\VBlocksValid{} of \\VBlocks{} blocks passed both gates, with a largest reference variation of \\VBlockCVMax{}."
          if e.get("valid") else "No valid energy session exists, so S5 is measurement-limited and no joule appears in these results.")
    out.append(f"All \\VConfRuns{{}} confirmatory, \\VRepRuns{{}} replication and \\VSepRuns{{}} exploratory runs finished; \\VFailed{{}} failed with an error. {ev}")
    out.append("\\subsection{Preregistered outcomes}")
    parts = []
    for cell in cells:
        X, h = SHORT[cell], an["cells"][cell]["hypotheses"]
        parts.append(f"On {NAME[cell]}, the network trained and evaluated at noise 0.1 reached \\VAccNoisyTen{X}\\,\\% against the noise-free network's clean \\VAccClean{X}\\,\\%, a difference of \\VPt{X}Hseven{{}} points \\VInt{X}Hseven{{}} (H7 {WORD[h['H7']['outcome']]}). "
                     f"Under the same noise the noise-free network reached \\VAccCleanTen{X}\\,\\%, so noise-aware training changed accuracy under noise by \\VPt{X}Sone{{}} points \\VInt{X}Sone{{}} (S1 {WORD[h['S1']['outcome']]}).")
    out.append(" ".join(parts) + " Table~\\ref{tab:hypotheses} collects every preregistered outcome. The repository verdict, H7 on the primary cell C, is \\textbf{\\VVerdict}.")
    out.append("\\input{tables/hypotheses.tex}")
    out += [fig(1), fig(3)]
    out.append("\\subsection{The accuracy surface}")
    out.append("Figure~\\ref{fig:fig01} shows accuracy against evaluation noise, Figure~\\ref{fig:fig02} against training noise, and Figure~\\ref{fig:fig03} the full surface. Tables~\\ref{tab:armsMoons} to~\\ref{tab:armsCifar} list every arm. Figure~\\ref{fig:fig04} separates clean accuracy, accuracy at the training noise, and the noise-free network at the same noise.")
    for cell in cells:
        out.append(f"\\input{{tables/arms_{cell}.tex}}")
    out += [fig(2), fig(4)]
    out.append("\\subsection{Regularisation and post-hoc baselines}")
    parts = []
    for cell in cells:
        X, h = SHORT[cell], an["cells"][cell]["hypotheses"]
        parts.append(f"{NAME[cell]}: S3 {WORD[h['S3']['outcome']]}; the strongest baseline under noise 0.1 was {{\\VBestBase{X}}}, and noise-aware training differed from it by \\VCIBest{X}{{}} points.")
    out.append("Figures~\\ref{fig:fig06} and~\\ref{fig:fig07} compare noise-aware training with every baseline under combined evaluation noise. " + " ".join(parts))
    out += [fig(6), fig(7)]
    out.append("\\subsection{Weight against activation noise}")
    parts = [f"{NAME[c]}: loss at 0.1 of \\VDegW{SHORT[c]}{{}} points under weight noise and \\VDegA{SHORT[c]}{{}} under activation noise (S4 {WORD[an['cells'][c]['hypotheses']['S4']['outcome']]})" for c in cells]
    out.append("For the noise-free network evaluated at 0.1: " + "; ".join(parts) + ". Figure~\\ref{fig:fig05} shows all three modes.")
    out.append(fig(5))
    out.append("\\subsection{Other error models}")
    parts = [f"{NAME[c]}: \\VFlipClean{SHORT[c]}, \\VFlipNoisy{SHORT[c]} and \\VFlipQat{SHORT[c]}\\,\\%" for c in cells]
    out.append("Under int8 bit flips at $10^{-3}$ per bit, the noise-free, noise-trained (0.1) and 4-bit QAT networks reached " + "; ".join(parts) + ". Figure~\\ref{fig:fig16} shows the bit-flip grid and the difference between uniform and Gaussian noise of the same variance.")
    out.append("\\subsection{The cost of simulated noise}")
    parts = [f"{NAME[c]}: \\VPtTrainOv{SHORT[c]}\\,\\% \\VIntTrainOv{SHORT[c]}{{}} per training step and \\VPtEvalOv{SHORT[c]}\\,\\% \\VIntEvalOv{SHORT[c]}{{}} per validation pass" for c in cells]
    out.append("In the parallel confirmatory runs, combined noise at 0.1 changed the time per unit of work by " + "; ".join(parts) + ".")
    if e.get("valid") and e.get("cells"):
        parts = []
        for cell in e["cells"]:
            X = SHORT[cell]
            parts.append(f"On {NAME[cell]}, a noise-free training step used \\VEJTrainClean{X}~J and a noisy one \\VEJTrainNoisy{X}~J, an increase of \\VPtEJTrain{X}\\,\\% \\VIntEJTrain{X}{{}} (S5 {WORD[an['cells'][cell]['hypotheses']['S5']['outcome']]}); a validation pass rose by \\VPtEJInfer{X}\\,\\% \\VIntEJInfer{X}, and generating the noise alone took \\VENoiseOnly{X}~J per step.")
        out.append("The separate energy session covered Levels B and C, so S5 stays measurement-limited on the two Level A cells. " + " ".join(parts) + " Table~\\ref{tab:energy} lists every unit and Figure~\\ref{fig:fig08} shows both views.")
        out.append("\\input{tables/energy.tex}")
    out += [fig(8), fig(10)]
    out.append("\\subsection{The modelled crossover}")
    parts = [f"{NAME[c]}: $\\sigma^*=\\VStar{SHORT[c]}$ [\\VStarLo{SHORT[c]}, \\VStarHi{SHORT[c]}], modelled saving \\VPtSave{SHORT[c]}{{}} \\VIntSave{SHORT[c]}{{}} (S6 {WORD[an['cells'][c]['hypotheses']['S6']['outcome']]})" for c in cells]
    out.append("Under the preregistered constraint (one point of accuracy), the crossover and the default proxy's saving at it were: " + "; ".join(parts) + ". These savings are MODELLED, not measured. Table~\\ref{tab:crossover} reports the other scenarios, Figure~\\ref{fig:fig13} the crossover, Figure~\\ref{fig:fig12} the sensitivity grid and Figure~\\ref{fig:fig11} the proxy itself.")
    out.append("\\input{tables/crossover.tex}")
    out += [fig(13), fig(12), fig(11)]
    out.append("\\subsection{Layer-wise precision allocation}")
    parts = [f"{NAME[c]}: global \\VAllocGlobal{SHORT[c]}, APTC \\VAllocAptc{SHORT[c]}, difference \\VCI{SHORT[c]}Sseven{{}} (S7 {WORD[an['cells'][c]['hypotheses']['S7']['outcome']]}), within budget on V2 for \\VAllocOkGlobal{SHORT[c]}\\,\\% and \\VAllocOkAptc{SHORT[c]}\\,\\% of seeds" for c in cells if "S7" in an["cells"][c]["hypotheses"]]
    out.append("On the network trained at 0.1, the modelled savings of the global allocation and of APTC were: " + "; ".join(parts) + ". Table~\\ref{tab:allocation} lists every allocation and Figure~\\ref{fig:fig15} compares them.")
    out.append("\\input{tables/allocation.tex}")
    out.append(fig(15))
    out.append("\\subsection{Replication, separation and the sealed test sets}")
    out.append("The replication repeated H7, S1 and S2 on \\VRepSeeds{} fresh seeds (Table~\\ref{tab:replication}, Figure~\\ref{fig:fig17}). The exploratory separation stage is in Table~\\ref{tab:separation}. The sealed test sets, read once after the analysis, are in Table~\\ref{tab:test}; they enter no decision.")
    out += ["\\input{tables/replication.tex}", "\\input{tables/separation.tex}", "\\input{tables/test.tex}",
            "\\SupportFigures{support}"]
    (HERE / "results.tex").write_text("\n\n".join(x for x in out if x) + "\n", encoding="utf-8")
    results_md(cfg, an, sealed, cells, sha)
    print("wrote values.tex, results.tex, tables/, figures/ and RESULTS.md")


def results_md(cfg, an, sealed, cells, sha):
    se = cfg["noise"]["sigma_eval"]
    i1 = se.index(0.1)
    L = ["# Results: GAI-007 NoiseCoin", "", "Generated by `paper/generate.py` from `results/processed/analysis.json`. Do not edit by hand.", "",
         f"Preregistration sha256 `{sha}`, frozen 2026-12-10.", "", "## Verdict", ""]
    p = an["cells"].get(cfg["analysis"]["primary_cell"])
    if p:
        h = p["hypotheses"]["H7"]
        L.append(f"- H7 on the primary cell (CIFAR-10): **{h['outcome']}**. A(0.1, 0.1) - A(0, 0) = {cimd(h)} points (95% paired bootstrap; threshold -1).")
    e = an.get("energy", {})
    L.append(f"- Energy session: {'valid' if e.get('valid') else 'not valid'} ({e.get('valid_block_fraction')} of blocks valid; label {e.get('label')}).")
    L.append("- The energy proxy is a MODELLED ENERGY PROXY, NOT PHYSICALLY MEASURED; every saving below that uses it says so.")
    L += ["", "## Preregistered outcomes", "", "| Cell | H7 | S1 | S2 | S3 | S4 | S5 | S6 (proxy) | S7 (proxy) |", "|---|---|---|---|---|---|---|---|---|"]
    for cell in cells:
        h = an["cells"][cell]["hypotheses"]
        cell_ = lambda k, nd=1: f"{cimd(h[k], nd) if 'ci_low' in h[k] else ''} {h[k]['outcome']}".strip()
        L.append(f"| {NAME[cell]} | {cell_('H7')} | {cell_('S1')} | {cell_('S2')} | {h['S3']['outcome']} | {cell_('S4')} | "
                 f"{cell_('S5', 0)} | {cell_('S6', 3)} | {cell_('S7', 3) if 'S7' in h else 'n/a'} |")
    L += ["", "Intervals: 95% on cell C, 98.75% elsewhere, paired bootstrap over 10 seeds. Accuracy in points; S5 in per cent of measured energy per training step; S6 and S7 in modelled saving (fraction of E0).", "",
          "## Accuracy surface (combined noise, mean over seeds, %)", ""]
    for cell in cells:
        x = an["cells"][cell]
        L += [f"### {NAME[cell]}", "", "| sigma_train \\ sigma_eval | " + " | ".join(f"{s:g}" for s in se) + " |",
              "|---|" + "---|" * len(se)]
        for arm, st in zip(x["crossover"]["train_arms"], cfg["noise"]["sigma_train"]):
            L.append(f"| {st:g} | " + " | ".join(md(m) for m in x["summary"][arm]["gauss_combined"]["mean"]) + " |")
        L.append("")
    L += ["## Baselines under combined noise 0.1 (mean over seeds, %)", "", "| Arm | " + " | ".join(NAME[c] for c in cells) + " |",
          "|---|" + "---|" * len(cells)]
    for arm in cfg["stages"]["confirmatory"]["arms"]:
        L.append(f"| {ARM_LABEL[arm].replace('$', '').replace(chr(92) + 'times', 'x')} | " +
                 " | ".join(md(an["cells"][c]["summary"][arm]["gauss_combined"]["mean"][i1]) for c in cells) + " |")
    L += ["", "## Crossover (constrained, delta = 1 point) and modelled saving (PROXY)", "",
          "| Cell | sigma* [95% / 98.75%] | accuracy at sigma* | default saving | digital 8-bit | thermal range |", "|---|---|---|---|---|---|"]
    for cell in cells:
        x = an["cells"][cell]["crossover"]
        sc = {r["name"]: r for r in x["sensitivity"] if r["name"] != "grid"}
        L.append(f"| {NAME[cell]} | {x['point']['sigma_star']:g} [{x['sigma_star']['ci_low']:g}, {x['sigma_star']['ci_high']:g}] | "
                 f"{md(x['point']['accuracy_at_star'])} | {cimd(x['saving'], 3)} | {md(sc['digital_bits_8']['saving']['estimate'], 3)} | "
                 f"{md(min(t['estimate'] for t in x['thermal']), 2)} to {md(max(t['estimate'] for t in x['thermal']), 2)} |")
    if e.get("valid") and e.get("cells"):
        L += ["", "## Measured energy (CPU package, net of idle)", "", "| Cell | Unit | J noise-free | J noisy (0.1) | increase % |", "|---|---|---|---|---|"]
        for cell, d in e["cells"].items():
            for kind in ("train", "infer"):
                L.append(f"| {NAME[cell]} | {kind} | {md(d[f'{kind}_j_clean'], 4)} | {md(d[f'{kind}_j_noisy'], 4)} | {cimd(d[f'{kind}_j_increase_pct'], 0)} |")
    L += ["", "## Replication (fresh seeds)", "", "| Cell | H7 | S1 | S2 |", "|---|---|---|---|"]
    for cell, r in an.get("replication", {}).items():
        L.append(f"| {NAME[cell]} | {cimd(r['H7'])} {r['H7']['outcome']} | {cimd(r['S1'])} {r['S1']['outcome']} | {cimd(r['S2'])} {r['S2']['outcome']} |")
    L += ["", "## Negative or unexpected findings", ""]
    for cell in cells:
        for k, d in an["cells"][cell]["hypotheses"].items():
            if d["outcome"] != "SUPPORTED":
                L.append(f"- {NAME[cell]}: {k} {d['outcome']}" + (f" ({cimd(d, 3 if k in ('S6', 'S7') else 1)})" if "ci_low" in d else "") + ".")
        for b, d in an["cells"][cell]["hypotheses"]["S3"]["per_baseline"].items():
            if d["outcome"] != "SUPPORTED":
                L.append(f"- {NAME[cell]}: noise-aware training against {ARM_LABEL[b].replace('$', '').replace(chr(92) + 'times', 'x')} under noise 0.1: {cimd(d)} {d['outcome']}.")
    L.append("- On a digital CPU, simulated noise can only add cost (Proposition 4); no physical energy saving is claimed.")
    L += ["", "## Failed runs", ""]
    L.append("- None. Every planned run finished." if not an["failed_runs"] else "\n".join(f"- {r}" for r in an["failed_runs"]))
    L += ["", "## Deviations from the preregistration", ""]
    dev = ROOT / "results" / "DEVIATIONS.md"
    L.append(dev.read_text(encoding="utf-8").split("\n", 1)[1].strip() if dev.exists() else "None.")
    (ROOT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
