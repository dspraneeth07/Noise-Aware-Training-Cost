<div align="center">

<img src="assets/logo.svg" width="116" alt="NoiseCoin logo">

<h1>Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy</h1>

<p><em>Does a network trained under multiplicative operand noise keep its accuracy under noisy computation, and does tolerating that noise buy anything once its cost is counted? A preregistered CPU study.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="#preregistration"><img src="https://img.shields.io/badge/Preregistered-SHA--256-6f42c1" alt="Preregistered: SHA-256"></a>
<a href="tests/"><img src="https://img.shields.io/badge/Tests-29%20passing-2ea44f" alt="Tests: 29 passing"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#overview">Overview</a> &nbsp;|&nbsp; <a href="#methodology">Methodology</a> &nbsp;|&nbsp; <a href="#main-results">Results</a> &nbsp;|&nbsp; <a href="#installation">Installation</a> &nbsp;|&nbsp; <a href="#reproducing-the-results">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-structure">Structure</a> &nbsp;|&nbsp; <a href="#researcher">Researcher</a> &nbsp;|&nbsp; <a href="#citation">Citation</a></p>

</div>

---

## Overview

Analog, in-memory and voltage-scaled hardware trade exactness for energy. A network that tolerates their errors could run more cheaply, and training with injected noise is the usual way to make it tolerant.

This repository measures the whole accuracy surface over training and evaluation noise, compares noise-aware training with seven regularisation, post-hoc and precision baselines, prices the cost of simulating noise on a CPU, and places the accuracy-energy crossover under a declared energy proxy that is labelled as a model and audited for its admissible domain.

The Python package is `noisecoin` (project name **NoiseCoin**).

## Methodology

| | |
|:--|:--|
| **Cells** | Two-moons and a ten-class Gaussian mixture with known Bayes classifiers (MLPs), an MLP on MNIST and a CNN on CIFAR-10 |
| **Noise** | Multiplicative Gaussian noise on every weight and layer input (weight, activation, combined), uniform noise of matched variance, int8 bit flips and post-training quantization |
| **Arms** | 22 per cell: noise-free, 21 noise-aware settings and baselines (dropout, weight decay, longer training, SWA, small batch, 4-bit QAT) |
| **Seeds** | 10 confirmatory seeds, 10 fresh replication seeds |
| **Energy** | CPU time and RAPL CPU package energy measured; every saving comes from the declared proxy E(s) = E0[1 - k ln(1 + s/s0)] and is labelled as modelled |

## Main results

- **The central hypothesis was refuted on CIFAR-10**: at noise 0.1 the noise-trained CNN lost 1.9 points [-2.3, -1.5] against noise-free training, against a one-point tolerance. It held on the three smaller tasks.
- Noise-aware training beat the noise-free network under the same noise on CIFAR-10 (1.1 points at 0.1, 5.3 points at 0.2).
- **Dropout and weight decay matched or beat it at noise 0.1 on every task**; noise-aware training led only at larger noise.
- Simulating noise added 30% to the CPU time of a CIFAR-10 training step and, in a quiet measurement session, 25% [19, 30] to its CPU package energy. The modelled crossover lies at noise 0.05 on CIFAR-10 with a saving of 0.061 of the noise-free energy.
- A greedy layer-wise precision allocation raised the modelled saving but broke its accuracy budget on held-out data for 9 of 10 CIFAR-10 seeds.

<p align="center"><img src="assets/GAI-007_fig01_accuracy-vs-eval-noise.png" width="86%" alt="Validation accuracy against evaluation noise for networks trained without noise and with combined noise at 0.05, 0.1 and 0.2."></p>
<p align="center"><sub>Validation accuracy against evaluation noise for networks trained without noise and with combined noise at 0.05, 0.1 and 0.2.</sub></p>

## Tech stack

| | |
|:--|:--|
| **Language** | Python 3.14 |
| **Numerical computing** | NumPy, SciPy |
| **Deep learning** | PyTorch, CPU build |
| **Energy measurement** | Intel RAPL package energy, read through the Windows Energy Meter Interface or Linux sysfs, accepted only after a load-response test |
| **Plotting** | matplotlib |
| **Configuration** | PyYAML |
| **Testing** | pytest |
| **Reproducibility** | SHA-256 hashed preregistration, fixed seeds and pinned package versions |

## Installation

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Everything runs on a CPU (PyTorch in CPU mode). The tests and the re-analysis take minutes. The 1060 runs took about ten hours with 8 parallel workers on a 24-core laptop; MNIST and CIFAR-10 are downloaded once and checked against MD5 hashes.

```bash
git clone https://github.com/dspraneeth07/noise-aware-training-cost.git
cd noise-aware-training-cost
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Every block starts from the repository root. These steps need no energy sensor, no GPU and no new training: the
analysis is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(29 tests)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
python verify_preregistration.py
```

**3. Preregistered analysis of the saved runs** <sub>(about a minute; recomputes every comparison, interval and classification)</sub>

```bash
cd src
python -m noisecoin.cli analyze
```

## Running the experiment again

A new run follows the same frozen protocol and decision rules, and refuses to start if the preregistration or its
configuration has changed. Measured quantities such as energy and timing depend on the machine, so a new run gives new
values for them.

**Smoke run of the whole pipeline (a few minutes, supports no claim)**

```bash
cd src
python -m noisecoin.cli smoke
```

**Confirmatory, replication and separation runs**

```bash
cd src
python -m noisecoin.cli run --stage confirmatory
python -m noisecoin.cli run --stage replication
python -m noisecoin.cli run --stage separation
```

**Energy session, analysis and the sealed test sets**

```bash
cd src
python -m noisecoin.cli energy
python -m noisecoin.cli analyze
python -m noisecoin.cli unseal
```

The noisy layers (`src/noisecoin/noisy_layers.py`, `noise_models.py`) add multiplicative weight and activation noise, bit flips or quantization to any PyTorch Linear or Conv2d computation; the proxy and crossover code (`energy_proxy.py`, `crossover_analysis.py`) works on any accuracy surface.

## Repository structure

```
noise-aware-training-cost/
├── src/                         # source code
│   ├── jouleledger/             # energy instrument: sensor readers, validation and measurement windows
│   └── noisecoin/               # experiment pipeline; `cli.py` is the entry point
├── shared/                      # measurement and accounting modules used by the experiment
├── tests/                       # unit, numerical and end-to-end tests
├── results/                     # every session: raw measurements, run records, analysis outputs and figures
├── notebooks/                   # the whole experiment as one notebook (smoke configuration by default)
├── assets/                      # logo, photo and the figures shown in this README
├── PREREGISTRATION.md           # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml                  # preregistered configuration, hashed together with the frozen block
├── config.small.yaml            # small configuration for the smoke run
├── metadata.yaml                # recorded preregistration hashes and run provenance
├── metrics.json                 # headline metrics of the reported session
├── verify_preregistration.py    # recomputes the preregistration hashes
├── requirements.txt             # exact package versions
├── conftest.py                  # test configuration
├── MATHEMATICAL_AUDIT.md        # the noise model, the energy proxy, the propositions and their limits
├── TECHNICAL_DOCUMENTATION.md   # module-by-module description of the code
├── LITERATURE_REVIEW.md         # verified notes on every cited source
├── CITATION.cff                 # citation metadata
└── LICENSE                      # Apache License 2.0
```

## Preregistration

The hypotheses, decision rules, sample size and analysis were written down and hashed before the confirmatory run.
The text between `FROZEN:BEGIN` and `FROZEN:END` in the preregistration is hashed together with its configuration
file using SHA-256, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>60753fd34a9aa73c7c094affa2c191b10692077fb3365e0ad7035300e3f10e17</code> |

Step 2 above recomputes this digest. Every deviation from the protocol is recorded with the session it affected in `results/`.

## Reproducibility

| Output | Reproducible? |
|:--|:--|
| Comparisons, intervals and classifications | Exactly, from the saved run records |
| Training runs | Bit for bit on the same machine and library versions; to the last digits elsewhere |
| Energy readings | No: they depend on the machine and its load |

## Researcher

<table>
<tr>
<td width="168" align="center" valign="top">
<img src="assets/author.jpg" width="150" alt="Dhadi Sai Praneeth Reddy">
</td>
<td valign="top">

**Dhadi Sai Praneeth Reddy**<br>
B.Tech. student, Department of Computer Science and Engineering<br>
Vasavi College of Engineering (Autonomous), Hyderabad, India

Research on the measurement of general intelligence and its physical cost, energy-aware machine learning, agentic and multi-agent AI systems, cognitive security and sovereign language models. Every study is run under a preregistered protocol, and its code, raw measurements and analysis are released in full.

<a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp; <a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp; <a href="https://dspraneeth07.in">dspraneeth07.in</a> &nbsp;|&nbsp; <a href="https://github.com/dspraneeth07">GitHub</a>

</td>
</tr>
</table>

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026noise,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/noise-aware-training-cost}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
