# Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy

**Dhadi Sai Praneeth Reddy**<br>
Department of Computer Science and Engineering, Vasavi College of Engineering (Autonomous), Hyderabad, India

[Paper (PDF)](paper/paper.pdf) | [Preregistration](PREREGISTRATION.md) | [Results](results/) | [Citation](#citation)

This repository contains the code, the preregistration, the raw measurements and the analysis for the paper. Every
number, table and figure in the paper can be regenerated from the files here.

## Overview

Approximate and analog hardware could run neural networks more cheaply if the networks tolerated its errors. This repository tests, under a frozen preregistration and on a CPU only, whether networks trained under multiplicative Gaussian noise on every weight and layer input keep their accuracy when their computation is equally noisy, whether that benefit is distinct from dropout, weight decay, longer training, weight averaging, a smaller batch and quantization-aware training, what simulating the noise costs, and where a declared, audited energy proxy would place the accuracy-energy crossover. Two synthetic tasks with known Bayes classifiers, an MLP on MNIST and a CNN on CIFAR-10.

## Main results

- **The central hypothesis was refuted on CIFAR-10**: trained and evaluated at noise 0.1, the CNN lost 1.9 points [-2.3, -1.5] against noise-free training, against a one-point tolerance; the replication on 10 fresh seeds agreed. It held on two-moons, the Gaussian mixture and MNIST.
- Noise-aware training beat the noise-free network under the same noise on CIFAR-10 by 1.1 points [0.8, 1.4], and by more at larger noise (63.4% against 58.1% at noise 0.2).
- **It did not beat ordinary regularisation at noise 0.1 on any task**: on CIFAR-10, dropout 0.1 and five-fold weight decay reached 70.4% against 68.9%, because they raised clean accuracy; at noise 0.2 the order reversed.
- Simulated noise added 30% to the CPU time of a CIFAR-10 training step. Every energy saving is modelled: the crossover lies at noise 0.05 on CIFAR-10 with a modelled saving of 0.061 of the noise-free energy.
- A greedy layer-wise precision allocation raised the modelled saving on every task but kept its accuracy budget on held-out data for only 10% of CIFAR-10 seeds, against 80% for one global noise level.

## Installation

The paper was produced with Python 3.14 and the exact package versions in `requirements.txt`. Everything runs on a CPU; PyTorch is used in CPU mode only. The tests and the re-analysis take minutes. The 1060 confirmatory, replication and separation runs took about ten hours with 8 parallel workers on a 24-core laptop; MNIST and CIFAR-10 are downloaded once and checked against MD5 hashes.

```bash
git clone https://github.com/dspraneeth07/noise-aware-training-cost.git
cd noise-aware-training-cost
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the paper

All commands start from the repository root. The analysis is recomputed from the saved run records with fixed bootstrap seeds, so it reproduces the paper exactly.

**Install check** (29 tests, a few minutes)

```bash
python -m pytest tests -q
```

**Preregistration hash** (recomputes the recorded SHA-256 digest)

```bash
python verify_preregistration.py
```

**Preregistered analysis of the saved runs** (recomputes every comparison, interval and classification, about a minute)

```bash
cd src
python -m noisecoin.cli analyze
```

**Metrics, figures and in-text numbers** (rewrites `metrics.json`, `figures/`, and the tables and generated LaTeX in `paper/`)

```bash
cd src
python -m noisecoin.cli report
cd ../paper
python generate.py
```

To rebuild the PDF from the LaTeX source (TMLR style files are included):

```bash
cd paper/tmlr
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
bibtex paper
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
```

## Running the experiment again

Runs are deterministic for a given seed on one machine and library version; across machines, floating-point results can differ in the last digits. Every stage refuses to start if the preregistration or its configuration has changed. The energy session needs a readable CPU package energy counter and an otherwise idle machine with no browser open; without one, the energy outcome is measurement-limited.

**Smoke run of the whole pipeline (a few minutes, too small to support any claim)**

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
python -m noisecoin.cli report
```

The noisy layers (`src/noisecoin/noisy_layers.py`, `noise_models.py`) add multiplicative weight and activation noise, bit flips or quantization to any PyTorch Linear or Conv2d computation; the proxy and crossover code (`energy_proxy.py`, `crossover_analysis.py`) works on any accuracy surface.

## Repository structure

```
noise-aware-training-cost/
├── src/                       # experiment code
│   ├── jouleledger/           # energy instrument: RAPL and NVML readers, sensor validation
│   └── noisecoin/             # experiment pipeline; `cli.py` is the entry point
├── shared/                    # measurement and accounting modules used by the experiment
├── tests/                     # unit, numerical and end-to-end tests, including the noise moments and the crossover rules
├── results/                   # every run record, analysis.json, the sealed test evaluation, logs and deviations
├── paper/                     # paper.pdf, LaTeX source and the scripts that generate its numbers
├── notebooks/                 # the whole experiment as one notebook (smoke configuration by default)
├── PREREGISTRATION.md         # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml                # preregistered configuration (hashed with the frozen block)
├── metadata.yaml              # recorded hashes and run provenance
├── verify_preregistration.py  # recomputes the preregistration hashes
├── requirements.txt           # exact package versions used for the paper
├── MATHEMATICAL_AUDIT.md      # the noise model, the energy proxy, the propositions and their limits
└── LITERATURE_REVIEW.md       # verified notes on every cited source
```

## Preregistration

The hypotheses, decision rules, sample size and analysis were written down before the confirmatory session. The block
between `FROZEN:BEGIN` and `FROZEN:END` in the preregistration, together with its configuration file, is hashed with
SHA-256 (line endings normalised to LF):

| Files | SHA-256 |
|---|---|
| `PREREGISTRATION.md` + `config.yaml` | `60753fd34a9aa73c7c094affa2c191b10692077fb3365e0ad7035300e3f10e17` |

`python verify_preregistration.py` recomputes these digests. A full run refuses to start if either file has changed.
Deviations from the protocol are listed in the paper's appendix.

## What reproduces exactly

| Output | Reproducible? |
|---|---|
| Comparisons, intervals and classifications | Exactly, from the saved run records (bootstrap seeds are fixed) |
| Tables, figures and numbers in the paper | Exactly, from the saved run records |
| Training runs | Bit for bit on the same machine and library versions; to the last digits elsewhere |
| Energy readings | No: they depend on the machine and its load |

## Citation

```bibtex
@misc{reddy2026noise,
  author = {Dhadi Sai Praneeth Reddy},
  title  = {Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy},
  year   = {2026},
  url    = {https://github.com/dspraneeth07/noise-aware-training-cost}
}
```

A machine-readable version is in `CITATION.cff`.

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The paper, figures and documentation are released
under CC BY 4.0.

## Contact

Questions about the code or the paper are welcome as GitHub issues or by email to dspraneeth07@gmail.com.
