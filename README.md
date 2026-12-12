<div align="center">

<img src="assets/logo.svg" width="116" alt="NoiseCoin logo">

<h1>Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy</h1>

<p><em>Does a network trained under multiplicative operand noise keep its accuracy under noisy computation, and does tolerating that noise buy anything once its cost is counted? A preregistered CPU study.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#summary">Summary</a> &nbsp;|&nbsp; <a href="#result">Result</a> &nbsp;|&nbsp; <a href="#preregistered-replication">Preregistered replication</a> &nbsp;|&nbsp; <a href="#reproduce">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-layout">Layout</a> &nbsp;|&nbsp; <a href="#citation">Citation</a> &nbsp;|&nbsp; <a href="#license">License</a></p>

</div>

---

## Summary

Analog, in-memory and voltage-scaled hardware trade exactness for energy, and training with injected noise is the
usual way to make a network tolerate their errors. This study trained 22 arms of small networks (noise-free,
noise-aware at several levels, and regularisation, post-hoc and precision baselines) on four tasks: two synthetic
tasks with known Bayes classifiers, MNIST and CIFAR-10. It measured the whole accuracy surface over training and
evaluation noise with 10 seeds per arm, priced the cost of simulating noise on a CPU in CPU time and in RAPL CPU
package energy, and placed the accuracy-energy crossover under a declared energy proxy,
E(s) = E0[1 - k ln(1 + s/s0)], that is labelled as a model and never as a measurement. The hypotheses, decision rules
and analysis were frozen and hashed on 2026-12-10, before the confirmatory run. The Python package is `noisecoin`
(project name **NoiseCoin**).

## Result

The primary hypothesis (H7) states that a network trained and evaluated at combined noise 0.1 loses at most one
percentage point against the noise-free network evaluated without noise. It is decided on CIFAR-10.

| Task | H7: accuracy change at noise 0.1, points [interval] | H7 | Training CPU time added by noise | Measured CPU package energy added per training step |
|:--|:--|:--|:--|:--|
| Two-moons (MLP) | -0.66 [-0.76, -0.56] | supported | +47% [37, 58] | not measured |
| Gaussian mixture (MLP) | -0.14 [-0.35, 0.01] | supported | +65% [46, 86] | not measured |
| MNIST (MLP) | -0.05 [-0.09, -0.01] | supported | +113% [78, 172] | +111% [105, 120] |
| **CIFAR-10 (CNN)** | **-1.95 [-2.30, -1.53]** | **refuted** | +30% [25, 38] | +25% [19, 30] |

<sub>Paired bootstrap over 10 seeds; 95% intervals for H7 and the CPU time on CIFAR-10, 98.75% elsewhere. Energy:
5 seeds, RAPL CPU package domain net of idle (label `DIRECT_CPU_ENERGY`). Source: `metrics.json` and
`results/processed/analysis.json`.</sub>

- **H7 was refuted on CIFAR-10** and held on the three smaller tasks. On CIFAR-10, noise-aware training still beat
  the noise-free network under the same noise by 1.1 points [0.8, 1.4] at noise 0.1.
- **Dropout and weight decay matched or beat noise-aware training at noise 0.1 on every task** (S3 refuted on all four).
- **The energy session was valid**: the second attempt passed the sensor check and 5 of 5 blocks passed both
  preregistered gates (the first attempt failed the sensor check before any block ran; see `results/DEVIATIONS.md`).
  Simulating noise raised measured energy per training step on MNIST and CIFAR-10.
- Under the declared proxy, the modelled crossover on CIFAR-10 lies at noise 0.05 [0.025, 0.075] with a modelled
  saving of 0.061 of the noise-free energy. This saving is a model output, not a measured one.

<p align="center"><img src="assets/GAI-007_fig01_accuracy-vs-eval-noise.png" width="86%" alt="Validation accuracy against evaluation noise for networks trained without noise and with combined noise at 0.05, 0.1 and 0.2."></p>
<p align="center"><sub>Validation accuracy against evaluation noise for networks trained without noise and with combined noise at 0.05, 0.1 and 0.2.</sub></p>

## Preregistered replication

A confirmatory replication will run the frozen protocol again on fresh seeds, under a new preregistration. It
repeats every training stage with seeds that the original study never used (confirmatory 200 to 209, internal
replication 300 to 309, energy blocks 200 to 204) and keeps the hypotheses, thresholds and decision rules unchanged.
H7 is decided on CIFAR-10 by a paired percentile bootstrap over the ten fresh seeds (10,000 resamples, 95%): it holds
if the lower bound is at least -1 point, is refuted if the upper bound is below -1 point, and is inconclusive
otherwise. The energy hypothesis S5 is decided only from RAPL package energy read in a valid session; at most three
session attempts are made, a new attempt follows only one refused by a validity gate, and the first valid attempt
counts. The package code, `config.yaml` and the energy instrument run unchanged; only the three seed lists differ, in
`replication/config.replication.yaml`.

The full protocol is [`prereg/Atlas-E2AGI-R-GAI-007-NoiseCoin-Preregistration-v1.0.pdf`](prereg/Atlas-E2AGI-R-GAI-007-NoiseCoin-Preregistration-v1.0.pdf).
The replication code (gate, energy retry rule, verdict mapping, leakage checks, sensitivity report, simulator,
dry run and tests) is in `replication/`.

**OSF registration:** in progress. The registration link and DOI will be listed here once OSF approves it, before any replication session runs.

Every command runs from the repository root:

```bash
pip install -r replication/requirements-replication.txt
python replication/run_replication.py check     # gate: digests, configuration guard, manifest, PyTorch build
python -m pytest replication/tests              # replication tests
python replication/dry_run.py                   # dry run on simulated records, no training and no measurement
```

The first command recomputes the SHA-256 digests of the code the replication runs and compares them with the values
pinned in the preregistration; every item must report `"ok": true`. The dry run analyses 11 simulated scenarios with
planted effects and must report every scenario as PASS; it rewrites `replication/dryrun/dryrun_report.json`. The
replication itself is started only by `python replication/run_replication.py run --stage confirmatory` and the later
commands listed in the protocol, each of which passes the same gate first and refuses to run outside this
repository's root.

## Reproduce

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Everything runs on a CPU
(PyTorch in CPU mode). The tests and the re-analysis take minutes. The 1060 runs took about ten hours with 8 parallel
workers on a 24-core laptop; MNIST and CIFAR-10 are downloaded once and checked against MD5 hashes.

```bash
git clone https://github.com/dspraneeth07/Noise-Aware-Training-Cost.git
cd Noise-Aware-Training-Cost
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The next three steps start from the repository root and need no energy sensor, no GPU and no new training: the
analysis is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(29 tests)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
python verify_preregistration.py
```

The text between `FROZEN:BEGIN` and `FROZEN:END` in `PREREGISTRATION.md` is hashed together with `config.yaml`
using SHA-256, with line endings normalised to LF:
<code>60753fd34a9aa73c7c094affa2c191b10692077fb3365e0ad7035300e3f10e17</code>.

**3. Preregistered analysis of the saved runs** <sub>(about a minute; recomputes every comparison, interval and classification)</sub>

```bash
cd src
python -m noisecoin.cli analyze
```

**Running the original experiment again.** A new run follows the same frozen protocol and refuses to start if the
preregistration or its configuration has changed. Energy and timing depend on the machine, so a new run gives new
values for them.

```bash
cd src
python -m noisecoin.cli smoke                           # whole pipeline in a few minutes; supports no claim
python -m noisecoin.cli run --stage confirmatory
python -m noisecoin.cli run --stage replication
python -m noisecoin.cli run --stage separation
python -m noisecoin.cli energy                          # needs a readable RAPL counter and a quiet machine
python -m noisecoin.cli analyze
python -m noisecoin.cli unseal
```

| Output | Reproducible? |
|:--|:--|
| Comparisons, intervals and classifications | Exactly, from the saved run records |
| Training runs | Bit for bit on the same machine and library versions; to the last digits elsewhere |
| Energy readings | No: they depend on the machine and its load |

## Repository layout

```
Noise-Aware-Training-Cost/
├── src/
│   ├── noisecoin/               # experiment pipeline; `cli.py` is the entry point
│   └── jouleledger/             # energy instrument: sensor readers, validation and measurement windows
├── shared/                      # the energy-ledger module used by the experiment
├── tests/                       # unit, numerical and end-to-end tests
├── results/                     # every session: raw run records, energy blocks, analysis outputs and logs
├── replication/                 # preregistered replication: gate, analysis scripts, simulator, dry run and tests
├── prereg/                      # preregistration of the replication (PDF)
├── notebooks/                   # the whole experiment as one notebook (smoke configuration by default)
├── assets/                      # logo, photo and the figure shown in this README
├── PREREGISTRATION.md           # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml                  # preregistered configuration, hashed together with the frozen block
├── config.small.yaml            # small configuration for the smoke run
├── metadata.yaml                # recorded preregistration hash and run provenance
├── metrics.json                 # headline metrics of the reported sessions
├── verify_preregistration.py    # recomputes the preregistration hash
├── requirements.txt             # exact package versions
├── conftest.py                  # test configuration
├── MATHEMATICAL_AUDIT.md        # the noise model, the energy proxy, the propositions and their limits
├── TECHNICAL_DOCUMENTATION.md   # module-by-module description of the code
├── LITERATURE_REVIEW.md         # notes on every cited source
├── CITATION.cff                 # citation metadata
└── LICENSE                      # Apache License 2.0
```

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026noise,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Noise as a Computational Resource? A Preregistered Test of Noise-Aware Training, Its Measured Cost and a Declared Energy Proxy},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/Noise-Aware-Training-Cost}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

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

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
