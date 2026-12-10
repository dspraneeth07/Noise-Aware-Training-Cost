# Technical documentation: GAI-007 NoiseCoin

## Package layout (`src/noisecoin/`)

| Module | Role |
|---|---|
| `__init__.py` | CPU guard (hides CUDA devices) and BLAS thread caps, set before NumPy or PyTorch load |
| `_paths.py` | result folders; the data cache in `~/.cache/noisecoin` (reuses the hash-checked MNIST and CIFAR-10 files of earlier experiments if present) |
| `reproducibility.py` | config loading and validation, preregistration and configuration hashes, the seed tree `seed_for(experiment_seed, cell, seed, purpose, ...)`, checksums, environment record |
| `datasets.py` | two-moons and the Gaussian mixture with their exact Bayes classifiers; MNIST and CIFAR-10 with MD5-checked files; fixed splits and validation halves V1/V2; sealed test sets |
| `noise_models.py` | `NoiseSetting` (per-layer weight and activation sigma), multiplicative Gaussian and uniform noise, symmetric quantization, fake quantization with a straight-through gradient, int8 bit flips |
| `noisy_layers.py` | `noisy_linear`, `noisy_conv`: dropout, activation noise, (fake-)quantized and perturbed weights, in that order |
| `model_architectures.py` | `MLP`, `CNN`; `layers`, `macs()`, `input_sizes()` |
| `training_engine.py` | one training run: paired minibatches, cosine schedule, SWA, diagnostics, gradient-variance traces |
| `evaluation_engine.py` | accuracy under one setting, averaged over noise draws, per validation half; CPU and wall time |
| `noise_sensitivity.py` | every evaluation surface of a trained network |
| `energy_proxy.py` | the declared proxy, its admissible domain, the digital-bits mapping, the thermal form, the scenario grid |
| `aptc_controller.py` | global, sensitivity-based and APTC allocations; final scoring on V2 with fresh draws |
| `crossover_analysis.py` | deployment policy, constrained and utility crossovers, bootstrap, sensitivity |
| `resource_accounting.py` | random numbers per step, peak memory, the measured energy session |
| `statistical_analysis.py` | paired bootstrap and the decision rules (superiority, threshold, two-sided) |
| `experiment_runner.py` | one run, parallel stage execution with resume, failure records |
| `analysis.py` | the preregistered analysis, replication, separation, unsealing |
| `visualization.py`, `reporting.py` | 17 figures; `metrics.json` and `paper/numbers.tex` |
| `cli.py`, `smoke.py` | the command line and the toy pipeline |

## One run (`experiment_runner.run_one`)

1. Build the cell's data (fixed split) and the network from the seed's initial weights (`seed_for(..., "init")`), shared by every arm of the seed.
2. Train (`training_engine.train`): SGD with momentum 0.9, cosine decay to zero, the cell's steps and batch, the arm's noise, dropout, weight decay, step multiplier, batch size, SWA or 4-bit QAT. Minibatch indices come from `seed_for(..., "batches", batch)`, so arms with the same batch size see the same sequence. The process CPU time of training is recorded.
3. Evaluate every surface (`noise_sensitivity.surfaces`): Gaussian combined, weight and activation noise and uniform combined noise at every sigma_eval; bit flips; post-training quantization. Evaluation noise comes from `seed_for(..., "eval_noise", setting, draw)`, the same for every arm (common random numbers).
4. For the arms in `aptc.arms`, run the three allocations (`aptc_controller.allocate`).
5. Write `<run_id>.json` (record) and `<run_id>.npz` (surfaces), then evaluate the test set at `test_settings` and write `sealed/<run_id>.json`.

## Noise implementation details

- Weight noise is drawn once per forward call and shared across the minibatch; in evaluation, once per chunk of `eval.chunk` examples.
- Activation noise is drawn per element and example, on the input of every layer including the first.
- Biases are never perturbed. Dropout acts on the inputs of layers after the first, before activation noise.
- `multiplicative` refuses sigma ≥ 1. A Gaussian factor 1 + ε can be negative (probability Φ(−1/σ)); this is kept, not clipped, and is discussed in the audit.

## Energy session (`resource_accounting.run_energy_session`)

- Waits (up to 12 hours) for no browser and system CPU use below 15%, then a 2-minute cool-down.
- Five blocks (seeds 0 to 4), each saved as it finishes (`block{b}.json`, `.done`), so a stopped session resumes.
- In each block, for cells B and C: 8-second windows of noise-free and noisy (combined 0.1) training steps, noise-free and noisy validation passes over 5000 examples, and the noise generation alone, in shuffled order, between idle and reference-kernel windows.
- Net energy subtracts the block's mean idle power times the window's wall time. A block is valid if its reference CV is at most 0.10 and the median foreign load at most 2 cores; the session is valid if at least 80% of blocks are.
- Boundary: CPU package (`measured_windows_emi_rapl_pkg`). DRAM, storage, display and the power supply are outside it.

## Timing caveats

Confirmatory, replication and separation runs execute in parallel workers with two threads each, so their CPU times include contention. Windows advances the process CPU clock in 15.6 ms ticks, longer than a Level A validation pass, so per-pass wall time is recorded too and the inference-overhead comparison uses it. Quiet, per-unit figures come from the energy session.

## Known limitations

See MATHEMATICAL_AUDIT.md (Section 2) and the paper's limitations section: simulated noise on a digital CPU, no device that saves energy, an uncalibrated proxy, small networks, one processor.
