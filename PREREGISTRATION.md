# Preregistration: GAI-007 NoiseCoin

| | |
|---|---|
| State | Frozen |
| Frozen at | 2026-12-10 |
| sha256 | `60753fd34a9aa73c7c094affa2c191b10692077fb3365e0ad7035300e3f10e17` |

The text between the FROZEN markers, together with `config.yaml`, is hashed (CONTRIBUTING.md, "Freezing a preregistration"). Every confirmatory, replication, separation and energy run refuses to start unless the hash in `metadata.yaml` matches. Any later change is reported in `results/DEVIATIONS.md`. The pilot (seed 500) fixed only the settings recorded in the pilot history below the frozen block.

<!-- FROZEN:BEGIN -->
## 1. Question

Can a network trained under multiplicative operand noise keep its accuracy when its computation is noisy, and does tolerating that noise buy resources once the cost of producing and tolerating it is counted? Noise-aware training is not claimed to be new. The study tests it under a frozen protocol against regularisation and post-hoc baselines, measures its computational overhead on a CPU, and prices the tolerated noise only with a declared, labelled proxy.

## 2. Design

- **Cells** (`config.yaml: cells`). Level A: two-moons (MLP 2-64-64-2) and a ten-class Gaussian mixture in 20 dimensions (MLP 20-128-128-10); both have known Bayes classifiers. Level B: MNIST, MLP 784-256-256-10. Level C (primary): CIFAR-10, the 136,874-parameter CNN (two 3×3 convolutions with 16 and 32 channels, a 64-unit hidden layer). Data splits are fixed. Validation sets are split into fixed halves V1 and V2. The official test sets of MNIST and CIFAR-10, and a separate test sample for Level A, are sealed. They are evaluated once per run, stored apart and read only after the analysis is written.
- **Noise model.** Multiplicative operand noise W~ = W(1 + E), x~ = x(1 + e) on every layer, Gaussian, with the same σ on every layer. E is drawn once per forward call and shared across the batch; e is drawn per element. Modes: weight, activation, combined. MATHEMATICAL_AUDIT.md, Sections 1 and 2, states what this models and what it does not.
- **Training.** Identical for every arm on a cell: SGD with momentum 0.9, cosine decay to zero, the cell's step budget, batch size and weight decay. Initial weights and minibatch order are shared by all arms of a seed.
- **Arms** (`config.yaml: arms`). Clean; combined noise at σ_train ∈ {0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2}; weight-only and activation-only noise at {0.05, 0.1, 0.2}; Bernoulli dropout 0.1 and 0.3; dropout 0.1 with combined noise 0.1; weight decay ×5; 1.5× training steps; stochastic weight averaging over the last quarter of training (same step budget); batch 32 (gradient-noise control); 4-bit quantization-aware training.
- **Evaluation of every trained network.** Gaussian combined, weight-only and activation-only noise, and uniform combined noise of matched variance, all at σ_eval ∈ {0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5}. Also int8 weight bit flips at rates {10⁻⁴, 10⁻³, 10⁻²} and post-training weight quantization at {8, 6, 4, 3} bits. Random settings are averaged over the cell's number of noise draws.
- **Seeds.** Confirmatory 0 to 9 (ten paired seeds per arm and cell). Replication 100 to 109 on the arms clean, combined 0.1 and combined 0.2. Exploratory separation stage: seeds 0 to 9 on mixtures of lower and higher separation. Energy session: seeds 0 to 4.
- **Resources.** CPU seconds of training and evaluation are recorded for every run (parallel workers, so they include contention). Peak memory, multiply-accumulate counts and random numbers drawn per step are also recorded. CPU package energy is measured only in the energy session (Section 5) and is never derived from CPU time.
- **Precision allocation.** On the arms clean, combined 0.05, 0.1 and 0.2: global, sensitivity-based and APTC allocations over the grid {0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5}, with accuracy budget δ = 1 point on V1. The default proxy's MAC-weighted cost is minimised. Each chosen allocation is scored on V2 with fresh noise draws.

## 3. Hypotheses and decision rules

All accuracies are in percentage points, means over noise draws, paired over seeds. Intervals are paired percentile bootstraps over seeds (10,000 resamples). The level is 95% on the primary cell C and 98.75% on the other three cells and for every secondary hypothesis (Bonferroni over four cells). Let A(t, e) be the accuracy of the network trained with combined noise at t and evaluated with combined noise at e, with A(0, ·) the clean-trained network.

- **H7 (primary; primary cell C).** Noise-aware training keeps accuracy under noise: D7 = A(0.1, 0.1) − A(0, 0). Supported if the lower bound of D7 ≥ −1 point. Refuted if the upper bound < −1 point. Otherwise inconclusive. **Falsification criterion, stated before any confirmatory result: if noise-trained accuracy evaluated at σ = 0.1 is more than one point below noise-free accuracy (upper bound below −1), H7 is refuted.** The repository verdict is H7 on cell C.
- **S1 (robustness benefit).** A(0.1, 0.1) − A(0, 0.1) > 0. Supported if the lower bound > 0; refuted if the upper bound < 0 or the interval lies within ±0.5 points; otherwise inconclusive.
- **S2 (clean accuracy preserved).** A(0.1, 0) − A(0, 0): same rule as H7 with threshold −1 point.
- **S3 (benefit distinct from regularisation and post-hoc averaging).** For each baseline b in {dropout 0.1, dropout 0.3, weight decay ×5, 1.5× steps, SWA, batch 32}: A(0.1, 0.1) − A_b(0.1) > 0, with A_b(0.1) the baseline evaluated under combined noise at 0.1, by the S1 rule. S3 is supported if every comparison is supported, refuted if any is refuted, and inconclusive otherwise.
- **S4 (weight against activation noise).** For the clean-trained network, the accuracy loss at σ_eval = 0.1 under weight-only noise minus the loss under activation-only noise. Supported (the modes differ) if the interval excludes 0. Refuted if it lies within ±0.5 points. Otherwise inconclusive.
- **S5 (overhead of simulated noise).** Measured CPU package energy per training step with combined noise at 0.1 against clean, percent increase, from the energy session. Supported (noise costs energy) if the lower bound > 0; refuted if the upper bound < 0; otherwise inconclusive. Measurement-limited if the session is invalid. The same comparison for CPU time and for validation passes is reported alongside.
- **S6 (modelled crossover).** With the deployment policy and constrained crossover of MATHEMATICAL_AUDIT.md Section 6 (δ = 1 point; best training arm chosen on V1 per σ_eval, scored on V2), the default-proxy saving S(σ*) = 0.15 ln(1 + σ*/0.1). Supported if its bootstrap lower bound ≥ 0.10; refuted if its upper bound < 0.10; otherwise inconclusive. S6 is a model-dependent result. Its location σ* does not depend on the proxy (Proposition 3), and no physical crossover is claimed from it.
- **S7 (precision allocation).** On the network trained at combined 0.1: APTC's modelled saving minus the global allocation's, paired over seeds. Supported if the lower bound > 0; refuted if the upper bound < 0 or the interval lies within ±0.01; otherwise inconclusive. The fraction of seeds whose chosen allocation keeps its V2 loss within δ is reported for both.

Replication: H7, S1 and S2 are repeated on seeds 100 to 109 on all four cells with the same rules at 98.75%.

## 4. Exploratory analyses (labelled as such)

Full accuracy surfaces for every mode, arm and error model. Transfer to uniform noise, bit flips and quantization. The modelled-saving sensitivity over the κ × σ0 grid, the named scenarios and the thermal form. The utility crossover over λ. Gradient-variance and update-size diagnostics. Per-layer allocations. The separation stage. The sealed test set. Amortisation of training overhead in proxy units.

## 5. Energy session

Five blocks (seeds 0 to 4) on a machine with no browser open and system CPU use below 15%. Each block holds an idle window and three 5-second reference-kernel windows. Then, in shuffled order, 8-second windows on cells B and C of: training steps without noise, training steps with combined noise at 0.1, validation passes without noise, validation passes with combined noise at 0.1, and the noise generation alone. Then three reference windows and an idle window. Net energy subtracts the block's mean idle power. A block is valid if the coefficient of variation of its six reference windows is at most 0.10 and the median foreign load is at most two cores. The session is valid if at least 80% of blocks are. The boundary is the CPU package.

## 6. Exclusions and failures

No run is dropped after its outcome is seen. A diverged run is kept and evaluated as it is. A run that fails with an error is recorded under `failed/` and reported, and the comparisons that need it are reported as incomplete. Every seed listed above is analysed.

## 7. Known limitations

Simulated noise on a CPU, not a device. Energy is measured on a CPU that cannot exploit noise, so it can show only the overhead of simulating noise. The proxy is illustrative and uncalibrated. The networks are small. One processor.
<!-- FROZEN:END -->

## Pilot history (seed 500; not part of the hash)

Recorded after the pilot, before the freeze. Pilot runs used seed 500 only and are never pooled with later runs. Arms: noise-free, combined 0.1 and combined 0.2 on all four cells.

1. **Code check.** A smoke pass on every cell (60 training steps) and the toy pipeline (`config.small.yaml`) ran end to end.
2. **Mixture separation.** With class-mean radius 6 the mixture's Bayes accuracy was 0.999, so every network would be near perfect and noise effects invisible. Bayes accuracy for radii 2.0, 2.5, 3.0, 3.5 and 4.0 was 0.65, 0.78, 0.87, 0.93 and 0.97 (40,000 samples, data seed 72). Radius 3.0 was chosen (0.875); radii 2.0 and 4.0 became the exploratory separation stage.
3. **Evaluation grid.** On MNIST the noise-free network lost under one point at sigma_eval = 0.3 (98.3% to 97.4%), so a crossover would be cut off at the top of the grid. The grid was extended with 0.4 and 0.5; 0.5 is also the top of the priced range. The first nine pilot runs (Levels A and B) used the shorter grid; the three Level C runs used the extended one.
4. **Measured settings, not changed.** Learning rate 0.05 with momentum 0.9 trained every cell without divergence. Pilot clean accuracies: two-moons 90.4% (Bayes 91.2%), mixture 83.2% (Bayes 87.4%), MNIST 98.3%, CIFAR-10 70.9%. CPU time per training step: 0.0013 to 0.0037 s (Level A), 0.009 to 0.017 s (MNIST), 0.088 to 0.116 s (CIFAR-10). A CIFAR-10 run with the precision allocation took about 10 minutes of wall time with 10 parallel workers.
5. **Timing.** On Windows the process CPU clock advances in 15.6 ms ticks, longer than a Level A validation pass, so wall time per pass is recorded next to CPU time and the inference-overhead comparison uses wall time within one worker.
