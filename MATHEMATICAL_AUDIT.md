# Mathematical audit: GAI-007 NoiseCoin

This file defines every quantity the experiment computes, states what the noise model does and does not describe, audits the declared energy proxy, and defines the crossover. Propositions are numbered as in the paper. Code references are to `src/noisecoin/`.

## 1. Stochastic forward computation

Layer l computes y = W x + b with W of shape n_out × n_in. The experiment perturbs both operands of the product (`noisy_layers.py`):

    W~ = W ⊙ (1 + E),   x~ = x ⊙ (1 + e),   y~ = W~ x~ + b,

with E and e independent, zero-mean, standard deviations σ_w and σ_a, independent of W and x. Biases are not perturbed. Implementation choices, stated because they change what is modelled:

- E is drawn once per forward call and shared by every example of the minibatch: a static perturbation of the stored weights for the duration of one pass. In evaluation, a new E is drawn for every chunk of examples (`eval.chunk` in `config.yaml`).
- e is drawn independently for every element of every example.
- Every layer, including the first (whose input is the data), is perturbed. The same σ is applied to every layer, except in the precision allocation (Section 6), where each layer has its own σ_l.
- Modes: none, weight only (σ_a = 0), activation only (σ_w = 0), combined (σ_w = σ_a = σ).

**Proposition 1 (moments of a noisy product).** For one output i,

    E[y~_i | W, x] = y_i,
    Var[y~_i | W, x] = σ_eff² Σ_j (W_ij x_j)²,   σ_eff² = σ_w² + σ_a² + σ_w² σ_a².

*Proof.* y~_i − b_i = Σ_j W_ij x_j (1 + E_ij)(1 + e_j). The factors have mean 1 and are independent across j, so the mean is Σ_j W_ij x_j. For each j, Var[(1 + E_ij)(1 + e_j)] = (1 + σ_w²)(1 + σ_a²) − 1 = σ_eff², and the terms are independent across j given (W, x). ∎

Consequences:

1. Combined noise at σ has σ_eff² ≈ 2σ², twice the variance of either mode alone at the same σ. Comparisons between modes at equal σ are therefore not comparisons at equal output variance; the paper states this wherever modes are compared.
2. The output error is not relative to the output. Its standard deviation relative to |y_i| is σ_eff ‖W_i ⊙ x‖₂ / |W_i · x|. When the terms of a dot product cancel, this ratio is much larger than σ_eff. Multiplicative operand noise acts on the output as an additive, input-dependent noise.
3. Activation noise e_j is shared by every output that reads x_j, so the output errors of one layer are correlated. Weight noise E_ij is independent across outputs but shared across the examples of a minibatch.

## 2. What the noise model describes, and what it does not

The experiment simulates noise in software, in float32 arithmetic on a CPU. It is a statement about how a trained network responds to operand perturbations. It is not a model of any particular device. The audit of the alternatives follows.

| Mechanism | Structure | Relation to the simulated noise |
|---|---|---|
| Multiplicative Gaussian (simulated, primary) | zero mean, unbounded, relative to each operand | the model itself; for σ ≥ 0.3 the factor 1 + ε is negative with probability Φ(−1/σ) (4 × 10⁻⁴ at 0.3; 2.3 × 10⁻² at 0.5, the top of the allocation grid), which flips the sign of an operand |
| Uniform, matched variance (simulated) | bounded by √3 σ, no sign flips for σ < 0.58 | tests whether the tails of the Gaussian matter |
| Floating-point rounding | deterministic given the inputs, relative error below 2⁻²⁴ ≈ 6 × 10⁻⁸ in float32 | negligible against every σ studied; the noise-free arm is not affected |
| Uniform quantization to b bits (post-training, and 4-bit QAT) | deterministic, additive, bounded by half a step; step s = max|w| / (2^(b−1) − 1) | relative to the largest weight its standard deviation is 1/((2^(b−1) − 1)√12): 0.0023 (8 bits), 0.0093 (6), 0.041 (4), 0.096 (3). Relative to a small weight it is far larger, so a multiplicative model understates quantization error on small weights and overstates it on large ones |
| Bit flips in int8 weights (simulated) | each stored bit flips with probability p; a flip of bit k changes the value by 2^k steps | heavy-tailed: a sign-bit or high-bit flip moves a weight by up to the full range. A Gaussian with matched variance does not describe it |
| Analog circuit and thermal noise | additive at the output (kT/C), plus multiplicative device mismatch | additive noise does not vanish at zero operands, so the multiplicative model is optimistic for small activations and weights |
| Device-to-device variation | static per device, fixed across inferences | resembles weight noise drawn once per chip, not once per pass; the study redraws it per pass |
| Supply-voltage scaling | timing errors and memory bit errors whose rate rises steeply as voltage falls | closer to the bit-flip model than to Gaussian noise |
| Memory read/write errors | discrete, bit level | the bit-flip model |
| Stochastic computing | precision set by bit-stream length; error ~ 1/√length | variance-limited like thermal noise, with energy proportional to length |
| Saturation (ADC range, overflow) | clipping | not modelled |

The two simulated alternatives (uniform and bit flips) and post-training quantization are evaluated on every trained network (`noise_sensitivity.py`), so the study can say whether robustness learned under Gaussian noise transfers to them.

## 3. The accuracy surface

A(σ_train, σ_eval) is validation accuracy, in percentage points, of a network trained with combined noise at σ_train and evaluated with combined noise at σ_eval, averaged over noise draws (`eval.draws`) and then over seeds. The grid is σ_train ∈ {0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2} and σ_eval ∈ {0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5}, the full cross matrix. Then:

    A_clean(σ_train) = A(σ_train, 0),
    R(σ_train, σ_eval) = A(σ_train, σ_eval) − A(σ_train, 0)    (robustness; ≤ 0 in expectation).

The same surface is recorded for weight-only, activation-only and uniform noise, and for the bit-flip and quantization grids.

## 4. Training with noise: what it optimises

Let ℓ(θ) be the loss of a minibatch and ℓ_ε(θ) the loss with operand noise ε. Because ε does not depend on θ, the gradient of the noisy loss is an unbiased estimate of the gradient of the smoothed objective L_σ(θ) = E_ε[ℓ_ε(θ)]. Noise training is SGD on L_σ, with extra gradient variance from ε.

**Proposition 2 (second-order regulariser).** For small σ, with z the pre-activations of one layer and H_z = ∂²ℓ/∂z² the curvature of the loss in them,

    L_σ ≈ ℓ + (σ_eff² / 2) Σ_i (H_z)_ii Σ_j (W_ij x_j)²   (one layer; summed over layers to second order).

*Derivation.* Expand ℓ around the noise-free pre-activations: ℓ(z + δ) ≈ ℓ(z) + ∇ℓ·δ + ½ δᵀ H_z δ. Take expectations with E[δ] = 0 and the covariance of Proposition 1. The diagonal covariance gives the stated term; the off-diagonal covariance from shared activation noise adds Σ_{i≠k} (H_z)_ik Σ_j σ_a² W_ij W_kj x_j², which is omitted from the display. This is the classical result that training with input noise approximates Tikhonov regularisation (Bishop, 1995), applied to every operand. ∎

The regulariser is data-dependent (it weights the squared products W_ij x_j), curvature-weighted, and acts on every layer. It differs from weight decay (data-independent, unweighted), from Bernoulli dropout, and from small-batch gradient noise. These differences are why the study includes those arms (Section 7). Bernoulli dropout at rate p has the variance of multiplicative noise with σ² = p/(1 − p). So dropout at 0.1 and 0.3 corresponds to activation noise of σ ≈ 0.33 and 0.65 on the inputs of the hidden layers. That is much stronger than the noise arms, and it is applied to no weights and not to the data input.

## 5. The declared energy proxy

MODELLED ENERGY PROXY: NOT PHYSICALLY MEASURED.

    E(σ) = E0 [1 − κ ln(1 + σ/σ0)],   κ > 0, σ0 > 0, σ ≥ 0   (natural logarithm)

Audit (`energy_proxy.py`):

1. **Dimensions.** σ and σ0 are relative standard deviations (dimensionless); E/E0 and κ are dimensionless. The model is dimensionally consistent. E0 is an energy per operation at full precision and is never given a value in joules.
2. **Monotonicity and shape.** dE/dσ = −E0 κ/(σ0 + σ) < 0 and d²E/dσ² = E0 κ/(σ0 + σ)² > 0: strictly decreasing and convex, with diminishing returns.
3. **Behaviour at σ → 0.** E → E0, with finite slope −E0 κ/σ0. An infinitesimal amount of noise already saves energy at a finite rate. Neither reference form below has this property. Digital savings come in whole bits. In the thermal-noise limit, energy grows without bound as σ → 0, so "full precision" has no finite cost there.
4. **Positivity and the admissible domain.** E > 0 if and only if σ < σ_max = σ0 (e^(1/κ) − 1). As σ → ∞, E → −∞. The model is used only on [0, σ_max), and a pair (κ, σ0) is admissible for this study only if σ_max exceeds σ_top = 0.5, the largest noise level the study prices (the top of the allocation grid). The code raises an error outside the domain. The declared grid κ ∈ {0.02, 0.05, 0.1, 0.15, 0.2, 0.3} × σ0 ∈ {0.01, 0.03, 0.1, 0.3, 1.0} has one inadmissible pair: κ = 0.3 with σ0 = 0.01 (σ_max = 0.27). It is reported as inadmissible and never evaluated. The named stress-test scenario uses exactly this pair to show the failure.
5. **Saving.** The relative saving S(σ) = 1 − E(σ)/E0 = κ ln(1 + σ/σ0) does not depend on E0.
6. **Empirical support.** The literature audit (LITERATURE_REVIEW.md, energy-model grounding) found no measurement or derivation of a logarithmic law in a Gaussian σ for any hardware. Two reference forms frame the proxy.
   - *Linear-in-bits digital cost.* Adder and memory energy grow about linearly with bit width b (Horowitz, 2014). Uniform quantization with relative error standard deviation σ needs b ≈ log2(1/(√3 σ)) bits. Cost proportional to b, relative to a b_ref-bit operation, is the proxy with κ = 1/(b_ref ln 2) and σ0 = 2^(−b_ref)/√3, for σ ≫ σ0. The proxy keeps an extra 1 inside the logarithm; at σ = 0.01 with b_ref = 8 this changes E/E0 by 0.04. The scenarios `digital_bits_8` (κ = 0.180, σ0 = 0.0023) and `digital_bits_4` (κ = 0.361, σ0 = 0.036) are this mapping. Multipliers grow about quadratically in b, which gives a law quadratic in ln σ that the proxy cannot represent.
   - *Thermal-noise-limited analog computation.* Energy per operation scales as kT × SNR, a power law E ∝ σ^(−2) (Sarpeshkar, 1998; Garg et al., 2023). Measured analog in-memory designs fall between σ^(−1) and σ^(−2) (Gonugondla et al., 2022). The study reports the saving under E(σ) = E0 min(1, (σ_ref/σ)²) for σ_ref ∈ {0.01, 0.03, 0.1} as a model-form sensitivity check.

   The proxy is therefore an illustrative sensitivity model. It is roughly calibrated to linear-in-bits digital cost and is much more conservative than the thermal limit. It is not calibrated to any hardware.
7. **Utility form.** J(σ) = A(σ) − λ E(σ)/E0, with A in percentage points and λ in points per unit of E0. No value of λ is privileged; the grid λ ∈ {1, 2, 5, 10, 20, 50} is reported.

## 6. The crossover and the precision allocation

**Deployment policy.** For each σ_eval, deploy the training arm (clean, or combined noise at one σ_train) with the highest mean accuracy on validation half V1. Score it on half V2. This keeps the choice of training noise from inflating its own accuracy.

**Constrained crossover.** With A_ref the clean-trained network evaluated without noise (on V2) and tolerance δ = 1 point, the feasible set is F = {σ_eval : A_pol(σ_eval) ≥ A_ref − δ}, and σ* = max F. σ* = 0 when no noise level is tolerable.

**Proposition 3 (the location of the constrained crossover does not depend on the proxy).** For any strictly decreasing cost C(σ), the solution of min C(σ) subject to A_pol(σ) ≥ A_ref − δ over the grid is σ* = max F.

*Proof.* Every feasible σ' < σ* has C(σ') > C(σ*). ∎

So the existence and location of the constrained crossover are properties of the networks, not of the energy model. The model sets only the size of the modelled saving S(σ*). The sensitivity analysis therefore propagates the bootstrap distribution of σ* through every admissible (κ, σ0) and the thermal form. The utility crossover σ*_λ = argmax J does depend on κ, σ0 and λ.

**Proposition 4 (no crossover when the realised cost of noise is not negative).** Let C_real(σ) be the cost actually incurred to compute at noise level σ, with C_real(σ) ≥ C_real(0) for every σ > 0. (a) Under the accuracy constraint, σ = 0 is an optimal choice. (b) Under the utility J(σ) = A_pol(σ) − λ C_real(σ)/E0 with λ ≥ 0, σ = 0 is optimal whenever A_pol(σ) ≤ A_pol(0) for every σ > 0.

*Proof.* (a) σ = 0 is feasible and no feasible σ costs less. (b) Each term of J(σ) − J(0) = [A_pol(σ) − A_pol(0)] − λ [C_real(σ) − C_real(0)]/E0 is at most zero. ∎

On a digital CPU that simulates noise, every perturbation is an extra random draw and multiplication, so C_real(σ) > C_real(0) for σ > 0. The energy session measures this overhead. Any crossover in this study is therefore a crossover in the proxy only. A physical crossover requires hardware whose energy falls when its precision is relaxed. No such hardware was measured here.

**Amortisation.** If noise-aware training costs ΔE_train more than clean training, and each inference saves S(σ*) E_inf in a hypothetical device that realises the proxy, the break-even number of inferences is N* = ΔE_train / (S(σ*) E_inf). Both energies would be measured on the target device. This study reports N* only in the hypothetical, proxy-scaled form, with E_inf set to the measured CPU energy of a clean inference, and labels it as such.

**Precision allocation (`aptc_controller.py`).** Choose σ_l ∈ G = {0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5} for every layer to minimise C(σ) = Σ_l MAC_l E(σ_l) / (E0 Σ_l MAC_l) subject to A(σ) ≥ A(0) − δ (same network, V1). This is a multiple-choice knapsack problem with a non-additive constraint. Three heuristics are compared, with no optimality guarantee for any:

- *global*: the largest single σ on every layer;
- *sensitivity*: each layer alone within δ/L, assuming the losses add;
- *APTC*: greedy single-layer increments that maximise saving gained per point lost.

APTC optimises the proxy's cost ranking, so its advantage is a model-dependent result. The chosen allocations are scored on V2 with fresh noise draws.

## 7. Confounders and the arms that address them

| Alternative explanation | Arm or measurement |
|---|---|
| Noise acts as ordinary regularisation | weight decay ×5, dropout 0.1 and 0.3, SWA, longer training, all evaluated on the same noise grid |
| Noise changes the effective learning rate or optimisation stability | the relative update size ‖Δθ‖/‖θ‖ and the loss trajectory are recorded for every run; divergences are kept |
| Noise changes gradient variance | traces of the gradient covariance from minibatch sampling and from operand noise at the trained weights; the small-batch arm (batch 32) raises sampling noise without operand noise |
| Noise improves generalisation without improving noise tolerance | clean accuracy A(σ, 0) and robustness R are reported separately (S2 and S1) |
| Noise training simply trains longer | long_x1.5 (50% more steps, no noise) |
| The proxy creates a crossover that hardware would not | Propositions 3 and 4; the measured CPU overhead; the sensitivity grid and the thermal form |
| Gaussian noise is unrealistic | uniform, bit-flip and quantization evaluations of every network |
| Layers differ in sensitivity | the precision allocation records per-layer choices |
| The result depends on architecture or data | four cells (two synthetic, MNIST MLP, CIFAR-10 CNN), the separation stage, a replication on fresh seeds |
