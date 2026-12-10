# Literature review: GAI-007 NoiseCoin

Audit date: 2026-12-10. Each entry was checked online against a primary record: Crossref DOI metadata (api.crossref.org/works/<doi> or a bibliographic query), the OpenAlex works API, a proceedings or journal page on proceedings.mlr.press, proceedings.neurips.cc, proceedings.mlsys.org or jmlr.org (citation metadata read from the page), or the arXiv export API. Titles, author lists, venues, years, page ranges and DOIs were copied from those records. Keys match `paper/references.bib`. Where a work already had a key in `the research programme/CITATIONS.bib`, that key and entry text are reused, with the keywords field set to GAI-007. Most summaries come from abstracts and record metadata; where a summary relies on the abstract or record only, the entry says so. Five papers were read in full text from their arXiv versions (Gonugondla et al. 2022, Garg et al. 2023, Borras et al. 2024, Zhou et al. 2020, Stutz et al. 2021), because the energy-model and closest-work sections depend on details that abstracts do not give. The dblp API returned a bot-check page and could not be used. The bibliography holds 65 entries, at the top of the 45 to 65 target, because the energy-model section needed hardware papers in addition to the machine-learning ones. Queries are listed in the search log at the end.

Study recap for orientation. NoiseCoin (GAI-007) trains small networks with multiplicative Gaussian noise on weights and/or activations, W~ = W(1 + eps) and x~ = x(1 + eps) with eps ~ N(0, sigma^2), for sigma_train in {0, ..., 0.2}, and evaluates every trained model over a full grid sigma_eval in {0, ..., 0.3}. Tasks are two-moons and a 10-class Gaussian mixture (MLPs), MNIST (MLP) and CIFAR-10 (a CNN with about 137k parameters). Baselines and controls are noise-free training, Bernoulli dropout, dropout plus noise, stronger weight decay, longer training, stochastic weight averaging, smaller batch (a gradient-noise control), 4-bit quantization-aware training and post-training quantization. Evaluation also uses uniform noise of matched variance and random bit flips in int8 weights. On the resource side the study measures CPU time and CPU package energy with Intel RAPL through the Windows Energy Meter Interface. On a digital CPU this can only show the overhead of simulating noise, never a saving. Separately, it declares a phenomenological proxy E(sigma) = E0[1 - kappa ln(1 + sigma/sigma0)], labelled as a model and not a measurement. A layer-wise precision allocation controller (APTC) picks per-layer sigma_l to minimise a MAC-weighted proxy cost under an accuracy-loss budget. Noise-aware training itself is not claimed as new.


## 1. Training with noise as regularisation

### bishop1995training
- Title: Training with Noise is Equivalent to Tikhonov Regularization
- Authors: Chris M. Bishop
- Venue: Neural Computation 7(1), 108 to 116, 1995
- DOI: 10.1162/neco.1995.7.1.108
- Main result: For small input noise, training with noise is equivalent to adding a regulariser to the error. Bishop shows that the regulariser can be reduced to a positive semi-definite term in first derivatives of the network mapping, which for sum-of-squares error is a generalised Tikhonov regulariser. Summary from the abstract.
- Mathematical contribution: Second-order expansion of the expected loss under additive input noise, and the reduction of the resulting term to a first-derivative penalty.
- Relation to this study: The standard argument that small injected noise acts as a smoothness penalty. Any accuracy gain at sigma_eval = 0 from noisy training should first be read as regularisation, which is why the study includes weight decay, dropout and SWA as controls.
- Untested here: The expansion is for additive input noise and squared error; the study uses multiplicative noise on weights and activations with cross-entropy, so the equivalence is not checked directly.

### an1996effects
- Title: The Effects of Adding Noise During Backpropagation Training on a Generalization Performance
- Authors: Guozhong An
- Venue: Neural Computation 8(3), 643 to 674, 1996
- DOI: 10.1162/neco.1996.8.3.643
- Main result: Derives the objective functions minimised when noise is added to inputs, outputs, weights or weight updates. Input noise and weight noise push the network towards outputs that are smooth in the input or in the weights. In simulations input noise helped generalisation on both a regression and a classification problem, while weight noise helped only on the classification problem. Summary from the abstract.
- Mathematical contribution: Weak-noise expansions of the effective objective for each noise location.
- Relation to this study: The earliest systematic comparison of where noise enters. GAI-007 compares weight noise, activation noise and both, and An's result predicts that weight noise and activation noise need not behave alike.
- Untested here: An's weight noise is additive; regression results are not relevant here.

### murray1994enhanced
- Title: Enhanced MLP Performance and Fault Tolerance Resulting from Synaptic Weight Noise During Training
- Authors: A. F. Murray, P. J. Edwards
- Venue: IEEE Transactions on Neural Networks 5(5), 792 to 802, 1994
- DOI: 10.1109/72.317730
- Main result: Analyses analog noise on synaptic arithmetic during MLP training by expanding the cost function to include noise-mediated terms, and predicts and confirms in simulation that weight-noise injection improves fault tolerance, training quality and the training trajectory. The paper frames this as relevant to inaccurate analog neural VLSI. Summary from the abstract.
- Mathematical contribution: Cost-function expansion with noise terms for synaptic weight noise.
- Relation to this study: The direct historical precedent for training under hardware-like weight noise to gain tolerance at inference. GAI-007's weight-noise arm replicates this idea on modern small models.
- Untested here: Hardware fault models other than Gaussian noise; analog VLSI itself.

### holmstrom1992using
- Title: Using Additive Noise in Back-Propagation Training
- Authors: L. Holmström, P. Koistinen
- Venue: IEEE Transactions on Neural Networks 3(1), 24 to 38, 1992
- DOI: 10.1109/72.105415
- Main result: Studies input-noise injection in backpropagation as a form of kernel smoothing of the training distribution and its effect on generalisation. Summary from the record and the paper's standard description; full text not reread for this audit.
- Mathematical contribution: Interpretation of additive input noise as sampling from a kernel density estimate of the data.
- Relation to this study: Background for why noise at the input or first layer has a data-augmentation reading that noise deeper in the network lacks.
- Untested here: Input noise is not one of the study's arms.

### noh2017regularizing
- Title: Regularizing Deep Neural Networks by Noise: Its Interpretation and Optimization
- Authors: Hyeonwoo Noh, Tackgeun You, Jonghwan Mun, Bohyung Han
- Venue: Advances in Neural Information Processing Systems 30, 2017
- URL: https://proceedings.neurips.cc/paper_files/paper/2017/hash/217e342fc01668b10cb1188d40d3370e-Abstract.html
- Main result: Interprets noise-injection training (dropout and similar) as optimising a lower bound of the marginal likelihood over noise, and proposes importance-weighted training to tighten that bound, with gains on image classification and other tasks. Summary from the proceedings record and abstract.
- Mathematical contribution: Noise-injected training as maximisation of a lower bound on an expected likelihood over stochastic hidden units.
- Relation to this study: Supports reading multiplicative-noise training as a member of the dropout family rather than as a hardware-specific method.
- Untested here: The importance-weighted objective is not used.

### camuto2020explicit
- Title: Explicit Regularisation in Gaussian Noise Injections
- Authors: Alexander Camuto, Matthew Willetts, Umut Simsekli, Stephen J. Roberts, Chris C. Holmes
- Venue: Advances in Neural Information Processing Systems 33, 16603 to 16614, 2020
- URL: https://proceedings.neurips.cc/paper_files/paper/2020/hash/c16a5320fa475530d9583c34fd356ef5-Abstract.html
- Main result: Derives the explicit regulariser induced by Gaussian noise injected into the activations of deep networks and shows, through a Fourier-domain analysis, that it penalises high-frequency components and promotes calibrated classifiers. Summary from the proceedings record and the arXiv abstract.
- Mathematical contribution: Closed-form explicit regulariser for Gaussian noise injections at hidden layers.
- Relation to this study: The modern analysis of the activation-noise arm. It predicts a regularisation effect at sigma_eval = 0 that must be separated from noise tolerance.
- Untested here: The Fourier-domain claims and calibration are not measured.


## 2. Dropout, Gaussian dropout and Bayesian views of noisy weights

### srivastava2014dropout
- Title: Dropout: A Simple Way to Prevent Neural Networks from Overfitting
- Authors: Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, Ruslan Salakhutdinov
- Venue: Journal of Machine Learning Research 15(56), 1929 to 1958, 2014
- URL: https://jmlr.org/papers/v15/srivastava14a.html
- Main result: Randomly dropping units during training reduces overfitting across vision, speech and text benchmarks. The paper also reports a multiplicative Gaussian variant, with noise drawn from N(1, sigma^2), that performs about as well as Bernoulli dropout. The Gaussian variant is described from the paper's text, not reread in full for this audit.
- Mathematical contribution: Dropout as approximate model averaging over thinned networks; the Gaussian multiplicative variant.
- Relation to this study: Activation noise x(1 + eps) is Gaussian dropout with a small variance. Bernoulli dropout is a baseline so that any benefit of multiplicative noise can be compared against the standard method of the same family.
- Untested here: Max-norm constraints and the large dropout rates used in the paper.

### wang2013fast
- Title: Fast Dropout Training
- Authors: Sida Wang, Christopher Manning
- Venue: Proceedings of the 30th International Conference on Machine Learning, PMLR 28(2), 118 to 126, 2013
- URL: https://proceedings.mlr.press/v28/wang13a.html
- Main result: Replaces Monte Carlo dropout sampling with a Gaussian approximation of the pre-activation distribution, which gives a faster deterministic objective with similar regularisation. Summary from the PMLR record and abstract.
- Mathematical contribution: Central-limit Gaussian approximation of summed dropout noise.
- Relation to this study: Explains why Bernoulli and Gaussian multiplicative noise of matched variance should behave alike after summation over many inputs, which is the logic behind the matched-variance uniform-noise test.
- Untested here: The deterministic fast-dropout objective.

### kingma2015variational
- Title: Variational Dropout and the Local Reparameterization Trick
- Authors: Durk P. Kingma, Tim Salimans, Max Welling
- Venue: Advances in Neural Information Processing Systems 28, 2015
- URL: https://proceedings.neurips.cc/paper_files/paper/2015/hash/bc7316929fe1545bf0b98d114ee3ecb8-Abstract.html
- Main result: Shows that Gaussian dropout corresponds to variational inference with a particular posterior family, introduces the local reparameterisation trick to cut gradient variance, and learns dropout rates. Summary from the proceedings record and abstract.
- Mathematical contribution: Multiplicative Gaussian weight noise with variance alpha w^2 as a variational posterior; local reparameterisation.
- Relation to this study: The weight-noise arm W(1 + eps) has exactly this form with a fixed alpha = sigma^2. APTC's per-layer sigma_l is analogous to learned per-layer alpha, but chosen by a cost rule rather than by the evidence lower bound.
- Untested here: Learned noise rates and the variational objective.

### gal2016dropout
- Title: Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning
- Authors: Yarin Gal, Zoubin Ghahramani
- Venue: Proceedings of the 33rd International Conference on Machine Learning, PMLR 48, 1050 to 1059, 2016
- URL: https://proceedings.mlr.press/v48/gal16.html
- Main result: Casts dropout training as approximate Bayesian inference in a deep Gaussian process and uses test-time dropout to estimate predictive uncertainty. Summary from the PMLR record and abstract.
- Mathematical contribution: Equivalence between dropout objectives and a variational approximation to a deep Gaussian process.
- Relation to this study: Gives the Bayesian reading of keeping noise on at evaluation. When sigma_eval > 0 the study is evaluating a single noisy sample, not the averaged predictive, which is the regime of analog hardware.
- Untested here: Uncertainty estimates and Monte Carlo averaging over noise samples.

### graves2011practical
- Title: Practical Variational Inference for Neural Networks
- Authors: Alex Graves
- Venue: Advances in Neural Information Processing Systems 24, 2011
- URL: https://proceedings.neurips.cc/paper_files/paper/2011/hash/7eb3c8be3d411e8ebfab08eba5f49632-Abstract.html
- Main result: A stochastic variational method with Gaussian weight posteriors that scales to large networks, linked to minimum description length and usable to prune weights. Summary from the proceedings record and abstract.
- Mathematical contribution: Gaussian weight-noise training as minimisation of a description-length bound.
- Relation to this study: A weight that tolerates large relative noise carries few bits in the MDL sense. This is the information-theoretic link between noise tolerance and precision that the proxy energy model leans on informally.
- Untested here: Description lengths and pruning are not computed.

### blundell2015weight
- Title: Weight Uncertainty in Neural Network
- Authors: Charles Blundell, Julien Cornebise, Koray Kavukcuoglu, Daan Wierstra
- Venue: Proceedings of the 32nd International Conference on Machine Learning, PMLR 37, 1613 to 1622, 2015
- URL: https://proceedings.mlr.press/v37/blundell15.html
- Main result: Bayes by Backprop learns a distribution over weights with a reparameterised variational objective and reports regularisation comparable to dropout on MNIST. Summary from the PMLR record and abstract.
- Mathematical contribution: Reparameterised gradient of a variational free energy over Gaussian weights.
- Relation to this study: Background for treating per-weight noise variance as a learned quantity; GAI-007 fixes it instead.
- Untested here: Learned posteriors, scale-mixture priors.


## 3. Gradient noise, batch size and weight averaging (confounders)

### keskar2017large
- Title: On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima
- Authors: Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, Mikhail Smelyanskiy, Ping Tak Peter Tang
- Venue: International Conference on Learning Representations (ICLR), 2017 (venue from the arXiv record comment)
- URL: https://arxiv.org/abs/1609.04836
- Main result: Large-batch training tends to converge to sharp minima that generalise worse, while small batches find flatter minima, which the authors attribute to gradient noise. Summary from the arXiv abstract.
- Mathematical contribution: Sharpness measure for minima and its empirical link to the generalisation gap.
- Relation to this study: Flat minima are also expected to tolerate weight perturbations. The small-batch control asks whether extra gradient noise alone gives the same noise tolerance as weight-noise training.
- Untested here: Sharpness is not measured.

### smith2018bayesian
- Title: A Bayesian Perspective on Generalization and Stochastic Gradient Descent
- Authors: Samuel L. Smith, Quoc V. Le
- Venue: International Conference on Learning Representations (ICLR), 2018 (venue from the arXiv record comment)
- URL: https://arxiv.org/abs/1710.06451
- Main result: Explains SGD generalisation through Bayesian evidence and finds an optimal batch size at fixed learning rate, with a noise scale proportional to learning rate times training set size over batch size. Summary from the arXiv abstract.
- Mathematical contribution: SGD as a stochastic differential equation with a noise scale set by learning rate and batch size.
- Relation to this study: Gives the knob the small-batch control turns. Halving the batch roughly doubles the SGD noise scale at fixed learning rate.
- Untested here: The evidence calculation.

### zhu2019anisotropic
- Title: The Anisotropic Noise in Stochastic Gradient Descent: Its Behavior of Escaping from Sharp Minima and Regularization Effects
- Authors: Zhanxing Zhu, Jingfeng Wu, Bing Yu, Lei Wu, Jinwen Ma
- Venue: Proceedings of the 36th International Conference on Machine Learning, PMLR 97, 7654 to 7663, 2019
- URL: https://proceedings.mlr.press/v97/zhu19e.html
- Main result: SGD noise is anisotropic and aligned with the loss curvature, and this structure, not just its magnitude, helps escape sharp minima; isotropic noise of the same size is less effective. Summary from the PMLR record and abstract.
- Mathematical contribution: Escaping-efficiency indicator relating noise covariance to the Hessian.
- Relation to this study: Multiplicative weight noise is not isotropic either: its covariance scales with w^2. Whether that structure matters is a question the study can raise but does not settle.
- Untested here: Noise covariance and Hessian alignment.

### izmailov2018averaging
- Title: Averaging Weights Leads to Wider Optima and Better Generalization
- Authors: Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, Andrew Gordon Wilson
- Venue: Conference on Uncertainty in Artificial Intelligence (UAI), 2018 (venue from the arXiv record comment and the OpenAlex record)
- URL: https://arxiv.org/abs/1803.05407
- Main result: Averaging weights along the SGD trajectory with a cyclical or constant learning rate finds flatter solutions and improves test accuracy on CIFAR and ImageNet models at almost no extra cost. Summary from the arXiv abstract.
- Mathematical contribution: Weight averaging as an approximation to fast geometric ensembling.
- Relation to this study: SWA is the flat-minimum control. If SWA matches noisy training in tolerance to sigma_eval, the tolerance comes from flatness rather than from exposure to the specific noise.
- Untested here: Ensembling and the FGE comparison.


## 4. Noise-aware training for analog, in-memory and mixed-signal hardware

### joshi2020accurate
- Title: Accurate Deep Neural Network Inference Using Computational Phase-Change Memory
- Authors: Vinay Joshi, Manuel Le Gallo, Simon Haefeli, Irem Boybat, S. R. Nandakumar, Christophe Piveteau, Martino Dazzi, Bipin Rajendran, Abu Sebastian, Evangelos Eleftheriou
- Venue: Nature Communications 11, article 2473, 2020
- DOI: 10.1038/s41467-020-16108-9
- Main result: Trains ResNet-type networks with injected weight noise so that weights mapped to phase-change memory lose no appreciable accuracy, and compensates drift through batch-norm parameters. Reports 93.7% on CIFAR-10 and 71.6% top-1 on ImageNet after mapping, and hardware CIFAR-10 accuracy above 93.5% over one day. Summary from the abstract; Zhou et al. (2020) describe Joshi et al.'s noise as additive Gaussian with variance set by the device's weight range.
- Experimental contribution: Noise-aware training verified on real PCM hardware.
- Relation to this study: The main demonstration that noise-injection training transfers to an analog device. GAI-007 does not have such hardware and cannot test transfer.
- Untested here: Drift, programming noise, batch-norm compensation and any real device.

### rasch2023hardware
- Title: Hardware-Aware Training for Large-Scale and Diverse Deep Learning Inference Workloads Using In-Memory Computing-Based Accelerators
- Authors: Malte J. Rasch, Charles Mackin, Manuel Le Gallo, An Chen, Andrea Fasoli, Frédéric Odermatt, Ning Li, S. R. Nandakumar, Pritish Narayanan, Hsinyu Tsai, Geoffrey W. Burr, Abu Sebastian, Vijay Narayanan
- Venue: Nature Communications 14, article 5282, 2023
- DOI: 10.1038/s41467-023-40770-4
- Main result: With a realistic crossbar model, hardware-aware retraining brings convnets, recurrent networks and transformers to iso-accuracy with floating point. Nonidealities that add noise to the inputs or outputs of the crossbar, rather than to the weights, have the largest effect on accuracy. Summary from the abstract.
- Experimental contribution: Large-scale sensitivity study of analog nonidealities under hardware-aware training.
- Relation to this study: The finding that input and output noise hurts more than weight noise is directly comparable to GAI-007's weight-only, activation-only and both arms.
- Untested here: The crossbar simulator, ADC/DAC models, drift and the model sizes used there.

### kariyappa2021noise
- Title: Noise-Resilient DNN: Tolerating Noise in PCM-Based AI Accelerators via Noise-Aware Training
- Authors: Sanjay Kariyappa, Hsinyu Tsai, Katie Spoon, Stefano Ambrogio, Pritish Narayanan, Charles Mackin, An Chen, Moinuddin Qureshi, Geoffrey W. Burr
- Venue: IEEE Transactions on Electron Devices 68(9), 4356 to 4362, 2021
- DOI: 10.1109/TED.2021.3089987
- Main result: Proposes drift regularisation and multiplicative noise training (MNT) for PCM-based analog accelerators and reports up to 12% higher accuracy after one month on convolutional image classifiers and recurrent language models. Summary from the abstract.
- Experimental contribution: Multiplicative weight-noise training evaluated against PCM noise and drift models.
- Relation to this study: The closest named method to GAI-007's weight-noise arm. Multiplicative noise training is established and GAI-007 replicates it at small scale.
- Untested here: Drift regularisation and PCM-specific noise models.

### zhou2020noisy
- Title: Noisy Machines: Understanding Noisy Neural Networks and Enhancing Robustness to Analog Hardware Errors Using Distillation
- Authors: Chuteng Zhou, Prad Kadambi, Matthew Mattina, Paul N. Whatmough
- Venue: arXiv preprint 2001.04974, 2020
- URL: https://arxiv.org/abs/2001.04974
- Main result: Argues that a noisy network loses learning capacity through lost mutual information between input and output, and combines knowledge distillation with noise-injection training, reporting up to twice the noise tolerance of earlier methods, including on ImageNet. Its noise model is additive zero-mean Gaussian on each layer's weights, with standard deviation set relative to the layer's weight range. Summary from the full text.
- Experimental contribution: Distillation plus noise injection; sweeps of training noise against test noise.
- Relation to this study: The train-noise by test-noise grid is the same design as GAI-007's sigma_train by sigma_eval grid. The paper explicitly leaves the noise-energy trade-off out of scope and points to Rekhi et al. (2019).
- Untested here: Distillation; additive range-scaled noise.

### he2019noise
- Title: Noise Injection Adaption: End-to-End ReRAM Crossbar Non-ideal Effect Adaption for Neural Network Mapping
- Authors: Zhezhi He, Jie Lin, Rickard Ewetz, Jiann-Shiun Yuan, Deliang Fan
- Venue: Proceedings of the 56th Annual Design Automation Conference (DAC), 1 to 6, 2019
- DOI: 10.1145/3316781.3317870
- Main result: Builds PytorX, a PyTorch framework that models stuck-at faults, IR drop, thermal, shot and telegraph noise in ReRAM crossbars, and shows that injecting IR-drop statistics as stochastic noise during training makes networks adapt to the crossbar without per-chip retraining. Summary from the abstract.
- Experimental contribution: End-to-end crossbar non-ideality simulation and noise-injection adaption.
- Relation to this study: Another case of training with the noise the hardware will add. GAI-007's noise is generic, not device-derived.
- Untested here: Stuck-at faults, IR drop and device noise models.

### rekhi2019analog
- Title: Analog/Mixed-Signal Hardware Error Modeling for Deep Learning Inference
- Authors: Angad S. Rekhi, Brian Zimmer, Nikola Nedovic, Ningxi Liu, Rangharajan Venkatesan, Miaorong Wang, Brucek Khailany, William J. Dally, C. Thomas Gray
- Venue: Proceedings of the 56th Annual Design Automation Conference (DAC), 1 to 6, 2019
- DOI: 10.1145/3316781.3317770
- Main result: Proposes a generic analog/mixed-signal error model, retrains ResNet-50 on ImageNet with it and recovers much of the lost accuracy (batch normalisation is responsible for most of the recovery). An energy model shows that for ADC-dominated designs there is a direct trade-off between energy efficiency and accuracy, and predicts at least about 300 fJ/MAC for under 0.4% accuracy loss on ResNet-50. Summary from the abstract; Zhou et al. (2020) describe the error model as additive Gaussian noise with variance set by the effective number of bits.
- Experimental contribution: Error model plus energy model linking ENOB to accuracy.
- Relation to this study: The nearest prior work to the energy side of GAI-007: it prices noise through a hardware energy model instead of a phenomenological proxy. Its ENOB-based model is a better-grounded alternative to E(sigma).
- Untested here: ADC energy models and ImageNet scale.

### long2019design
- Title: Design of Reliable DNN Accelerator with Un-reliable ReRAM
- Authors: Yun Long, Xueyuan She, Saibal Mukhopadhyay
- Venue: 2019 Design, Automation and Test in Europe Conference and Exhibition (DATE), 1769 to 1774, 2019
- DOI: 10.23919/DATE.2019.8715178
- Main result: Combines a dynamic fixed-point format with device-variability-aware training, in which stochastic noise is added to the parameters during training, and reports over 20% average improvement in computing accuracy on convolutional and recurrent benchmarks under ReRAM variation. Summary from the abstract.
- Experimental contribution: Variability-aware training with a number format choice.
- Relation to this study: Pairs parameter-noise training with a precision decision, which is close in spirit to combining noise training with APTC.
- Untested here: The dynamic fixed-point format and ReRAM models.

### klachko2019improving
- Title: Improving Noise Tolerance of Mixed-Signal Neural Networks
- Authors: Michael Klachko, Mohammad Reza Mahmoodi, Dmitri Strukov
- Venue: 2019 International Joint Conference on Neural Networks (IJCNN), 1 to 8, 2019
- DOI: 10.1109/IJCNN.2019.8851966
- Main result: A case study of a 6-layer CNN on a mixed-signal accelerator. With noise-robustness methods and adaptive signal clipping the model reaches 80.2% on CIFAR-10 at a 1.4 mW power budget and 87.1% at 6 mW, within 1% of the software baseline; the unoptimised model reaches 67.7% and 78.6% at the same budgets. Summary from the abstract.
- Experimental contribution: Accuracy reported against a power budget for a noise-tolerant CNN.
- Relation to this study: One of the few works that reports accuracy against power for a noise-trained network of similar size to GAI-007's CIFAR-10 CNN. The abstract does not say whether the power figures are measured on a chip or taken from a hardware model.
- Untested here: Signal clipping; any power model of mixed-signal hardware.

### qin2018training
- Title: Training Recurrent Neural Networks against Noisy Computations during Inference
- Authors: Minghai Qin, Dejan Vucinic
- Venue: 2018 52nd Asilomar Conference on Signals, Systems, and Computers, 71 to 75, 2018
- DOI: 10.1109/ACSSC.2018.8645376
- Main result: Deep Noise Injection training makes vanilla RNNs and LSTMs perform consistently over a wide range of inference noise powers, and in some networks improves accuracy even for noise-free inference. Summary from the abstract.
- Experimental contribution: Noise injection for recurrent networks evaluated across inference noise levels.
- Relation to this study: Same design, train with noise and evaluate over a range of inference noise, for a different architecture family. The reported gain at zero inference noise is the regularisation confound GAI-007 controls for.
- Untested here: Recurrent networks.

### merolla2016deep
- Title: Deep Neural Networks Are Robust to Weight Binarization and Other Non-Linear Distortions
- Authors: Paul Merolla, Rathinakumar Appuswamy, John Arthur, Steve K. Esser, Dharmendra Modha
- Venue: arXiv preprint 1606.01981, 2016
- URL: https://arxiv.org/abs/1606.01981
- Main result: Networks trained with weight binarisation are also robust at test time to additive and multiplicative noise and to other non-linear projections; one network reaches 11% CIFAR-10 test error at 0.68 effective bits per weight. Summary from the arXiv abstract.
- Experimental contribution: Test-time distortion sweeps after quantised training.
- Relation to this study: Predicts that the 4-bit QAT baseline may already tolerate multiplicative noise without any noise training, which is why QAT is a baseline.
- Untested here: Binarisation and effective-bit estimates.

### semenova2019fundamental
- Title: Fundamental Aspects of Noise in Analog-Hardware Neural Networks
- Authors: N. Semenova, X. Porte, L. Andreoli, M. Jacquot, L. Larger, D. Brunner
- Venue: Chaos: An Interdisciplinary Journal of Nonlinear Science 29(10), article 103128, 2019
- DOI: 10.1063/1.5120824
- Main result: Analyses signal-to-noise propagation of additive and multiplicative, local and correlated noise through recurrent and deep networks of noisy linear nodes, using noise amplitudes from a physical network. Uncorrelated noise is largely suppressed, while correlated noise can accumulate. Summary from the abstract.
- Mathematical contribution: Analytical SNR at the network output for additive and multiplicative noise.
- Relation to this study: GAI-007 uses independent per-element noise, the regime that Semenova et al. find is suppressed. A correlated-noise arm would be a harder test.
- Untested here: Correlated noise; linear-node analysis.

### borras2024walking
- Title: Walking Noise: On Layer-Specific Robustness of Neural Architectures Against Noisy Computations and Associated Characteristic Learning Dynamics
- Authors: Hendrik Borras, Bernhard Klein, Holger Fröning
- Venue: Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2024), Lecture Notes in Computer Science, 38 to 55, Springer, 2024
- DOI: 10.1007/978-3-031-70359-1_3
- Main result: Injects additive, multiplicative (mean 1) and mixed Gaussian noise into the activations of one layer at a time, during training and evaluation, for MLPs and CNNs on MNIST, CIFAR-10, SVHN and speech commands. Noisy training raises tolerance for all noise types. Additive-noise training grows the weights to improve SNR; multiplicative-noise training, with batch norm, can lead to self-binarisation of activations and extreme tolerance in some layers. Summary from the full arXiv text.
- Experimental contribution: Layer-wise noise tolerance profiles; mixed-noise ordering experiments.
- Relation to this study: The closest experimental design to GAI-007's activation-noise arm and to APTC's premise that tolerance differs by layer. GAI-007 adds weight noise, confound controls and a cost model.
- Untested here: Self-binarisation diagnostics; additive and mixed noise.

### sebastian2020memory
- Title: Memory Devices and Applications for In-Memory Computing
- Authors: Abu Sebastian, Manuel Le Gallo, Riduan Khaddam-Aljameh, Evangelos Eleftheriou
- Venue: Nature Nanotechnology 15(7), 529 to 544, 2020
- DOI: 10.1038/s41565-020-0655-z
- Main result: Reviews memory devices (SRAM, flash, resistive, phase-change, magnetic) used for in-memory computing and their applications, including deep learning inference, and the device non-idealities that limit precision. Summary from the record; full text not reread for this audit.
- Experimental contribution: Review.
- Relation to this study: Background on where multiplicative weight noise comes from in real devices (conductance variation is roughly proportional to the programmed value in several technologies).
- Untested here: Every device-level claim.


## 5. Energy of computation versus precision and noise

### horowitz2014energy
- Title: 1.1 Computing's energy problem (and what we can do about it)
- Authors: Mark Horowitz
- Venue: 2014 IEEE International Solid-State Circuits Conference Digest of Technical Papers (ISSCC), 10 to 14, 2014
- DOI: 10.1109/ISSCC.2014.6757323
- Main result: Argues that power, not transistor count, now limits computing performance and that specialised engines are needed. The paper's widely reproduced 45 nm energy table gives about 0.03 pJ for an 8-bit integer add, 0.1 pJ for a 32-bit add, 0.2 pJ for an 8-bit multiply and 3.1 pJ for a 32-bit multiply, with memory accesses costing far more. The table values are quoted from the paper as widely reproduced (for example in Sze et al. 2017) and were not re-checked against the full text during this audit.
- Experimental contribution: Per-operation energy estimates at one technology node.
- Relation to this study: From these numbers adder energy grows roughly linearly with bit width (3.3x for 4x the bits) and multiplier energy roughly quadratically (15.5x for 4x the bits). This is the digital scaling against which the proxy is compared in the energy-model section.
- Untested here: No arithmetic-unit energy is measured; RAPL reports whole-package energy.

### sarpeshkar1998analog
- Title: Analog Versus Digital: Extrapolating from Electronics to Neurobiology
- Authors: Rahul Sarpeshkar
- Venue: Neural Computation 10(7), 1601 to 1638, 1998
- DOI: 10.1162/089976698300017052
- Main result: Compares the resource cost of analog and digital computation and argues that the most efficient form is a hybrid that distributes information over many wires with an optimal SNR per wire. In the paper's cost model, analog resource use grows polynomially with the required SNR while digital cost grows with the number of bits, that is with the logarithm of SNR, so analog wins at low precision and digital at high precision. The cost-model description is from the paper's text as commonly summarised; the abstract states only the hybrid conclusion, and the full text was not reread for this audit.
- Mathematical contribution: Analog and digital cost as functions of precision, and the crossover between them.
- Relation to this study: The canonical source for the claim that thermal-noise-limited analog cost follows a power law in SNR, while digital cost is logarithmic in SNR (linear in bits).
- Untested here: Everything; no analog circuit is involved.

### murmann2021mixed
- Title: Mixed-Signal Computing for Deep Neural Network Inference
- Authors: Boris Murmann
- Venue: IEEE Transactions on Very Large Scale Integration (VLSI) Systems 29(1), 3 to 13, 2021
- DOI: 10.1109/TVLSI.2020.3020286
- Main result: Overview of mixed analog/digital computing for DNN processors. Analog can be more efficient than digital in the low-SNR regime; the paper derives asymptotic array-level efficiency limits and shows single-digit fJ/op is feasible for 4-bit mixed-signal arithmetic, with SNR and amortisation of the analog-digital interfaces as the binding constraints. Summary from the abstract.
- Mathematical contribution: Array-level energy limits as a function of SNR and converter overhead.
- Relation to this study: States that the energy benefit of tolerating noise exists only in a low-SNR window and is eroded by data-converter and memory costs. This bounds how far any sigma-to-energy proxy can be trusted.
- Untested here: Converter energy, memory access energy.

### verma2019inmemory
- Title: In-Memory Computing: Advances and Prospects
- Authors: Naveen Verma, Hongyang Jia, Hossein Valavi, Yinqi Tang, Murat Ozatay, Lung-Yen Chen, Bonan Zhang, Peter Deaville
- Venue: IEEE Solid-State Circuits Magazine 11(3), 43 to 55, 2019
- DOI: 10.1109/MSSC.2019.2922889
- Main result: Reviews the foundational trade-offs of in-memory computing, which reduces data-movement energy but trades it against SNR, and the conditions under which the gains hold. Summary from the abstract; full text not reread for this audit.
- Experimental contribution: Review.
- Relation to this study: Background on the energy-SNR trade-off in IMC.
- Untested here: All hardware claims.

### gonugondla2022fundamental
- Title: Fundamental Limits on Energy-Delay-Accuracy of In-Memory Architectures in Inference Applications
- Authors: Sujan K. Gonugondla, Charbel Sakr, Hassan Dbouk, Naresh R. Shanbhag
- Venue: IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems 41(10), 3188 to 3201, 2022
- DOI: 10.1109/TCAD.2021.3124757
- Main result: Defines compute-SNR metrics for in-memory architectures, derives noise, energy and delay expressions for charge-summing, current-summing and charge-redistribution compute models (validated by Monte Carlo in 65 nm CMOS), and proposes a minimum precision criterion for ADC bits. In their simulations energy falls by 2x (charge summing, current mode) or 4x (charge redistribution) for every 6 dB drop in compute SNR; IMCs also have an upper bound on achievable SNR. Summary from the full arXiv text (Section V and conclusions).
- Mathematical contribution: Closed-form SNR and energy models for IMC; thermal noise terms proportional to kT appear in the noise expressions.
- Relation to this study: A 6 dB drop in SNR doubles the noise standard deviation at fixed signal, so 2x or 4x less energy per 6 dB means E proportional to 1/sigma or 1/sigma^2. This is the strongest primary evidence found that analog energy follows a power law in sigma, not a logarithm.
- Untested here: Circuit simulation; ADC precision assignment.

### garg2023dynamic
- Title: Dynamic Precision Analog Computing for Neural Networks
- Authors: Sahaj Garg, Joe Lou, Anirudh Jain, Zhimu Guo, Bhavin J. Shastri, Mitchell Nahmias
- Venue: IEEE Journal of Selected Topics in Quantum Electronics 29(2), 1 to 12, 2023
- DOI: 10.1109/JSTQE.2022.3218019
- Main result: Relates the effective number of bits of a noisy analog processor to digital bit precision, B = log2((x_max - x_min)/sqrt(12 Var)) + 1, and proposes repeating analog operations and averaging to buy precision. Since redundancy raises energy per MAC linearly while noise adds in quadrature, noise standard deviation scales as 1/sqrt(E). The authors learn a per-layer energy budget for a pre-trained model by maximising log-likelihood minus an energy penalty, and report energy reductions of up to 89% for ResNet-50 and 24% for BERT under shot, thermal and weight noise. Summary from the abstract and full arXiv text.
- Mathematical contribution: ENOB-to-bits relation; E proportional to 1/sigma^2 under averaging; per-layer precision optimisation with an energy penalty.
- Relation to this study: The closest prior work to APTC. It chooses per-layer noise levels to trade energy against accuracy, with an energy model derived from noise physics rather than declared.
- Untested here: Optical and shot-noise models; ImageNet and BERT scale.

### moons2017minimum
- Title: Minimum Energy Quantized Neural Networks
- Authors: Bert Moons, Koen Goetschalckx, Nick Van Berckelaer, Marian Verhelst
- Venue: 2017 51st Asilomar Conference on Signals, Systems, and Computers, 1921 to 1925, 2017
- DOI: 10.1109/ACSSC.2017.8335699
- Main result: Models inference energy on a generic hardware platform as a function of bit width and network size and finds the minimum-energy quantised network at iso-accuracy. Energy varies by orders of magnitude across bit widths, and binary or int4 networks typically beat int8 by 2 to 10x at iso-accuracy. Summary from the abstract.
- Mathematical contribution: Energy model of a QNN as a function of precision and model size.
- Relation to this study: Shows that the energy of low precision must be weighed against the larger network needed to keep accuracy. GAI-007's proxy holds the architecture fixed and ignores this.
- Untested here: Width and depth scaling at fixed accuracy.

### sze2017efficient
- Title: Efficient Processing of Deep Neural Networks: A Tutorial and Survey
- Authors: Vivienne Sze, Yu-Hsin Chen, Tien-Ju Yang, Joel S. Emer
- Venue: Proceedings of the IEEE 105(12), 2295 to 2329, 2017
- DOI: 10.1109/JPROC.2017.2761740
- Main result: Survey of hardware and algorithmic methods for efficient DNN processing, with emphasis on data movement as the dominant energy cost and on reduced precision. Summary from the record; full text not reread for this audit.
- Experimental contribution: Survey.
- Relation to this study: Supports counting MACs per layer in APTC's cost while warning that data movement, not arithmetic, often dominates; a MAC-weighted proxy misses this.
- Untested here: Dataflow and memory-hierarchy energy.

### landauer1961irreversibility
- Title: Irreversibility and Heat Generation in the Computing Process
- Authors: Rolf Landauer
- Venue: IBM Journal of Research and Development 5(3), 183 to 191, 1961
- DOI: 10.1147/rd.53.0183
- Main result: Logically irreversible operations such as erasing a bit dissipate at least kT ln 2 of heat.
- Mathematical contribution: Lower bound on dissipation per erased bit.
- Relation to this study: Mentioned only to note that the bound is many orders of magnitude below any arithmetic energy in this study and does not set the noise-energy trade-off for practical hardware.
- Untested here: Not applicable.


## 6. Approximate, stochastic and low-voltage computing; hardware bit errors

### han2013approximate
- Title: Approximate Computing: An Emerging Paradigm for Energy-Efficient Design
- Authors: Jie Han, Michael Orshansky
- Venue: 2013 18th IEEE European Test Symposium (ETS), 1 to 6, 2013
- DOI: 10.1109/ETS.2013.6569370
- Main result: Reviews approximate arithmetic blocks, error and quality measures and algorithm-level techniques that trade exactness for energy. Summary from the abstract.
- Experimental contribution: Survey.
- Relation to this study: Places noise tolerance within the broader approximate-computing literature.
- Untested here: Approximate arithmetic circuits.

### mittal2016survey
- Title: A Survey of Techniques for Approximate Computing
- Authors: Sparsh Mittal
- Venue: ACM Computing Surveys 48(4), 1 to 33, 2016
- DOI: 10.1145/2893356
- Main result: Survey of approximate computing techniques across circuits, architectures and software. Summary from the record; full text not reread for this audit.
- Experimental contribution: Survey.
- Relation to this study: Background reference.
- Untested here: Not applicable.

### chippa2013analysis
- Title: Analysis and Characterization of Inherent Application Resilience for Approximate Computing
- Authors: Vinay K. Chippa, Srimat T. Chakradhar, Kaushik Roy, Anand Raghunathan
- Venue: Proceedings of the 50th Annual Design Automation Conference (DAC), 1 to 9, 2013
- DOI: 10.1145/2463209.2488873
- Main result: Proposes the ARC framework, which partitions applications into resilient and sensitive parts and characterises the resilient parts with approximation models, and applies it to 12 recognition, mining and search applications. Summary from the abstract.
- Experimental contribution: Resilience characterisation methodology.
- Relation to this study: APTC's layer-wise sensitivity profile is the network analogue of ARC's resilient/sensitive partition.
- Untested here: Non-neural applications.

### venkataramani2014axnn
- Title: AxNN: Energy-Efficient Neuromorphic Systems Using Approximate Computing
- Authors: Swagath Venkataramani, Ashish Ranjan, Kaushik Roy, Anand Raghunathan
- Venue: Proceedings of the 2014 International Symposium on Low Power Electronics and Design (ISLPED), 27 to 32, 2014
- DOI: 10.1145/2627369.2627613
- Main result: Uses backpropagation to rank neurons by their effect on output quality, approximates the least important ones, and retrains with the approximations in place to recover quality. Summary from the abstract. (The venue is ISLPED 2014 per Crossref, not DATE as sometimes cited.)
- Experimental contribution: Sensitivity-guided approximation plus retraining.
- Relation to this study: An early form of the APTC idea: allocate imprecision where the network is least sensitive and retrain to absorb it.
- Untested here: Neuron-level approximation and the hardware energy model used there.

### gaines1969stochastic
- Title: Stochastic Computing Systems
- Authors: B. R. Gaines
- Venue: Advances in Information Systems Science, 37 to 172, Springer US, 1969
- DOI: 10.1007/978-1-4899-5841-9_2
- Main result: Introduces stochastic computing, in which values are encoded as probabilities of random bit streams so that simple gates perform arithmetic, trading precision (which grows only with stream length) for hardware simplicity. Summary from the record and the paper's standard description; full text not reread for this audit.
- Mathematical contribution: Probability-coded arithmetic with precision set by stream length.
- Relation to this study: In stochastic computing, precision improves as one over the square root of stream length, so energy grows as 1/sigma^2 for a target noise sigma. This is another power law, not a log law.
- Untested here: Stochastic bit streams.

### alaghi2013survey
- Title: Survey of Stochastic Computing
- Authors: Armin Alaghi, John P. Hayes
- Venue: ACM Transactions on Embedded Computing Systems 12(2s), 1 to 19, 2013
- DOI: 10.1145/2465787.2465794
- Main result: Surveys stochastic computing, its arithmetic, correlation effects and applications. Summary from the record; full text not reread for this audit.
- Experimental contribution: Survey.
- Relation to this study: Background for the stochastic-computing comparison above.
- Untested here: Not applicable.

### dreslinski2010near
- Title: Near-Threshold Computing: Reclaiming Moore's Law Through Energy Efficient Integrated Circuits
- Authors: Ronald G. Dreslinski, Michael Wieckowski, David Blaauw, Dennis Sylvester, Trevor Mudge
- Venue: Proceedings of the IEEE 98(2), 253 to 266, 2010
- DOI: 10.1109/JPROC.2009.2034764
- Main result: Defines near-threshold computing, with supply voltage near the transistor threshold, which keeps much of the energy saving of subthreshold operation with better performance and variability, and discusses barriers such as variation. Summary from the abstract.
- Experimental contribution: Review and design-space analysis.
- Relation to this study: Voltage scaling is the main way digital hardware actually trades reliability for energy; its errors are bit flips and timing faults, which the bit-flip evaluation in GAI-007 approximates.
- Untested here: Voltage, frequency and variability.

### reagen2016minerva
- Title: Minerva: Enabling Low-Power, Highly-Accurate Deep Neural Network Accelerators
- Authors: Brandon Reagen, Paul Whatmough, Robert Adolf, Saketh Rama, Hyunkwang Lee, Sae Kyu Lee, José Miguel Hernández-Lobato, Gu-Yeon Wei, David Brooks
- Venue: 2016 ACM/IEEE 43rd Annual International Symposium on Computer Architecture (ISCA), 267 to 278, 2016
- DOI: 10.1109/ISCA.2016.32
- Main result: Co-designs a DNN accelerator across algorithm, architecture and circuit. Fine-grained data-type optimisation cuts power 1.5x, pruning small activations 2.0x, and SRAM fault detection with domain-aware mitigation at lowered voltage a further 2.7x, for 8.1x total without loss of model accuracy on five datasets. Summary from the abstract.
- Experimental contribution: Simulated and characterised power savings from precision, pruning and low-voltage SRAM.
- Relation to this study: A measured-in-design decomposition of savings in which reduced precision and voltage scaling with fault mitigation are separate multiplicative factors. It is evidence that per-layer precision and error tolerance both buy energy, in digital hardware, through different mechanisms.
- Untested here: Pruning, fault detection, SRAM voltage.

### kim2018matic
- Title: MATIC: Learning Around Errors for Efficient Low-Voltage Neural Network Accelerators
- Authors: Sung Kim, Patrick Howe, Thierry Moreau, Armin Alaghi, Luis Ceze, Visvesh Sathe
- Venue: 2018 Design, Automation and Test in Europe Conference and Exhibition (DATE), 1 to 6, 2018
- DOI: 10.23919/DATE.2018.8341970
- Main result: Memory-adaptive training around the bit errors of voltage-overscaled weight SRAM, with in-situ canary bit-cells, allows 60 to 80 mV of overscaling and a 3.3x total energy reduction against nominal voltage on a fabricated 65 nm accelerator. Summary from the abstract.
- Experimental contribution: Silicon measurement of training-around-errors at low voltage.
- Relation to this study: The clearest silicon evidence that training against hardware errors converts into measured energy savings. GAI-007's bit-flip evaluation uses random flips without chip profiling.
- Untested here: Chip-specific error maps and canaries.

### chandramoorthy2019resilient
- Title: Resilient Low Voltage Accelerators for High Energy Efficiency
- Authors: Nandhini Chandramoorthy, Karthik Swaminathan, Martin Cochet, Arun Paidimarri, Schuyler Eldridge, Rajiv V. Joshi, Matthew M. Ziegler, Alper Buyuktosunoglu, Pradip Bose
- Venue: 2019 IEEE International Symposium on High Performance Computer Architecture (HPCA), 147 to 158, 2019
- DOI: 10.1109/HPCA.2019.00034
- Main result: Application-aware supply-voltage boosting for embedded SRAM lets a DNN accelerator run at very low voltage most of the time, with a framework to characterise the accuracy-energy trade-off of low-voltage SRAM errors; demonstrated on a 14 nm accelerator chip. Summary from the abstract.
- Experimental contribution: Low-voltage SRAM error characterisation on silicon.
- Relation to this study: Source of the profiled SRAM bit-error data that Stutz et al. (2021) use; a real record of how bit-error rate rises as voltage falls.
- Untested here: Voltage boosting.

### stutz2021bit
- Title: Bit Error Robustness for Energy-Efficient DNN Accelerators
- Authors: David Stutz, Nandhini Chandramoorthy, Matthias Hein, Bernt Schiele
- Venue: Proceedings of Machine Learning and Systems 3, 569 to 598, 2021
- URL: https://proceedings.mlsys.org/paper_files/paper/2021/hash/2f9b1b6b29361118f630783c19891ea0-Abstract.html
- Main result: Robust fixed-point quantisation, weight clipping and random bit error training (RandBET) make quantised weights tolerant to random bit errors. On CIFAR-10, energy can be cut by about 20% with under 1% accuracy loss for an 8-bit network, and about 30% at 2.5% loss for 4-bit networks. The paper states that dynamic power varies quadratically with voltage and that bit-error rate rises exponentially as voltage falls below Vmin, using 14 nm SRAM measurements and simulated access energy. Summary from the full arXiv text.
- Experimental contribution: Bit-error training evaluated on random and profiled SRAM error patterns, with an energy-versus-voltage curve.
- Relation to this study: The direct counterpart of GAI-007's int8 bit-flip evaluation and the best source for how a real digital energy saving relates to an error rate.
- Untested here: Weight clipping, RandBET, profiled chip errors.

### koppula2019eden
- Title: EDEN: Enabling Energy-Efficient, High-Performance Deep Neural Network Inference Using Approximate DRAM
- Authors: Skanda Koppula, Lois Orosa, A. Giray Yağlıkçı, Roknoddin Azizi, Taha Shahroodi, Konstantinos Kanellopoulos, Onur Mutlu
- Venue: Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO), 166 to 181, 2019
- DOI: 10.1145/3352460.3358280
- Main result: Retrains DNNs for a target approximate DRAM device (reduced voltage and latency, higher bit error rates) and maps each data type to a DRAM partition with matching error tolerance. Within 1% of original accuracy it reports average DRAM energy reductions of 21%, 37%, 31% and 32% on CPU, GPU and two accelerator architectures, using error models from real DRAM devices. Summary from the abstract.
- Experimental contribution: Error-aware retraining with device-derived DRAM error models; per-data-type tolerance mapping.
- Relation to this study: Its per-data-type mapping of error tolerance to memory partitions is a hardware version of APTC's per-layer allocation. Energy is DRAM energy, not compute.
- Untested here: DRAM timing and voltage, memory mapping.


## 7. Low precision, quantization and mixed-precision allocation

### gupta2015deep
- Title: Deep Learning with Limited Numerical Precision
- Authors: Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, Pritish Narayanan
- Venue: Proceedings of the 32nd International Conference on Machine Learning, PMLR 37, 1737 to 1746, 2015
- URL: https://proceedings.mlr.press/v37/gupta15.html
- Main result: Training with 16-bit fixed point and stochastic rounding matches 32-bit floating point accuracy, while round-to-nearest fails. Summary from the PMLR record and abstract.
- Mathematical contribution: Stochastic rounding as unbiased noise in low-precision training.
- Relation to this study: Stochastic rounding is a form of zero-mean quantisation noise during training, close to additive noise injection.
- Untested here: Low-precision training arithmetic.

### courbariaux2015binaryconnect
- Title: BinaryConnect: Training Deep Neural Networks with Binary Weights during Propagations
- Authors: Matthieu Courbariaux, Yoshua Bengio, Jean-Pierre David
- Venue: Advances in Neural Information Processing Systems 28, 2015
- URL: https://proceedings.neurips.cc/paper_files/paper/2015/hash/3e15cc11f979ed25912dff5b0669f2cd-Abstract.html
- Main result: Trains with binary weights in the forward and backward passes while keeping real-valued weights for updates, reaching near state-of-the-art results on MNIST, CIFAR-10 and SVHN at the time; the authors note binarisation acts as a regulariser like dropout. Summary from the proceedings record and abstract.
- Mathematical contribution: Deterministic and stochastic binarisation with real-valued shadow weights.
- Relation to this study: Links quantisation to noise regularisation; background for the QAT baseline.
- Untested here: Binary weights.

### hubara2018quantized
- Title: Quantized Neural Networks: Training Neural Networks with Low Precision Weights and Activations
- Authors: Itay Hubara, Matthieu Courbariaux, Daniel Soudry, Ran El-Yaniv, Yoshua Bengio
- Venue: Journal of Machine Learning Research 18(187), 1 to 30, 2018
- URL: https://jmlr.org/papers/v18/16-456.html
- Main result: Trains networks with low-precision weights and activations using straight-through gradients, and reports accuracy close to full precision at a few bits on standard benchmarks. Summary from the JMLR record and abstract.
- Mathematical contribution: Quantised forward pass with straight-through backward pass for weights and activations.
- Relation to this study: The method family of the 4-bit QAT baseline.
- Untested here: Quantised gradients.

### jacob2018quantization
- Title: Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference
- Authors: Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko
- Venue: 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2704 to 2713, 2018
- DOI: 10.1109/CVPR.2018.00286
- Main result: An affine integer quantisation scheme with simulated quantisation during training that permits integer-only inference, with good accuracy-latency trade-offs on mobile CPUs. Summary from the record and the paper's standard description.
- Mathematical contribution: Affine (scale and zero-point) quantisation and fake-quantisation training.
- Relation to this study: Defines the int8 weight format used for the bit-flip evaluation and the post-training quantisation baseline.
- Untested here: Integer-only kernels and latency.

### esser2020learned
- Title: Learned Step Size Quantization
- Authors: Steven K. Esser, Jeffrey L. McKinstry, Deepika Bablani, Rathinakumar Appuswamy, Dharmendra S. Modha
- Venue: International Conference on Learning Representations (ICLR), 2020 (venue from the arXiv record comment)
- URL: https://arxiv.org/abs/1902.08153
- Main result: Learns each layer's quantiser step size with a scaled gradient, reaching full-precision ImageNet accuracy with 3-bit weights and activations. Summary from the arXiv abstract.
- Mathematical contribution: Gradient of the loss with respect to the quantiser step size, with gradient scaling.
- Relation to this study: A per-layer precision parameter learned by gradient; contrast with APTC, which picks per-layer sigma by a cost rule.
- Untested here: Learned step sizes.

### nagel2021white
- Title: A White Paper on Neural Network Quantization
- Authors: Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort
- Venue: arXiv preprint 2106.08295, 2021
- URL: https://arxiv.org/abs/2106.08295
- Main result: Practical guide to post-training quantisation and quantisation-aware training, starting from a hardware-motivated view of quantisation noise and giving standard pipelines. Summary from the arXiv abstract.
- Mathematical contribution: Quantisation treated as added noise; standard PTQ and QAT recipes.
- Relation to this study: Reference recipe for the PTQ and QAT baselines, and for treating quantisation error as noise of variance Delta^2/12.
- Untested here: Cross-layer equalisation, AdaRound and other PTQ refinements.

### bengio2013estimating
- Title: Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation
- Authors: Yoshua Bengio, Nicholas Léonard, Aaron Courville
- Venue: arXiv preprint 1308.3432, 2013
- URL: https://arxiv.org/abs/1308.3432
- Main result: Compares gradient estimators for stochastic or hard non-linear neurons, including the straight-through estimator and injection of additive or multiplicative noise. Summary from the arXiv abstract.
- Mathematical contribution: Straight-through estimator.
- Relation to this study: The gradient rule used in the QAT baseline.
- Untested here: Conditional computation.

### baskin2019uniq
- Title: UNIQ: Uniform Noise Injection for Non-Uniform Quantization of Neural Networks
- Authors: Chaim Baskin, Natan Liss, Eli Schwartz, Evgenii Zheltonozhskii, Raja Giryes, Alex M. Bronstein, Avi Mendelson
- Venue: ACM Transactions on Computer Systems 37(1 to 4), 1 to 15, 2019 (issue dated 2019; published online 2021 per Crossref)
- DOI: 10.1145/3444943
- Main result: Emulates a non-uniform k-quantile quantiser by injecting noise into the weights during training, proposes a bit-operations (BOPs) complexity metric that the authors show is linear in FPGA logic utilisation and power, and reports good accuracy against BOPs on ImageNet models. Summary from the abstract.
- Mathematical contribution: Noise injection as a differentiable stand-in for quantisation; BOPs metric.
- Relation to this study: Uses noise training explicitly as a proxy for low precision and pairs it with a linear-in-bit-operations cost. That cost, applied to bits ~ log2(range/sigma), gives a logarithmic dependence on noise like the GAI-007 proxy.
- Untested here: Non-uniform quantisation and FPGA measurements.

### wang2019haq
- Title: HAQ: Hardware-Aware Automated Quantization With Mixed Precision
- Authors: Kuan Wang, Zhijian Liu, Yujun Lin, Ji Lin, Song Han
- Venue: 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 8604 to 8612, 2019
- DOI: 10.1109/CVPR.2019.00881
- Main result: A reinforcement-learning agent chooses per-layer bit widths using latency and energy feedback from hardware simulators, and reduces latency and energy against fixed 8-bit baselines at similar accuracy. Summary from the record and the paper's standard description.
- Mathematical contribution: Per-layer precision search with hardware-in-the-loop cost.
- Relation to this study: The main precedent for per-layer precision allocation against a hardware cost; APTC does the same with sigma and a declared proxy cost.
- Untested here: RL search and hardware simulators.

### dong2019hawq
- Title: HAWQ: Hessian AWare Quantization of Neural Networks With Mixed-Precision
- Authors: Zhen Dong, Zhewei Yao, Amir Gholami, Michael Mahoney, Kurt Keutzer
- Venue: 2019 IEEE/CVF International Conference on Computer Vision (ICCV), 293 to 302, 2019
- DOI: 10.1109/ICCV.2019.00038
- Main result: Uses the top Hessian eigenvalue of each block to rank sensitivity and assign higher precision to more sensitive blocks. Summary from the record and the paper's standard description.
- Mathematical contribution: Second-order sensitivity ranking for mixed precision.
- Relation to this study: A principled alternative to APTC's empirical per-layer sensitivity; to second order, the expected loss increase from multiplicative noise of variance sigma_l^2 is proportional to sigma_l^2 times a weight-scaled Hessian trace.
- Untested here: Hessian computation.


## 8. Infrastructure: measurement, datasets, software, statistics

### khan2018rapl
- Title: RAPL in Action: Experiences in Using RAPL for Power Measurements
- Authors: Kashif Nizam Khan, Mikael Hirki, Tapio Niemi, Jukka K. Nurminen, Zhonghong Ou
- Venue: ACM Transactions on Modeling and Performance Evaluation of Computing Systems 3(2), article 9, 2018
- DOI: 10.1145/3177754
- Main result: Validates RAPL against external power meters, reports good correlation for package and DRAM domains, and documents update rate, overflow and overhead.
- Experimental contribution: RAPL validation.
- Relation to this study: The measurement basis for the joule figures, which here measure the overhead of simulating noise.
- Untested here: No external-meter validation is repeated.

### krizhevsky2009learning
- Title: Learning Multiple Layers of Features from Tiny Images
- Authors: Alex Krizhevsky
- Venue: Technical Report, University of Toronto, 2009
- URL: https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf
- Main result: Introduces the CIFAR-10 and CIFAR-100 datasets.
- Relation to this study: Source of the CIFAR-10 task.
- Untested here: Not applicable.

### lecun1998gradient
- Title: Gradient-Based Learning Applied to Document Recognition
- Authors: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner
- Venue: Proceedings of the IEEE 86(11), 2278 to 2324, 1998
- DOI: 10.1109/5.726791
- Main result: Convolutional networks trained by gradient descent for handwritten character recognition; the MNIST database.
- Relation to this study: Source of the MNIST task.
- Untested here: Not applicable.

### paszke2019pytorch
- Title: PyTorch: An Imperative Style, High-Performance Deep Learning Library
- Authors: Adam Paszke and 20 co-authors (full list in references.bib, copied from the proceedings record)
- Venue: Advances in Neural Information Processing Systems 32, 2019
- URL: https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html
- Main result: Describes the design of PyTorch.
- Relation to this study: Software used for all models, noise injection and quantisation.
- Untested here: Not applicable.

### efron1994introduction
- Title: An Introduction to the Bootstrap
- Authors: Bradley Efron, R. J. Tibshirani
- Venue: Chapman and Hall/CRC, 1994 (Crossref also lists a 1993 Springer US record, DOI 10.1007/978-1-4899-4541-9)
- DOI: 10.1201/9780429246593
- Main result: Textbook treatment of bootstrap standard errors and confidence intervals.
- Relation to this study: Reference for the percentile bootstrap intervals across seeds used in the decision rule.
- Untested here: Not applicable.


## Comparison matrix

The twelve works closest to GAI-007. "Per abstract" means the cell relies on the abstract only.

| Paper | Authors | Year | Venue | DOI/URL | Hardware setting | Noise model | Training method | Energy measurement methodology | Accuracy evaluation | Main finding | Limitations | Relation to GAI-007 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garg2023dynamic | Garg, Lou, Jain, Guo, Shastri, Nahmias | 2023 | IEEE JSTQE | 10.1109/JSTQE.2022.3218019 | Analog electronic and optical (simulated) | Shot, thermal and weight noise; sigma proportional to 1/sqrt(E) under averaging | Pre-trained weights kept; per-layer energy learned with an energy penalty | Physics-derived energy-per-MAC model, not measured | ResNet-50, BERT and others vs energy per MAC | Up to 89% (ResNet-50) and 24% (BERT) energy reduction from per-layer precision | Simulated hardware; no noise-aware retraining of weights | Closest to APTC; its energy law is a power law, not GAI-007's log proxy |
| borras2024walking | Borras, Klein, Fröning | 2024 | ECML PKDD (LNCS) | 10.1007/978-3-031-70359-1_3 | Abstract noisy hardware | Additive, multiplicative N(1, sigma^2), mixed; per layer, on activations | Noise injected in training and evaluation | None | MLP and CNNs on MNIST, CIFAR-10, SVHN, speech commands; tolerance midpoint per layer | Noise training raises tolerance; multiplicative noise can cause self-binarisation | No energy model; no confound controls | Same activation-noise design and layer-wise view; GAI-007 adds weight noise, controls and cost |
| kariyappa2021noise | Kariyappa et al. | 2021 | IEEE TED | 10.1109/TED.2021.3089987 | PCM analog AI accelerator (modelled) | PCM noise and drift; multiplicative weight noise in training | Multiplicative noise training and drift regularisation | None reported in abstract | CNNs and RNN language models over one month of drift | Up to 12% accuracy gain after one month (per abstract) | Device-specific; per abstract only | Named precedent for the weight-noise arm |
| rekhi2019analog | Rekhi et al. | 2019 | DAC | 10.1145/3316781.3317770 | Analog/mixed-signal (modelled) | Generic AMS error model, additive Gaussian tied to ENOB | Retraining with the error model | Analytical energy model, ADC-dominated | ResNet-50 on ImageNet | Under 0.4% loss needs at least about 300 fJ/MAC; direct energy-accuracy trade-off | Model, not silicon (per abstract) | Grounded alternative to the declared proxy |
| zhou2020noisy | Zhou, Kadambi, Mattina, Whatmough | 2020 | arXiv | 2001.04974 | Analog IMC (abstracted) | Additive Gaussian on weights, sigma relative to layer weight range | Noise injection plus distillation | None; deferred to Rekhi et al. | CIFAR and ImageNet over a train-noise by test-noise grid | Up to 2x noise tolerance over prior methods | Additive only; no energy | Same grid design; no cost side |
| joshi2020accurate | Joshi et al. | 2020 | Nature Communications | 10.1038/s41467-020-16108-9 | Real PCM hardware | Additive weight noise in training; real PCM noise and drift | Noise-injection training plus batch-norm compensation | None | ResNet on CIFAR-10 (hardware) and ImageNet | 93.5% retained on hardware over a day | Single device family | Shows noise training transfers to silicon; GAI-007 cannot test transfer |
| rasch2023hardware | Rasch et al. | 2023 | Nature Communications | 10.1038/s41467-023-40770-4 | Analog IMC (realistic simulator) | Many nonidealities, weight and input/output noise | Hardware-aware retraining | None reported in abstract | Convnets, RNNs, transformers vs floating point | Iso-accuracy achievable; input/output noise hurts most | Simulator-based | Directly comparable to weight vs activation arms |
| klachko2019improving | Klachko, Mahmoodi, Strukov | 2019 | IJCNN | 10.1109/IJCNN.2019.8851966 | Mixed-signal accelerator | Hardware-specific noise | Noise-robustness methods and adaptive clipping | Power budget; measured or modelled not stated in abstract | 6-layer CNN on CIFAR-10 | 87.1% at 6 mW and 80.2% at 1.4 mW | One architecture; per abstract only | Accuracy against power at similar model scale |
| stutz2021bit | Stutz, Chandramoorthy, Hein, Schiele | 2021 | MLSys | proceedings.mlsys.org (2021) | Low-voltage SRAM in DNN accelerators | Random and profiled bit errors in quantised weights | Robust quantisation, clipping, random bit error training | SRAM access energy from circuit simulation vs measured bit-error rate | MNIST, CIFAR-10, CIFAR-100 robust error vs bit-error rate | About 20% energy saving at under 1% loss (8-bit) | SRAM energy only | Counterpart to the int8 bit-flip evaluation |
| koppula2019eden | Koppula et al. | 2019 | MICRO | 10.1145/3352460.3358280 | Approximate DRAM on CPU, GPU, accelerators | Bit errors from real DRAM devices | Error-aware retraining; per-data-type mapping | DRAM energy from models with real-device error profiles | Within 1% of original accuracy | 21% to 37% average DRAM energy reduction | DRAM energy only | Per-data-type tolerance mapping parallels APTC |
| murray1994enhanced | Murray, Edwards | 1994 | IEEE TNN | 10.1109/72.317730 | Analog neural VLSI (motivation) | Synaptic weight noise | Weight-noise injection during training | None | Two classification problems; fault tolerance | Weight noise improves fault tolerance and training | Small MLPs, simulation | Historical origin of the weight-noise arm |
| semenova2019fundamental | Semenova et al. | 2019 | Chaos | 10.1063/1.5120824 | Analog (physical network amplitudes) | Additive and multiplicative, local and correlated | None (analysis of noisy linear nodes) | None | Output SNR, analytical and numerical | Uncorrelated noise suppressed; correlated noise accumulates | Linear nodes | Independent noise in GAI-007 is the benign case |


## Energy-model grounding

What the proxy says. E(sigma) = E0[1 - kappa ln(1 + sigma/sigma0)] falls logarithmically in sigma for sigma much larger than sigma0, is finite and equal to E0 at sigma = 0, and becomes negative when kappa ln(1 + sigma/sigma0) > 1. It is a declared model with kappa and sigma0 fixed in configuration, not fitted to any hardware.

What the sources say, by hardware class.

1. Thermal-noise-limited analog computation. The sources found give power laws. Garg et al. (2023) state that with redundant analog operations energy per MAC grows linearly with the number of repeats while noise adds in quadrature, so the noise standard deviation scales as 1/sqrt(E), that is E proportional to 1/sigma^2. Gonugondla et al. (2022), from circuit-level SNR and energy models validated in 65 nm Monte Carlo, report that energy falls by 2x or 4x for every 6 dB drop in compute SNR, depending on the compute model; a 6 dB drop doubles sigma, so this is E proportional to sigma^-1 or sigma^-2. Their noise terms include kT factors, consistent with an energy per operation that scales with kT times SNR. Sarpeshkar (1998) is the standard source for analog cost growing polynomially in SNR while digital cost grows with log SNR, but that description rests on the paper's text as commonly summarised, not on a reread in this audit. Murmann (2021) states that analog beats digital only in the low-SNR regime and that converter and memory costs limit the gain (per abstract). Stochastic computing (Gaines 1969; Alaghi and Hayes 2013) has the same 1/sigma^2 cost through stream length. A pure power law diverges as sigma goes to 0; real designs fall back to digital precision there, which is outside the analog model.

2. Digital bit-width scaling. Horowitz's 45 nm table (as widely reproduced) has adder energy roughly linear in bit width and multiplier energy roughly quadratic. Garg et al. (2023) give the bridge from noise to bits: B = log2((x_max - x_min)/sqrt(12 Var)) + 1, so B is about log2(range/sigma). Substituting gives E_add proportional to B, which is about c - (1/ln 2) ln(sigma/range): a logarithmic law in sigma. For multipliers, E_mul proportional to B^2 gives a law quadratic in ln sigma. The BOPs metric of Baskin et al. (2019), which the authors report as linear in FPGA logic and power, sits between these, since BOPs scale with the product of weight and activation bits. Moons et al. (2017) show that real minimum-energy quantised networks must also grow in size at lower precision, which a fixed-architecture proxy ignores.

3. Voltage scaling with bit errors. Stutz et al. (2021) state that dynamic power scales quadratically with supply voltage and that SRAM bit-error rate p rises exponentially as voltage falls below Vmin, with measured 14 nm error rates and simulated access energy (about 30% SRAM energy saving at p = 1%). If p grows as exp(-(V - V0)/s), then V is linear in ln p and E proportional to V^2 is, over a narrow range, roughly linear in ln p. This is a derivation from the stated relations, not a law any paper reports, and its variable is a bit-error rate, not a Gaussian sigma. Reagen et al. (2016), Kim et al. (2018, 3.3x total energy at 60 to 80 mV overscaling on silicon), Chandramoorthy et al. (2019) and Koppula et al. (2019, 21% to 37% DRAM energy) give single operating points or averages, not a functional form.

4. Thermodynamic floor. Landauer's kT ln 2 per erased bit is far below all of the above and does not shape the trade-off.

Conclusion. No source found measures or derives E = c - kappa ln(sigma) for Gaussian noise in any hardware. The expectation in the study design holds up on the evidence found: a logarithmic dependence appears when a digital cost linear in bits is re-expressed through bits about log2(range/sigma), while thermal-noise-limited analog and stochastic computing give power laws, E proportional to sigma^-1 or sigma^-2. A related near-logarithmic form also falls out of voltage scaling, but in terms of bit-error rate, and only by derivation. The proxy is therefore illustrative only. Its saving at a given sigma depends entirely on kappa and sigma0. The paper should report results under at least one power-law alternative, E proportional to (1 + sigma/sigma0)^-2 or similar, and should say that a log law corresponds to the digital, linear-in-bits picture, not to analog noise physics. RAPL measurements on a CPU can only show the cost of generating random numbers for simulated noise; they say nothing about either law.


## Novelty determination

Conservative classification: a new comparison within an exploratory study, with replication components. It is not a new mechanism.

Noise-aware training with multiplicative Gaussian weight noise is a replication: Murray and Edwards (1994) did it for analog VLSI, Kingma et al. (2015) analysed it as variational dropout, and Kariyappa et al. (2021) named it multiplicative noise training for PCM accelerators. Multiplicative activation noise is Gaussian dropout (Srivastava et al. 2014; Wang and Manning 2013) and was studied layer by layer by Borras et al. (2024). The train-noise by test-noise grid is the design of Zhou et al. (2020) and Qin and Vucinic (2018). APTC is an extension of existing per-layer allocation: Garg et al. (2023) learn per-layer analog energy budgets with an energy penalty, HAQ and HAWQ allocate per-layer bits against hardware cost or Hessian sensitivity, and AxNN and EDEN map tolerance to layers or data types. APTC's own contribution is a constrained choice of per-layer sigma under a declared MAC-weighted proxy, which is a direct composition of these ideas. Pricing noise in energy has precedents with better-grounded models (Rekhi et al. 2019; Gonugondla et al. 2022; Garg et al. 2023), so the proxy cannot be presented as an energy result.

What is defensible as new is narrower and methodological. (1) A preregistered side-by-side comparison, on small CPU-trainable tasks, of multiplicative weight and activation noise training against the confounds that could explain its gains: dropout, dropout plus noise, weight decay, longer training, SWA and a smaller-batch gradient-noise control, with QAT and PTQ as precision baselines. We did not find a study that runs all of these controls against noise-trained models on a full sigma_train by sigma_eval grid. (2) Transfer tests from Gaussian training noise to matched-variance uniform noise and to int8 bit flips in the same study. (3) A measurement framework that keeps measured CPU energy (RAPL, which can only show simulation overhead) strictly separate from modelled energy, and that tests the decision rule's sensitivity to the proxy's form. These are contributions of comparison and reporting, not of algorithm or physics. The title and abstract should not imply that the study measures an energy saving.

Closest prior works, in order:
1. garg2023dynamic: per-layer noise or precision allocation against a physics-based energy model; the nearest analogue of APTC.
2. borras2024walking: layer-specific multiplicative and additive activation noise in training and evaluation.
3. kariyappa2021noise: multiplicative noise training for analog accelerators.
4. rekhi2019analog: noise-aware retraining plus an energy model of analog error.
5. zhou2020noisy and joshi2020accurate: noise-injection training evaluated over a noise grid, the second on real PCM.
6. stutz2021bit and koppula2019eden: error-aware training with an energy-versus-error-rate link in digital memory.
7. wang2019haq, dong2019hawq, venkataramani2014axnn: per-layer precision or approximation allocation.
8. murray1994enhanced: the original weight-noise-for-fault-tolerance result.


## Not verified, not cited

- Horowitz (2014) energy table values: the record is verified, but the quoted per-operation numbers were not re-checked against the full text (IEEE paywall). They are quoted as widely reproduced and flagged in the entry.
- Sarpeshkar (1998) cost-scaling claims beyond the abstract: record verified; full text not reread. Flagged in the entry.
- Murmann (2008), "A/D converter trends: Power dissipation, scaling and digitally assisted architectures", CICC 2008, DOI 10.1109/CICC.2008.4672032: verified, but its abstract does not state the energy-per-bit scaling of thermal-noise-limited converters, and the full text was not available, so it is left out rather than cited for a claim it may not make in that form.
- Verified but left out to keep the list within 65: Hinton and van Camp (1993), COLT, DOI 10.1145/168304.168306; Hegde and Shanbhag (1999), ISLPED, DOI 10.1145/313817.313834 (algorithmic noise tolerance); Murmann et al. (2015), Asilomar, DOI 10.1109/ACSSC.2015.7421361; Semenova, Larger and Brunner (2022), Neural Networks 146, 151 to 160, DOI 10.1016/j.neunet.2021.11.008 (no abstract in the record); Sakr, Kim and Shanbhag (2017), ICML, PMLR 70, 3007 to 3016; Büchel, Faber and Muir (2022), ICLR, arXiv 2106.05009; Stutz et al. (2022), TPAMI extension, DOI 10.1109/TPAMI.2022.3181972 (seen in OpenAlex only).
- Izmailov et al. (2018): the UAI proceedings PDF on auai.org responded, but no page range or metadata could be read, so the arXiv URL is used with the venue from the arXiv comment.
- Esser et al. (2020): the OpenReview page renders by script and could not be parsed; the ICLR venue comes from the arXiv comment.
- Venkataramani et al. (2014) AxNN: the brief listed DATE 2014; Crossref gives ISLPED 2014 (DOI 10.1145/2627369.2627613), which is used.
- Chandramoorthy et al.: confirmed real; the relevant paper is HPCA 2019 (DOI 10.1109/HPCA.2019.00034).
- No paper was found that trains with multiplicative Gaussian noise and reports a measured (not modelled) energy-accuracy curve for the same models; Klachko et al. (2019) report accuracy against a power budget, and Kim et al. (2018) report silicon energy for error-aware training, but neither uses Gaussian multiplicative noise.


## Search log

All searches run on 2026-12-10. No web search engine was used; all lookups went to public scholarly APIs and publisher or proceedings pages.

Crossref works API (DOI lookups): 10.1162/neco.1995.7.1.108, 10.1162/neco.1996.8.3.643, 10.1109/72.317730, 10.1109/72.105415, 10.1038/s41467-020-16108-9, 10.1038/s41467-023-40770-4, 10.1109/TED.2021.3089987, 10.1145/3316781.3317870, 10.1145/3316781.3317770, 10.1109/TVLSI.2020.3020286, 10.1038/s41565-020-0655-z, 10.1109/ETS.2013.6569370, 10.1145/2893356, 10.7873/DATE.2014.130 (returned an unrelated paper, which led to the AxNN correction), 10.1145/2463209.2488873, 10.1007/978-1-4899-5841-9_2, 10.1145/2465787.2465794, 10.1109/JPROC.2009.2034764, 10.1109/ISCA.2016.32, 10.1145/3352460.3358280, 10.1109/HPCA.2019.00034, 10.23919/DATE.2018.8341970, 10.1109/MSSC.2019.2922889, 10.1109/CVPR.2018.00286, 10.1109/CVPR.2019.00881, 10.1109/ICCV.2019.00038, 10.1109/JPROC.2017.2761740, 10.1145/3444943, 10.1109/JSTQE.2022.3218019, 10.1145/3177754, 10.1109/5.726791, 10.1147/rd.53.0183, 10.1109/ISSCC.2014.6757323.

Crossref bibliographic queries: "AxNN: Energy-efficient neuromorphic systems using approximate computing Venkataramani 2014"; "Analog versus digital: extrapolating from electronics to neurobiology Sarpeshkar"; "Fundamental limits on energy-delay-accuracy of in-memory architectures in inference applications"; "Minimum energy quantized neural networks Moons"; "UNIQ: Uniform noise injection for non-uniform quantization of neural networks"; "Fundamental aspects of noise in analog-hardware neural networks Semenova"; "Understanding and mitigating noise in trained deep neural networks Semenova"; "Dynamic precision analog computing for neural networks Garg"; "Improving noise tolerance of mixed-signal neural networks Klachko"; "An Introduction to the Bootstrap Efron Tibshirani"; "Design of reliable DNN accelerator with un-reliable ReRAM Long"; "Walking Noise: On Layer-Specific Robustness of Neural Architectures against Noisy Computations Borras"; "A/D converter trends: Power dissipation, scaling and digitally assisted architectures Murmann"; "Mixed-signal circuits for embedded machine-learning applications Murmann Bankman"; "Energy-efficient signal processing via algorithmic noise-tolerance Hegde Shanbhag"; "Keeping the neural networks simple by minimizing the description length of the weights".

OpenAlex works API: title searches for "Dropout: a simple way to prevent neural networks from overfitting", "Fast dropout training", "Variational Dropout and the Local Reparameterization Trick", "Regularizing Deep Neural Networks by Noise: Its Interpretation and Optimization", "Practical Variational Inference for Neural Networks", "Explicit Regularisation in Gaussian Noise Injections", "Averaging Weights Leads to Wider Optima and Better Generalization", "Bit Error Robustness for Energy-Efficient DNN Accelerators", "Quantized Neural Networks: Training Neural Networks with Low Precision Weights and Activations"; abstract retrieval by DOI for 30 of the DOI entries above.

arXiv export API: id lookups 1308.3432, 2106.08295, 1902.08153, 2001.04974, 1803.05407, 2106.05009, 1606.01981, 1609.04836, 1710.06451, 2102.06365, 1904.01705, 2006.13977, 2212.10430; searches abs:"multiplicative noise" AND abs:energy AND abs:"neural network" AND abs:analog; abs:"noise-aware training" AND abs:energy AND abs:accuracy; abs:"noise injection" AND abs:analog AND abs:"energy efficiency" AND abs:precision; ti:"Fundamental Limits on Energy-Delay-Accuracy"; au:Murmann AND ti:"Mixed-Signal Computing"; ti:"Analog versus digital" AND au:Sarpeshkar. Full-text PDFs read: 2012.13645, 2102.06365, 2212.10430, 2001.04974, 2006.13977v3.

Proceedings and journal pages (citation metadata): jmlr.org/papers/v15/srivastava14a, jmlr.org/papers/v18/16-456; proceedings.mlr.press v28/wang13a, v48/gal16, v37/blundell15, v37/gupta15, v70/sakr17a, v97/zhu19e; proceedings.neurips.cc year listings 2011, 2015, 2017, 2019, 2020 and abstract pages and BibTeX files for Graves, BinaryConnect, variational dropout, Noh et al., PyTorch and Camuto et al.; proceedings.mlsys.org 2021 listing and the Stutz et al. abstract page; auai.org UAI 2018 paper 313 PDF (reachable, no metadata parsed); openreview.net forum rkgO66VKDS (script-rendered, not parsed); cs.toronto.edu CIFAR technical report URL (redirect response).

dblp search API: queries for nine ML titles returned a bot-check page; dblp was not used for any verification.
