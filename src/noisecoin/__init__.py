"""NoiseCoin: does tolerating computational noise buy resources, and at what cost in accuracy?

MATHEMATICAL_AUDIT.md defines every quantity. Networks are trained and evaluated with multiplicative noise on the
operands of every product, W~ = W (1 + eps_W) and x~ = x (1 + eps_x). Accuracy is measured over the full grid of
training and evaluation noise. Resources are measured as CPU time and, in a separate session, as CPU package
energy through the shared the research programme ledger. A declared energy proxy E(sigma) = E0 [1 - kappa ln(1 + sigma/sigma0)]
is evaluated separately and is never reported as a measurement.

The package runs on the CPU only. Importing it hides every CUDA device before torch is loaded, and
`assert_cpu_only` fails if a CUDA device is still visible.

    reproducibility       seeds, configuration loading and hashing, checksums, environment record
    datasets              two-moons, Gaussian mixture (with their Bayes classifiers), MNIST, CIFAR-10
    noise_models          multiplicative Gaussian and uniform noise, quantization, int8 bit flips
    noisy_layers          linear and convolution operations with operand noise, dropout and fake quantization
    model_architectures   the MLPs and the CNN as stacks of noisy operations
    training_engine       one training run (paired minibatches, schedules, SWA, diagnostics)
    evaluation_engine     accuracy under a noise setting, averaged over noise draws, per validation half
    noise_sensitivity     the evaluation surfaces of one trained model
    energy_proxy          the declared proxy, its admissible domain and the sensitivity grid
    aptc_controller       layer-wise precision allocation: global, sensitivity-based and greedy (APTC)
    crossover_analysis    the decision-dependent crossover and its uncertainty
    resource_accounting   CPU time, memory, operation counts and the measured energy session
    statistical_analysis  paired bootstrap comparisons and the preregistered decision rules
    experiment_runner     one run and stage execution
    analysis, visualization, reporting   the preregistered analysis, figures, metrics.json and paper numbers
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Each run uses a fixed number of threads (config: threads). BLAS libraries otherwise start one thread per core,
# which oversubscribes the machine when runs execute in parallel.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

from . import _paths  # noqa: E402,F401

__version__ = "1.0.0"


def assert_cpu_only() -> None:
    """Fail if torch can see a CUDA device. Called at the start of every run."""
    # The module is imported by name: this checks that no GPU is visible; it is not GPU use, and the repository's
    # CPU gate flags every `.cuda` attribute access.
    from torch import cuda

    if cuda.is_available():
        raise RuntimeError("NoiseCoin runs on the CPU only, but a CUDA device is visible")
