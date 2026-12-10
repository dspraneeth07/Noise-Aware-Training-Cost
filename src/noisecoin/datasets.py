"""The four cells' data. Every split is fixed by the configuration's data seed and is the same for every run seed
and every training arm; run seeds change only the initial weights, the minibatch order and the noise.

Level A, two-moons. Class 0 lies on the upper half circle m_0(t) = (cos t, sin t), class 1 on the shifted lower
half circle m_1(t) = (1 - cos t, 0.5 - sin t), t ~ U(0, pi), plus isotropic Gaussian noise of standard deviation s.
The class-conditional density is p(x | y) = (1/pi) * integral_0^pi N(x; m_y(t), s^2 I) dt, evaluated by quadrature,
so the Bayes classifier and its accuracy on the test sample are known.

Level A, Gaussian mixture. Ten classes with equal priors, class means drawn once as N(0, r^2/d I) in d dimensions and
a shared covariance s^2 I. The Bayes classifier is the nearest class mean (exactly), so its accuracy is known.

Level B, MNIST: the official training images split into training and validation sets; the official test set is
sealed. Pixels are scaled to [0, 1] and standardised with the training mean and standard deviation. The files are
checked against their published MD5 sums.

Level C, CIFAR-10: the five official training batches split into training and validation sets; the official test
batch is sealed. Per-channel standardisation with the training statistics. The archive's MD5 is checked.

Validation sets are split into two fixed halves, V1 and V2. Selections made on validation data (the best training
noise for an evaluation noise, the precision allocation) use V1 and are scored on V2, so no reported accuracy is the
one a choice was made on. The test set is read once per run, after training, and stored separately (sealed).
"""
from __future__ import annotations

import gzip
import hashlib
import math
import pickle
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ._paths import DATA_CACHE, SHARED_CACHES

MNIST_FILES = {  # file name: published MD5
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"


@dataclass
class Data:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    classes: int
    d_in: int
    info: dict = field(default_factory=dict)

    @property
    def half(self) -> int:
        return len(self.y_val) // 2


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cached(relative: str, url: str, md5: str) -> Path:
    """The file from the first shared cache that has it, or a fresh download; the MD5 is always checked."""
    target = DATA_CACHE / relative
    if not target.exists():
        for root in SHARED_CACHES[1:]:
            for cand in (root / relative, root / Path(relative).name):
                if cand.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cand, target)
                    break
            if target.exists():
                break
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
    if _md5(target) != md5:
        raise RuntimeError(f"{target}: MD5 does not match the published {md5}; delete it and retry")
    return target


# ---------------------------------------------------------------- Level A ------------------------------------
def moons_sample(g: np.random.Generator, n: int, s: float) -> tuple[np.ndarray, np.ndarray]:
    y = g.integers(0, 2, size=n)
    t = g.uniform(0.0, math.pi, size=n)
    m = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1.0 - np.cos(t), 0.5 - np.sin(t)])
    return (m + s * g.standard_normal((n, 2))).astype(np.float32), y


def moons_bayes_predict(x: np.ndarray, s: float, n_quad: int = 2000) -> np.ndarray:
    """Bayes classifier for two-moons: argmax_y of the class-conditional density, by midpoint quadrature over t."""
    t = (np.arange(n_quad) + 0.5) * math.pi / n_quad
    m0 = np.c_[np.cos(t), np.sin(t)]
    m1 = np.c_[1.0 - np.cos(t), 0.5 - np.sin(t)]
    out = np.empty(len(x), dtype=np.int64)
    for i in range(0, len(x), 2000):
        xb = x[i : i + 2000, None, :].astype(np.float64)
        d0 = np.exp(-((xb - m0) ** 2).sum(-1) / (2 * s * s)).mean(1)
        d1 = np.exp(-((xb - m1) ** 2).sum(-1) / (2 * s * s)).mean(1)
        out[i : i + 2000] = (d1 > d0).astype(np.int64)
    return out


def mixture_means(g: np.random.Generator, classes: int, d: int, r: float) -> np.ndarray:
    return g.standard_normal((classes, d)) * (r / math.sqrt(d))


def mixture_sample(g: np.random.Generator, n: int, means: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    y = g.integers(0, len(means), size=n)
    return (means[y] + s * g.standard_normal((n, means.shape[1]))).astype(np.float32), y


def mixture_bayes_predict(x: np.ndarray, means: np.ndarray) -> np.ndarray:
    d = ((x[:, None, :].astype(np.float64) - means[None]) ** 2).sum(-1)
    return d.argmin(1)


def _synthetic(name: str, dc: dict) -> Data:
    g = np.random.default_rng(int(dc["data_seed"]))
    n = {k: int(dc[f"n_{k}"]) for k in ("train", "val", "test")}
    if dc["kind"] == "moons":
        parts = {k: moons_sample(g, n[k], dc["noise"]) for k in n}
        bayes = moons_bayes_predict(parts["test"][0], dc["noise"])
        classes, d_in, extra = 2, 2, {}
    else:
        means = mixture_means(g, dc["classes"], dc["dim"], dc["radius"])
        parts = {k: mixture_sample(g, n[k], means, dc["scale"]) for k in n}
        bayes = mixture_bayes_predict(parts["test"][0], means)
        classes, d_in, extra = dc["classes"], dc["dim"], {"means_sha256": hashlib.sha256(means.tobytes()).hexdigest()}
    t = {k: (torch.from_numpy(v[0]), torch.from_numpy(v[1].astype(np.int64))) for k, v in parts.items()}
    info = {"task": dc["kind"], "bayes_test_accuracy": float((bayes == parts["test"][1]).mean()),
            "train_sha256": hashlib.sha256(parts["train"][0].tobytes()).hexdigest()[:16], **extra}
    return Data(name, *t["train"], *t["val"], *t["test"], classes, d_in, info)


# ---------------------------------------------------------------- Level B: MNIST --------------------------------
def mnist_arrays() -> dict[str, np.ndarray]:
    def read(name, offset):
        path = _cached(f"mnist/{name}", MNIST_MIRROR + name, MNIST_FILES[name])
        with gzip.open(path) as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)

    return {"x_train": read("train-images-idx3-ubyte.gz", 16).reshape(-1, 28 * 28),
            "y_train": read("train-labels-idx1-ubyte.gz", 8).astype(np.int64),
            "x_test": read("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28 * 28),
            "y_test": read("t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)}


# ---------------------------------------------------------------- Level C: CIFAR-10 -----------------------------
def cifar10_arrays() -> dict[str, np.ndarray]:
    archive = _cached("cifar-10/cifar-10-python.tar.gz", CIFAR_URL, CIFAR_MD5)
    folder = archive.parent / "cifar-10-batches-py"
    if not folder.exists():
        with tarfile.open(archive) as t:
            t.extractall(archive.parent, filter="data")

    def load(name):
        with (folder / name).open("rb") as f:
            b = pickle.load(f, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32), np.asarray(b[b"labels"], dtype=np.int64)

    parts = [load(f"data_batch_{i}") for i in range(1, 6)]
    xte, yte = load("test_batch")
    return {"x_train": np.concatenate([p[0] for p in parts]), "y_train": np.concatenate([p[1] for p in parts]),
            "x_test": xte, "y_test": yte}


def _image(name: str, dc: dict, a: dict, classes: int) -> Data:
    g = np.random.default_rng(int(dc["data_seed"]))
    order = g.permutation(len(a["y_train"]))
    i_tr, i_va = np.sort(order[: dc["n_train"]]), np.sort(order[dc["n_train"] : dc["n_train"] + dc["n_val"]])
    i_va = g.permutation(i_va)                       # V1 and V2 are random halves, not ordered by index
    f = lambda v: torch.from_numpy(v.astype(np.float32) / 255.0)
    xtr, xva, xte = f(a["x_train"][i_tr]), f(a["x_train"][i_va]), f(a["x_test"])
    dims = (0, 2, 3) if xtr.dim() == 4 else None
    mean = xtr.mean(dim=dims, keepdim=True) if dims else xtr.mean()
    std = xtr.std(dim=dims, keepdim=True) if dims else xtr.std()
    xtr, xva, xte = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
    info = {"task": name, "train_indices_sha256": hashlib.sha256(i_tr.tobytes()).hexdigest()[:16],
            "val_indices_sha256": hashlib.sha256(i_va.tobytes()).hexdigest()[:16]}
    d_in = int(np.prod(xtr.shape[1:]))
    return Data(name, xtr, torch.from_numpy(a["y_train"][i_tr]), xva, torch.from_numpy(a["y_train"][i_va]), xte,
                torch.from_numpy(a["y_test"]), classes, d_in, info)


_CACHE: dict[str, Data] = {}


def load_data(cell: str, cfg: dict) -> Data:
    dc = cfg["cells"][cell]["data"]
    key = f"{cell}:{sorted(dc.items())}"
    if key not in _CACHE:
        if dc["kind"] in ("moons", "mixture"):
            _CACHE[key] = _synthetic(cell, dc)
        elif dc["kind"] == "mnist":
            _CACHE[key] = _image("mnist", dc, mnist_arrays(), 10)
        elif dc["kind"] == "cifar10":
            _CACHE[key] = _image("cifar10", dc, cifar10_arrays(), 10)
        else:
            raise ValueError(dc["kind"])
    return _CACHE[key]
