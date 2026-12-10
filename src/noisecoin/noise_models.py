"""Noise and precision models applied to tensors (MATHEMATICAL_AUDIT.md, section 2).

Multiplicative noise    t~ = t (1 + eps), eps i.i.d. with mean 0 and standard deviation sigma:
    gaussian            eps ~ N(0, sigma^2)
    uniform             eps ~ U(-sqrt(3) sigma, sqrt(3) sigma)      (same variance, bounded support)
Multiplicative noise preserves zeros and signs only in expectation; for sigma >= 0.3 the Gaussian factor 1 + eps is
negative with probability Phi(-1/sigma) (4e-4 at 0.3), which flips the sign of an operand. The audit discusses
where this model stops describing hardware.

Uniform symmetric quantization to b bits, per tensor:  q(t) = s * clip(round(t / s), -(2^(b-1) - 1), 2^(b-1) - 1),
    s = max|t| / (2^(b-1) - 1). Its error is deterministic given t, bounded by s/2, and additive, not multiplicative.
Bit flips: weights quantized to int8 (two's complement), each of the 8 bits flipped independently with probability
    p, then dequantized. A flip of the sign bit changes a weight by up to the full range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

KINDS = ("gaussian", "uniform")


@dataclass
class NoiseSetting:
    """Per-layer operand noise. sigma_w[l] and sigma_a[l] are the relative standard deviations for the weights and
    the input activations of layer l. An empty list means no noise."""
    sigma_w: list[float] = field(default_factory=list)
    sigma_a: list[float] = field(default_factory=list)
    kind: str = "gaussian"

    @staticmethod
    def uniform_layers(mode: str, sigma: float, n_layers: int, kind: str = "gaussian") -> "NoiseSetting":
        """The same sigma on every layer, for one noise mode (none, weight, activation, combined)."""
        if mode not in ("none", "weight", "activation", "combined"):
            raise ValueError(mode)
        if kind not in KINDS:
            raise ValueError(kind)
        sw = sigma if mode in ("weight", "combined") else 0.0
        sa = sigma if mode in ("activation", "combined") else 0.0
        return NoiseSetting([sw] * n_layers, [sa] * n_layers, kind)

    @staticmethod
    def per_layer(sigmas: list[float], kind: str = "gaussian") -> "NoiseSetting":
        """Combined noise with its own sigma on each layer (used by the precision allocation)."""
        return NoiseSetting(list(sigmas), list(sigmas), kind)

    def w(self, layer: int) -> float:
        return self.sigma_w[layer] if layer < len(self.sigma_w) else 0.0

    def a(self, layer: int) -> float:
        return self.sigma_a[layer] if layer < len(self.sigma_a) else 0.0

    def active(self) -> bool:
        return any(s > 0 for s in self.sigma_w + self.sigma_a)


def multiplicative(t: torch.Tensor, sigma: float, kind: str, gen: torch.Generator | None) -> torch.Tensor:
    """t * (1 + eps) with eps of standard deviation sigma. Differentiable in t; eps carries no gradient."""
    if sigma <= 0.0:
        return t
    if sigma >= 1.0:
        raise ValueError("relative noise sigma must be below 1")
    if kind == "gaussian":
        eps = torch.randn(t.shape, generator=gen, dtype=t.dtype)
    elif kind == "uniform":
        eps = (torch.rand(t.shape, generator=gen, dtype=t.dtype) * 2.0 - 1.0) * math.sqrt(3.0)
    else:
        raise ValueError(kind)
    return t * (1.0 + sigma * eps)


def quantize(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor uniform quantization, returned dequantized (values on the grid)."""
    if bits < 2:
        raise ValueError("need at least 2 bits")
    qmax = 2 ** (bits - 1) - 1
    scale = t.detach().abs().max().clamp_min(1e-12) / qmax
    return torch.clamp(torch.round(t / scale), -qmax, qmax) * scale


def fake_quantize(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantization in the forward pass with a straight-through gradient (Bengio et al. 2013)."""
    return t + (quantize(t, bits) - t).detach()


def bitflip_int8(t: torch.Tensor, p: float, gen: torch.Generator | None) -> torch.Tensor:
    """Quantize to int8, flip each of the 8 bits of every value with probability p, dequantize."""
    scale = t.abs().max().clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int16)
    u8 = (q & 0xFF).to(torch.int16)                          # two's complement byte
    if p > 0:
        flips = (torch.rand((*t.shape, 8), generator=gen) < p).to(torch.int16)
        mask = (flips * (2 ** torch.arange(8, dtype=torch.int16))).sum(-1)
        u8 = u8 ^ mask
    signed = torch.where(u8 >= 128, u8 - 256, u8)
    return signed.to(t.dtype) * scale


def relative_quantization_sigma(bits: int) -> float:
    """Standard deviation of uniform quantization error relative to the tensor's largest magnitude: step / sqrt(12),
    with step = max / (2^(b-1) - 1). Used only to place quantization on the sigma axis for comparison."""
    return 1.0 / ((2 ** (bits - 1) - 1) * math.sqrt(12.0))
