"""Linear and convolution operations whose two operands are perturbed (MATHEMATICAL_AUDIT.md, section 1).

For layer l with weight W_l, bias b_l and input x_l, one forward call computes

    y_l = op(x_l (1 + eps_x), W_l (1 + eps_W)) + b_l

eps_x is drawn independently for every element of every example; eps_W is drawn once per forward call and shared by
the examples of the minibatch (a static perturbation of the stored weights for the duration of one pass). Biases are
not perturbed. Dropout (Bernoulli, inverted scaling) acts on the input of every layer after the first. Fake
quantization (straight-through gradient) acts on the weights when `quant_bits` is set. The order inside one layer is:
dropout, activation noise, then the product with the (quantized, then perturbed) weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .noise_models import NoiseSetting, fake_quantize, multiplicative


@dataclass
class ForwardContext:
    noise: NoiseSetting = field(default_factory=NoiseSetting)
    gen: torch.Generator | None = None            # operand noise
    dropout: float = 0.0
    dropout_gen: torch.Generator | None = None
    quant_bits: int | None = None
    weight_override: dict | None = None           # layer index -> weight tensor (post-training quantization, bit flips)


def _operands(layer: int, module: nn.Module, x: torch.Tensor, ctx: ForwardContext):
    if layer > 0 and ctx.dropout > 0.0:
        keep = (torch.rand(x.shape, generator=ctx.dropout_gen) >= ctx.dropout).to(x.dtype)
        x = x * keep / (1.0 - ctx.dropout)
    x = multiplicative(x, ctx.noise.a(layer), ctx.noise.kind, ctx.gen)
    w = module.weight
    if ctx.weight_override is not None and layer in ctx.weight_override:
        w = ctx.weight_override[layer]
    elif ctx.quant_bits:
        w = fake_quantize(w, ctx.quant_bits)
    w = multiplicative(w, ctx.noise.w(layer), ctx.noise.kind, ctx.gen)
    return x, w


def noisy_linear(layer: int, module: nn.Linear, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
    x, w = _operands(layer, module, x, ctx)
    return F.linear(x, w, module.bias)


def noisy_conv(layer: int, module: nn.Conv2d, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
    x, w = _operands(layer, module, x, ctx)
    return F.conv2d(x, w, module.bias, stride=module.stride, padding=module.padding)
