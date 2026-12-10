"""The networks, as stacks of noisy operations (noisy_layers.py).

    MLP   in -> h -> h -> classes, ReLU                       (Levels A and B)
    CNN   conv3x3(3->c1) ReLU maxpool2, conv3x3(c1->c2) ReLU maxpool2, fc(c2*8*8 -> h) ReLU, fc(h -> classes)
          (Level C, CIFAR-10; the same 136,874-parameter network as GAI-005 with c1=16, c2=32, h=64)

Every network exposes `layers` (the weight-bearing modules in order, so layer index l is the same index used by the
noise settings and the precision allocation) and `macs()`, the multiply-accumulate count of each layer for
one example, used by the operation counts and the MAC-weighted proxy cost, and `input_sizes()`, the number of
elements of each layer's input for one example (the size of its activation-noise draw).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .noisy_layers import ForwardContext, noisy_conv, noisy_linear


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int, classes: int) -> None:
        super().__init__()
        self.l0 = nn.Linear(d_in, hidden)
        self.l1 = nn.Linear(hidden, hidden)
        self.l2 = nn.Linear(hidden, classes)
        self.layers = [self.l0, self.l1, self.l2]
        self.d_in = d_in

    def forward(self, x: torch.Tensor, ctx: ForwardContext | None = None) -> torch.Tensor:
        ctx = ctx or ForwardContext()
        x = x.flatten(1)
        x = F.relu(noisy_linear(0, self.l0, x, ctx))
        x = F.relu(noisy_linear(1, self.l1, x, ctx))
        return noisy_linear(2, self.l2, x, ctx)

    def macs(self) -> list[int]:
        return [m.in_features * m.out_features for m in self.layers]

    def input_sizes(self) -> list[int]:
        """Elements of each layer's input for one example."""
        return [m.in_features for m in self.layers]


class CNN(nn.Module):
    def __init__(self, c1: int = 16, c2: int = 32, hidden: int = 64, classes: int = 10) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, c1, 3, padding=1)
        self.c2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.f1 = nn.Linear(c2 * 8 * 8, hidden)
        self.f2 = nn.Linear(hidden, classes)
        self.layers = [self.c1, self.c2, self.f1, self.f2]

    def forward(self, x: torch.Tensor, ctx: ForwardContext | None = None) -> torch.Tensor:
        ctx = ctx or ForwardContext()
        x = F.max_pool2d(F.relu(noisy_conv(0, self.c1, x, ctx)), 2)
        x = F.max_pool2d(F.relu(noisy_conv(1, self.c2, x, ctx)), 2)
        x = F.relu(noisy_linear(2, self.f1, x.flatten(1), ctx))
        return noisy_linear(3, self.f2, x, ctx)

    def macs(self) -> list[int]:
        c1, c2 = self.c1, self.c2
        return [32 * 32 * c1.out_channels * c1.in_channels * 9, 16 * 16 * c2.out_channels * c2.in_channels * 9,
                self.f1.in_features * self.f1.out_features, self.f2.in_features * self.f2.out_features]

    def input_sizes(self) -> list[int]:
        """Elements of each layer's input for one example."""
        return [3 * 32 * 32, self.c1.out_channels * 16 * 16, self.f1.in_features, self.f2.in_features]


def build_model(spec: dict, d_in: int, classes: int) -> nn.Module:
    if spec["kind"] == "mlp":
        return MLP(d_in, spec["hidden"], classes)
    if spec["kind"] == "cnn":
        return CNN(spec["c1"], spec["c2"], spec["hidden"], classes)
    raise ValueError(spec["kind"])


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
