"""Noise distributions, quantization and bit flips."""
import math

import numpy as np
import pytest
import torch

from noisecoin.noise_models import (NoiseSetting, bitflip_int8, fake_quantize, multiplicative, quantize,
                                    relative_quantization_sigma)


@pytest.mark.parametrize("kind", ["gaussian", "uniform"])
def test_multiplicative_noise_has_the_stated_moments(kind):
    g = torch.Generator().manual_seed(0)
    t = torch.full((200_000,), 2.0)
    eps = multiplicative(t, 0.1, kind, g) / 2.0 - 1.0
    assert abs(float(eps.mean())) < 1e-3
    assert abs(float(eps.std()) - 0.1) < 1e-3
    if kind == "uniform":
        assert float(eps.abs().max()) <= 0.1 * math.sqrt(3) + 1e-6


def test_zero_noise_is_the_identity_and_draws_nothing():
    g = torch.Generator().manual_seed(1)
    state = g.get_state().clone()
    t = torch.randn(10)
    assert torch.equal(multiplicative(t, 0.0, "gaussian", g), t)
    assert torch.equal(g.get_state(), state)


def test_noise_carries_no_gradient_but_the_operand_does():
    t = torch.ones(5, requires_grad=True)
    y = multiplicative(t, 0.2, "gaussian", torch.Generator().manual_seed(2)).sum()
    y.backward()
    assert t.grad is not None and not torch.allclose(t.grad, torch.ones(5))


def test_settings_by_mode():
    s = NoiseSetting.uniform_layers("weight", 0.1, 3)
    assert s.w(2) == 0.1 and s.a(2) == 0.0 and s.active()
    assert not NoiseSetting.uniform_layers("none", 0.1, 3).active()
    with pytest.raises(ValueError):
        NoiseSetting.uniform_layers("bogus", 0.1, 3)


def test_quantization_grid_and_straight_through_gradient():
    t = torch.linspace(-1, 1, 101, requires_grad=True)
    q = quantize(t.detach(), 3)
    assert len(torch.unique(q)) <= 7
    assert float((q - t.detach()).abs().max()) <= 1 / 3 / 2 + 1e-6
    fake_quantize(t, 3).sum().backward()
    assert torch.allclose(t.grad, torch.ones_like(t))
    assert relative_quantization_sigma(8) == pytest.approx(1 / (127 * math.sqrt(12)))


def test_bitflips_at_zero_rate_equal_int8_quantization_and_flip_at_the_stated_rate():
    t = torch.randn(4000)
    assert torch.allclose(bitflip_int8(t, 0.0, None), quantize(t, 8))
    g = torch.Generator().manual_seed(3)
    changed = (bitflip_int8(t, 0.01, g) != quantize(t, 8)).float().mean()
    assert abs(float(changed) - (1 - 0.99 ** 8)) < 0.01
