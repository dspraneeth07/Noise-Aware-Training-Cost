"""Noisy operations: identity without noise, shared weight noise across a batch, determinism, shapes, counts."""
import torch

from noisecoin.model_architectures import CNN, MLP
from noisecoin.noise_models import NoiseSetting
from noisecoin.noisy_layers import ForwardContext
from noisecoin.resource_accounting import random_numbers_per_forward


def test_clean_forward_equals_the_plain_network():
    m = MLP(5, 8, 3)
    x = torch.randn(4, 5)
    plain = m.l2(torch.relu(m.l1(torch.relu(m.l0(x)))))
    assert torch.allclose(m(x), plain)


def test_cnn_shapes_parameters_and_macs():
    m = CNN()
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert sum(p.numel() for p in m.parameters()) == 136874
    assert m.macs()[0] == 32 * 32 * 16 * 3 * 9 and len(m.input_sizes()) == 4


def test_weight_noise_is_shared_by_the_examples_of_one_forward_call():
    m = MLP(3, 4, 2)
    x = torch.randn(1, 3).repeat(6, 1)
    ctx = ForwardContext(noise=NoiseSetting.uniform_layers("weight", 0.2, 3), gen=torch.Generator().manual_seed(0))
    y = m(x, ctx)
    assert torch.allclose(y, y[:1].expand_as(y))
    ctx = ForwardContext(noise=NoiseSetting.uniform_layers("activation", 0.2, 3), gen=torch.Generator().manual_seed(0))
    y = m(x, ctx)
    assert not torch.allclose(y, y[:1].expand_as(y))


def test_noisy_forward_is_deterministic_given_the_generator():
    m = MLP(3, 4, 2)
    x = torch.randn(5, 3)
    s = NoiseSetting.uniform_layers("combined", 0.1, 3)
    a = m(x, ForwardContext(noise=s, gen=torch.Generator().manual_seed(7)))
    b = m(x, ForwardContext(noise=s, gen=torch.Generator().manual_seed(7)))
    assert torch.equal(a, b)


def test_random_number_count():
    m = MLP(5, 8, 3)
    s = NoiseSetting.uniform_layers("combined", 0.1, 3)
    assert random_numbers_per_forward(m, 4, s) == (5 * 8 + 8 * 8 + 8 * 3) + 4 * (5 + 8 + 8)
    assert random_numbers_per_forward(m, 4, NoiseSetting.uniform_layers("weight", 0.1, 3)) == 5 * 8 + 8 * 8 + 8 * 3
