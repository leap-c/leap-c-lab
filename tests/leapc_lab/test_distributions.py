"""Tests for the bounded distributions and the networks that feed them."""

import pytest
import torch

from leapc_lab import DISTRIBUTION_REGISTRY, create_distribution
from leapc_lab.distributions import Bound, BoxSpace
from leapc_lab.networks import Constant, FiLMNet, GRUNet

NAMES = list(DISTRIBUTION_REGISTRY)


@pytest.fixture(autouse=True)
def double():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(old)


def _space():
    return BoxSpace(
        {
            "margin": Bound(-1.0, 2.0),
            "weights": Bound([0.1, 1.0], [10.0, 100.0], shape=(2,), scale="log"),
        }
    )


def test_space_maps_the_unit_cube_onto_the_box_and_back():
    space = _space()
    u = torch.rand(5, 3)
    x = space.from_unit(u)
    assert (x >= space.low).all() and (x <= space.high).all()
    torch.testing.assert_close(space.to_unit(x), u)
    torch.testing.assert_close(
        space.from_unit(torch.tensor([0.5, 0.5, 0.5])), torch.tensor([0.5, 1, 10])
    )
    named = space.split(x)
    assert named["margin"].shape == (5, 1) and named["weights"].shape == (5, 2)
    torch.testing.assert_close(space.join(named), x)


def test_space_rejects_bounds_that_no_log_scale_can_cover():
    with pytest.raises(ValueError, match="lower bound must be > 0"):
        BoxSpace({"weight": Bound(0.0, 1.0, scale="log")})


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("anchored", [False, True])
def test_samples_are_bounded_and_carry_their_density(name, anchored):
    distribution = create_distribution(name, _space())
    anchor = torch.tensor([0.0, 1.0, 50.0]) if anchored else None
    raw = torch.randn(1000, distribution.raw_size)
    value, log_prob = distribution(raw, anchor=anchor)
    assert (value >= distribution.space.low).all() and (value <= distribution.space.high).all()
    torch.testing.assert_close(
        distribution.log_prob(raw, value, anchor), log_prob, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_density_integrates_to_one(name, scale):
    distribution = create_distribution(name, BoxSpace({"x": Bound(0.5, 4.0, scale=scale)}))
    raw, anchor = torch.tensor([[0.7, -0.3]]), torch.tensor([1.0])
    grid = torch.linspace(0.5, 4.0, 200_001)[1:-1, None]
    density = distribution.log_prob(raw, grid, anchor).exp()
    assert torch.trapezoid(density, grid[:, 0]).item() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_untrained_median_is_the_anchor(name):
    distribution = create_distribution(name, _space())
    anchor = torch.tensor([0.0, 1.0, 50.0])
    value, _ = distribution(
        torch.zeros(4, distribution.raw_size), deterministic=True, anchor=anchor
    )
    torch.testing.assert_close(value, anchor.expand(4, -1))


@pytest.mark.parametrize("name", NAMES)
def test_sample_is_differentiable_in_the_network_output(name):
    distribution = create_distribution(name, _space())
    raw = torch.zeros(8, distribution.raw_size, requires_grad=True)
    value, _ = distribution(raw)
    (grad,) = torch.autograd.grad(value.sum(), raw)
    assert torch.isfinite(grad).all() and (grad.abs().sum(0) > 0).all()


def test_networks_start_near_zero_and_keep_the_batch():
    sequence, vector, context = torch.randn(4, 12, 3), torch.randn(4, 5), torch.randn(4, 2)
    outputs = [
        Constant(6)(vector),
        GRUNet(3, 6)(sequence),
        FiLMNet(5, 2, 6)(vector, context),
    ]
    for out in outputs:
        assert out.shape == (4, 6) and out.abs().max() < 0.1
