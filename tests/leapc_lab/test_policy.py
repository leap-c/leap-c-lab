"""Tests for the policy that sets planner parameters, on the pointmass planner."""

import pytest

pytest.importorskip("acados_template", reason="requires a local acados build")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from leapc_lab import create_distribution  # noqa: E402
from leapc_lab.distributions import Bound, BoxSpace  # noqa: E402
from leapc_lab.networks import FiLMNet  # noqa: E402
from leapc_lab.pointmass.planner import PointMassPlanner, PointMassPlannerConfig  # noqa: E402
from leapc_lab.policy import PlannerPolicy  # noqa: E402


@pytest.fixture(autouse=True)
def double():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(old)


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    cfg = PointMassPlannerConfig(dtype=torch.float64)
    return PointMassPlanner(cfg, export_directory=tmp_path_factory.mktemp("pointmass"))


def _policy(planner, name="squashed_gaussian"):
    space = BoxSpace(
        {
            "q_diag_sqrt": Bound(0.5, 1.5, shape=(4,), scale="log"),
            "x_ref": Bound([-1.0, -1.0, -20.0, -20.0], [4.0, 1.0, 20.0, 20.0], shape=(4,)),
        }
    )
    distribution = create_distribution(name, space)
    return PlannerPolicy(FiLMNet(4, 2, distribution.raw_size, width=16), distribution, planner)


def _inputs(batch=3):
    obs = torch.tensor([[1.0, 0.5, 0.1, -0.2, 0.3, -0.1]]).repeat(batch, 1)
    obs[:, 0] += 0.2 * torch.arange(batch)
    return (obs[:, :4], obs[:, 4:]), obs


@pytest.mark.parametrize("name", ["squashed_gaussian", "beta"])
def test_median_of_a_zero_network_is_the_default_parameter_of_the_planner(planner, name):
    features, obs = _inputs()
    policy = _policy(planner, name)
    torch.nn.init.zeros_(policy.net.out.weight)  # an untrained network is only near zero
    out = policy(features, obs, deterministic=True)
    ctx, action, *_ = planner(obs)
    assert out.ok.all() and np.all(ctx.status == 0)
    default = planner.default_param(None)
    for key, value in out.params.items():
        np.testing.assert_allclose(
            value.detach(), np.broadcast_to(default[key], value.shape), atol=1e-3
        )
    torch.testing.assert_close(out.action, action, atol=1e-4, rtol=0)


def test_gradient_reaches_the_network_through_the_solver(planner):
    """Backprop against a central difference along one random direction in weight space."""
    policy = _policy(planner)
    features, obs = _inputs()

    def loss():
        torch.manual_seed(0)  # the same noise in every call
        out = policy(features, obs)
        assert out.ok.all()
        return out.action.square().sum() + 0.1 * out.log_prob.sum()

    params = list(policy.net.parameters())
    grads = torch.autograd.grad(loss(), params)
    generator = torch.Generator().manual_seed(1)
    directions = [torch.randn(p.shape, generator=generator) for p in params]
    backprop = sum(float((g * d).sum()) for g, d in zip(grads, directions, strict=True))
    eps, values = 1e-5, []
    with torch.no_grad():
        for sign in (1, -1):
            for p, d in zip(params, directions, strict=True):
                p += sign * eps * d
            values.append(float(loss()))
            for p, d in zip(params, directions, strict=True):
                p -= sign * eps * d
    assert backprop == pytest.approx((values[0] - values[1]) / (2 * eps), rel=1e-3)


def test_failed_solves_are_reported_and_do_not_poison_the_gradient(planner):
    policy = _policy(planner)
    features, obs = _inputs()
    obs = obs.clone()
    obs[1, :4] = float("nan")
    out = policy(features, obs)
    assert out.ok.tolist() == [True, False, True]
    grads = torch.autograd.grad(out.action[out.ok].sum(), list(policy.net.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)


def test_failed_solve_where_the_loss_ignores_the_solution(planner):
    """leap-c then hands back no gradient at all, not zeros."""
    policy = _policy(planner)
    features, obs = _inputs()
    obs = obs.clone()
    obs[1, :4] = float("nan")
    out = policy(features, obs)
    loss = (0 * out.action[out.ok]).sum() + out.log_prob[out.ok].sum()
    grads = torch.autograd.grad(loss, list(policy.net.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
