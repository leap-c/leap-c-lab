"""A policy that sets the parameters of a planner: network, bounded distribution and planner."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from leapc_lab.distributions import BoundedDistribution
from leapc_lab.planner import ParameterizedPlanner


@dataclass
class PolicyOutput:
    """Action and value of the planner, together with the parameters that produced them.

    Attributes:
        action: First control of the plan, ``(batch, nu)``.
        value: Cost of the plan, ``(batch,)`` or ``(batch, 1)`` as the planner returns it.
        ok: Where the solve succeeded, ``(batch,)``.
        params: Sampled parameters by name, in physical units.
        log_prob: Log-density of ``params``, not of the action, ``(batch,)``.
        ctx: Solver context, to warm-start the next call.
    """

    action: Tensor
    value: Tensor
    ok: Tensor
    params: dict[str, Tensor]
    log_prob: Tensor
    ctx: Any


class PlannerPolicy(nn.Module):
    """``features -> network -> distribution over parameters -> planner -> action``.

    The gradient of a loss on the action reaches the network through the solver sensitivities and
    the sample. Before training, the median parameters are the planner's defaults.

    Args:
        net: Maps the features to ``distribution.raw_size`` outputs, for example a network of
            :mod:`leapc_lab.networks`.
        distribution: Distribution over the parameters. The names of its space must be parameters
            of the planner. Parameters that are not in the space keep their defaults.
        planner: Any :class:`~leapc_lab.planner.ParameterizedPlanner`.
        dtype: Precision used for the solver. acados works in double precision.
    """

    anchor: Tensor

    def __init__(
        self,
        net: nn.Module,
        distribution: BoundedDistribution,
        planner: ParameterizedPlanner,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.net, self.distribution, self.planner, self.dtype = net, distribution, planner, dtype
        space, default = distribution.space, planner.default_param(None)
        anchor = space.join(
            {k: torch.as_tensor(default[k]).reshape(space.bounds[k].shape) for k in space.bounds}
        )
        self.register_buffer("anchor", anchor.to(torch.get_default_dtype()))

    def forward(
        self,
        features: Tensor | Sequence[Tensor],
        obs: Any,
        deterministic: bool = False,
        ctx: Any = None,
    ) -> PolicyOutput:
        """Sample parameters and solve.

        Args:
            features: Input of the network, or several inputs that it takes as arguments.
            obs: Observation of the planner, a tensor or a nested dictionary of tensors.
            deterministic: Use the median parameters instead of a sample.
            ctx: Solver context of the previous call.
        """
        features = (features,) if isinstance(features, Tensor) else features
        value, log_prob = self.distribution(self.net(*features), deterministic, self.anchor)
        params = {k: v.to(self.dtype) for k, v in self.distribution.space.split(value).items()}
        obs = _map(lambda v: v.to(self.dtype), obs)
        ctx, action, _, _, cost = self.planner(obs, params=params, ctx=ctx)
        ok = torch.as_tensor(ctx.status, device=action.device) == 0
        if not ok.all():
            # Sensitivities of a failed solve are garbage and may be NaN. One such row would
            # otherwise poison the gradient of the whole batch.
            def mask(tensor: Tensor) -> None:
                if tensor.requires_grad:
                    failed = ~ok.reshape(-1, *[1] * (tensor.ndim - 1))
                    # leap-c hands back None where the loss does not depend on the solution.
                    tensor.register_hook(
                        lambda g: None if g is None else g.masked_fill(failed, 0.0)
                    )

            _map(mask, obs)
            _map(mask, params)
        return PolicyOutput(action, cost, ok, params, log_prob, ctx)


def _map(fn: Callable[[Tensor], Any], value: Any) -> Any:
    """Apply ``fn`` to every tensor of a nested dictionary."""
    if isinstance(value, Mapping):
        return {k: _map(fn, v) for k, v in value.items()}
    return fn(value) if isinstance(value, Tensor) else value
