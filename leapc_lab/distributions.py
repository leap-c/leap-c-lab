"""Bounded distributions over named planner parameters, as the last layer of a network.

A network outputs ``raw``, two numbers per parameter dimension. A distribution turns them into a
sample inside a :class:`BoxSpace` and its log-density. The sample is differentiable in ``raw``, so
a loss on the closed loop reaches the network through the planner.

Conventions:

* ``raw = 0`` is centred with a moderate spread. With an ``anchor``, the median is the anchor, so
  an untrained network reproduces nominal parameters.
* ``deterministic=True`` returns the median. Unlike the mean, it is mapped onto itself by the
  monotone maps used here (log scale, anchor).
* ``log_prob`` is a density in physical units, summed over the parameter dimensions.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log, pi, prod
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class Bound:
    """Bounds of one named parameter.

    Attributes:
        low: Lower bound, a float or nested sequence broadcastable to ``shape``.
        high: Upper bound, same convention as ``low``.
        shape: Shape of the parameter. For a stage-varying leap-c parameter use
            ``(n_segments, dim)``.
        scale: ``"log"`` spreads the unit interval evenly over orders of magnitude, which suits
            cost weights and other factors. It needs ``low > 0``.
    """

    low: float | Sequence
    high: float | Sequence
    shape: tuple[int, ...] = (1,)
    scale: Literal["linear", "log"] = "linear"


class BoxSpace(nn.Module):
    """Differentiable bijection between the unit cube and a named, bounded parameter box.

    The distributions live on ``(0, 1)^dim``. This module owns the map to physical units and its
    log-determinant, so that log-probabilities are densities in physical units.
    """

    low: Tensor
    high: Tensor
    is_log: Tensor

    def __init__(self, bounds: Mapping[str, Bound]) -> None:
        super().__init__()
        self.bounds = dict(bounds)
        dtype = torch.get_default_dtype()
        lows, highs, logs = [], [], []
        for name, b in self.bounds.items():
            low = torch.as_tensor(b.low, dtype=dtype).expand(b.shape).reshape(-1)
            high = torch.as_tensor(b.high, dtype=dtype).expand(b.shape).reshape(-1)
            if not (
                torch.isfinite(low).all() and torch.isfinite(high).all() and (low < high).all()
            ):
                raise ValueError(f"Bounds of '{name}' must be finite and satisfy low < high.")
            if b.scale == "log" and not (low > 0).all():
                raise ValueError(f"'{name}' uses a log scale, so its lower bound must be > 0.")
            lows.append(low)
            highs.append(high)
            logs.append(torch.full_like(low, b.scale == "log", dtype=torch.bool))
        self.register_buffer("low", torch.cat(lows))
        self.register_buffer("high", torch.cat(highs))
        self.register_buffer("is_log", torch.cat(logs))

    @property
    def dim(self) -> int:
        return self.low.numel()

    def _log_ratio(self) -> Tensor:
        # The dummy 1 keeps log() finite for linear dimensions whose bounds may be <= 0.
        low = torch.where(self.is_log, self.low, 1.0)
        high = torch.where(self.is_log, self.high, 1.0)
        return high.log() - low.log()

    def from_unit(self, u: Tensor) -> Tensor:
        """Map ``u`` in ``[0, 1]`` to physical units."""
        linear = self.low + (self.high - self.low) * u
        log_scaled = self.low * torch.exp(self._log_ratio() * u)
        x = torch.where(self.is_log, log_scaled, linear)
        # Rounding can step over a bound by one ulp. Correct the value, keep the gradient.
        return x + (torch.minimum(torch.maximum(x, self.low), self.high) - x).detach()

    def to_unit(self, x: Tensor) -> Tensor:
        """Inverse of :meth:`from_unit`."""
        linear = (x - self.low) / (self.high - self.low)
        safe_x = torch.where(self.is_log, x, 1.0)
        safe_low = torch.where(self.is_log, self.low, 1.0)
        ratio = torch.where(self.is_log, self._log_ratio(), 1.0)
        return torch.where(self.is_log, (safe_x / safe_low).log() / ratio, linear)

    def log_det(self, u: Tensor) -> Tensor:
        """``log |dx/du|`` summed over the parameter dimensions."""
        ratio = self._log_ratio()
        log_low = torch.where(self.is_log, self.low, 1.0).log()
        log_term = log_low + torch.where(self.is_log, ratio, 1.0).log() + ratio * u
        linear_term = (self.high - self.low).log().expand_as(u)
        return torch.where(self.is_log, log_term, linear_term).sum(-1)

    def split(self, x: Tensor) -> dict[str, Tensor]:
        """Split a flat ``(..., dim)`` tensor into ``{name: (..., *shape)}``.

        The result can be passed as ``params`` to a planner or to ``AcadosDiffMpcTorch``.
        """
        out, start = {}, 0
        for name, b in self.bounds.items():
            size = prod(b.shape)
            out[name] = x[..., start : start + size].reshape(*x.shape[:-1], *b.shape)
            start += size
        return out

    def join(self, values: Mapping[str, Tensor]) -> Tensor:
        """Inverse of :meth:`split`."""
        parts = []
        for name, b in self.bounds.items():
            v = values[name]
            parts.append(v.reshape(*v.shape[: v.ndim - len(b.shape)], -1))
        return torch.cat(parts, -1)

    def extra_repr(self) -> str:
        return ", ".join(
            f"{k}: [{b.low}, {b.high}] {b.shape} {b.scale}" for k, b in self.bounds.items()
        )


class BoundedDistribution(nn.Module, ABC):
    """Independent distributions on the unit cube, pushed into a :class:`BoxSpace`.

    Subclasses define :meth:`unit`. The optional ``anchor`` implements residual learning around a
    nominal parameter vector: it shifts the sample in logit space, so the result stays bounded,
    and ``raw = 0`` puts the median on the anchor.
    """

    def __init__(self, space: BoxSpace) -> None:
        super().__init__()
        self.space = space

    @property
    def raw_size(self) -> int:
        """Size of the network output that this distribution needs."""
        return 2 * self.space.dim

    @abstractmethod
    def unit(self, raw: Tensor) -> "_Unit":
        """Build the distribution on ``(0, 1)`` from ``raw`` of shape ``(*batch, dim, 2)``."""

    def forward(
        self, raw: Tensor, deterministic: bool = False, anchor: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Sample, or take the median.

        Args:
            raw: Network output, ``(*batch, raw_size)``.
            deterministic: Return the median instead of a sample. Its log-density is set to zero.
            anchor: Nominal value in physical units, ``(dim,)`` or ``(*batch, dim)``.

        Returns:
            The value in physical units ``(*batch, dim)`` and its log-density ``(*batch,)``.
        """
        dist = self._distribution(raw)
        if deterministic:
            u = dist.median()
            if anchor is not None:
                u, _ = _shift(torch.logit(_open(u)), self._anchor_logit(anchor))
            return self.space.from_unit(u), u.new_zeros(u.shape[:-1])
        u, logit, log_prob = dist.rsample()
        if anchor is not None:
            u, log_det = _shift(logit, self._anchor_logit(anchor))
            log_prob = log_prob - log_det
        return self.space.from_unit(u), log_prob.sum(-1) - self.space.log_det(u)

    def log_prob(self, raw: Tensor, value: Tensor, anchor: Tensor | None = None) -> Tensor:
        """Log-density of a given ``value``, as needed by PPO or behaviour cloning."""
        dist = self._distribution(raw)
        u_out = _open(self.space.to_unit(value))
        if anchor is None:
            return dist.log_prob(u_out).sum(-1) - self.space.log_det(u_out)
        u, log_det_inverse = _shift(torch.logit(u_out), -self._anchor_logit(anchor))
        return (dist.log_prob(u) + log_det_inverse).sum(-1) - self.space.log_det(u_out)

    def _distribution(self, raw: Tensor) -> "_Unit":
        if raw.shape[-1] != self.raw_size:
            raise ValueError(f"Expected {self.raw_size} raw outputs, got {raw.shape[-1]}.")
        return self.unit(raw.unflatten(-1, (self.space.dim, 2)))

    def _anchor_logit(self, anchor: Tensor) -> Tensor:
        # The nominal value may sit on a bound. Move it slightly inside so its logit is finite.
        return torch.logit(self.space.to_unit(anchor).clamp(1e-4, 1 - 1e-4))


class SquashedGaussian(BoundedDistribution):
    """``tanh`` of a Gaussian. The standard deviation refers to the variable before ``tanh``."""

    def __init__(
        self, space: BoxSpace, std_min: float = 0.02, std_max: float = 2.0, std_init: float = 0.5
    ) -> None:
        super().__init__(space)
        self.log_std = log(std_min), log(std_max), log(std_init)

    def unit(self, raw: Tensor) -> "_Unit":
        return _SquashedNormal(raw[..., 0], _soft_bound(raw[..., 1], *self.log_std).exp())


class Beta(BoundedDistribution):
    """Unimodal Beta, parameterised by its mode and concentration.

    ``alpha = 1 + mode * c`` and ``beta = 1 + (1 - mode) * c``, so ``c -> 0`` is the uniform. Its
    samples are differentiable by implicit reparameterisation, so a fixed seed does not fix the
    noise as it does for :class:`SquashedGaussian`.
    """

    def __init__(
        self,
        space: BoxSpace,
        conc_min: float = 0.05,
        conc_max: float = 500.0,
        conc_init: float = 4.0,
    ) -> None:
        super().__init__(space)
        self.log_conc = log(conc_min), log(conc_max), log(conc_init)

    def unit(self, raw: Tensor) -> "_Unit":
        mode = torch.sigmoid(raw[..., 0])
        conc = _soft_bound(raw[..., 1], *self.log_conc).exp()
        return _Beta(1 + mode * conc, 1 + (1 - mode) * conc)


class _Unit(ABC):
    """Independent distributions on ``(0, 1)``. All methods work elementwise."""

    @abstractmethod
    def rsample(self) -> tuple[Tensor, Tensor, Tensor]:
        """Returns ``(u, logit(u), log_prob(u))``, differentiable in the parameters."""

    @abstractmethod
    def log_prob(self, u: Tensor) -> Tensor: ...

    @abstractmethod
    def median(self) -> Tensor: ...


class _SquashedNormal(_Unit):
    """``u = (tanh(y) + 1) / 2`` with ``y ~ N(mean, std)``."""

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        self.mean, self.std = mean, std

    def _log_prob_y(self, y: Tensor) -> Tensor:
        z = (y - self.mean) / self.std
        normal = -0.5 * z.square() - 0.5 * log(2.0 * pi) - self.std.log()
        return normal - (log(2.0) + F.logsigmoid(2 * y) + F.logsigmoid(-2 * y))

    def rsample(self) -> tuple[Tensor, Tensor, Tensor]:
        y = self.mean + self.std * torch.randn_like(self.mean)
        # Staying in y keeps the log-probability exact even where u rounds to 0 or 1.
        return _open(torch.sigmoid(2 * y)), 2 * y, self._log_prob_y(y)

    def log_prob(self, u: Tensor) -> Tensor:
        return self._log_prob_y(0.5 * torch.logit(_open(u)))

    def median(self) -> Tensor:
        return torch.sigmoid(2 * self.mean)


class _Beta(_Unit):
    def __init__(self, alpha: Tensor, beta: Tensor) -> None:
        self.dist = torch.distributions.Beta(alpha, beta, validate_args=False)
        self.alpha, self.beta = alpha, beta

    def rsample(self) -> tuple[Tensor, Tensor, Tensor]:
        u = _open(self.dist.rsample())
        return u, torch.logit(u), self.log_prob(u)

    def log_prob(self, u: Tensor) -> Tensor:
        return self.dist.log_prob(_open(u))

    def median(self) -> Tensor:
        # Accurate closed-form approximation for alpha, beta > 1.
        return (self.alpha - 1 / 3) / (self.alpha + self.beta - 2 / 3)


def _soft_bound(raw: Tensor, low: float, high: float, init: float) -> Tensor:
    """Smoothly map ``raw`` to ``(low, high)`` such that ``raw = 0`` gives ``init``.

    Unlike ``clamp``, the gradient does not vanish abruptly at the limit.
    """
    t = (init - low) / (high - low)
    return low + (high - low) * torch.sigmoid(raw + log(t / (1.0 - t)))


def _open(u: Tensor) -> Tensor:
    """Clamp to the open unit interval, passing the gradient through."""
    eps = torch.finfo(u.dtype).eps
    return u + (u.clamp(eps, 1.0 - eps) - u).detach()


def _shift(logit: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
    """Shift in logit space. Returns the new ``u`` and the elementwise log-determinant."""
    new = logit + delta
    log_det = F.logsigmoid(new) + F.logsigmoid(-new) - F.logsigmoid(logit) - F.logsigmoid(-logit)
    return _open(torch.sigmoid(new)), log_det
