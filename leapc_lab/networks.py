"""Networks that turn a planner's context into the raw output a distribution needs.

Each has the attribute ``out_dim``. The last layer starts near zero, so a distribution with an
anchor starts at the nominal parameters (see :mod:`leapc_lab.distributions`).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Constant(nn.Module):
    """A learned vector that ignores its inputs: classic, context-independent tuning."""

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.value = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor, *_: Tensor) -> Tensor:
        return self.value.expand(x.shape[0], -1)


class GRUNet(nn.Module):
    """Gated recurrent unit over a sequence ``(batch, time, in_dim)``, read at the last step."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 64) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.rnn = nn.GRU(in_dim, width, batch_first=True)
        self.out = _final(width, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.rnn(x)[0][:, -1])


class FiLMNet(nn.Module):
    """Residual MLP whose normalised features are scaled and shifted by a context vector.

    Use it when one input says what to do (``x``) and another what system this is (``context``).
    """

    def __init__(
        self, in_dim: int, context_dim: int, out_dim: int, width: int = 64, depth: int = 2
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.embed = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(_ResidualBlock(width) for _ in range(depth))
        self.film = nn.ModuleList(_final(context_dim, 2 * width, 0.1) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = _final(width, out_dim)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        h = self.embed(x)
        for block, film in zip(self.blocks, self.film, strict=True):
            scale, shift = film(context).chunk(2, -1)
            h = block(h, scale, shift)
        return self.out(self.norm(h))


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, expansion: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, expansion * width)
        self.down = nn.Linear(expansion * width, width)

    def forward(self, h: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        z = self.norm(h) * (1 + scale) + shift
        return h + self.down(F.silu(self.up(z)))


def _final(in_dim: int, out_dim: int, gain: float = 0.01) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer
