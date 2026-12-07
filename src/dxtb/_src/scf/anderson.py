# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2026 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Anderson SCF converger and its immutable history ``Node``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from tad_mctc.tree import Node, child
from tad_mctc.typing import Tensor

from .converger import (
    SCFConvergerContext,
    SCFConvergerProposal,
    SCFConvergerState,
)
from .data import SCFStep
from .problem import SCFProblem

__all__ = [
    "AndersonConverger",
    "AndersonConvergerSettings",
    "AndersonState",
    "anderson_mix",
]


@dataclass(frozen=True)
class AndersonConvergerSettings:
    """Hyperparameters for Anderson subspace acceleration."""

    damp_init: float = 0.1
    generations: int = 5
    soft_start: bool = True
    diagonal_offset: float | None = 0.01

    def __post_init__(self) -> None:
        if self.generations < 1:
            raise ValueError("Anderson generations must be at least 1.")


class AndersonState(Node):
    """Immutable iterate and residual ring buffers for Anderson mixing."""

    x_hist: Tensor = child()
    f_hist: Tensor = child()


@dataclass(frozen=True)
class AndersonConverger:
    """Anderson (type-I Pulay) fixed-point accelerator."""

    _uses_step: ClassVar[bool] = False
    settings: AndersonConvergerSettings = AndersonConvergerSettings()

    def propose(
        self,
        problem: SCFProblem | None,
        x: Tensor,
        step: SCFStep,
        converger_state: SCFConvergerState | None,
        context: SCFConvergerContext,
    ) -> SCFConvergerProposal:
        """Propose the next iterate using Anderson least-squares extrapolation."""
        del problem, step
        mixed, next_state = anderson_mix(
            x,
            context.proposal_x,
            cast(AndersonState | None, converger_state),
            self.settings,
            context.step,
            transition_active=context.transition_active,
            damp=context.damp,
        )
        return SCFConvergerProposal(x=mixed, state=next_state)


def anderson_mix(
    old: Tensor,
    mapped: Tensor,
    state: AndersonState | None,
    settings: AndersonConvergerSettings,
    step: int,
    transition_active: Tensor | None = None,
    *,
    damp: Tensor | float,
) -> tuple[Tensor, AndersonState]:
    """Perform one Anderson extrapolation step and return updated history."""
    flat_old, flat_map = old.reshape(-1), mapped.reshape(-1)
    if state is None:
        x_h = torch.cat(
            (
                flat_old.unsqueeze(0),
                flat_old.new_zeros((settings.generations, flat_old.numel())),
            ),
            dim=0,
        )
        prev = AndersonState(
            x_hist=x_h,
            f_hist=flat_old.new_zeros(
                (settings.generations + 1, flat_old.numel())
            ),
        )
    else:
        prev = state

    raw = flat_map - flat_old
    f_cur = torch.cat((raw.unsqueeze(0), prev.f_hist[1:]), dim=0)
    x_cur = torch.cat((flat_old.unsqueeze(0), prev.x_hist[1:]), dim=0)

    if step > settings.generations or (step > 1 and not settings.soft_start):
        n = min(step - 1, settings.generations)
        df = f_cur[0] - f_cur[1 : n + 1]
        a = torch.einsum("iv,jv->ij", df, df)
        b = torch.einsum("hv,v->h", df, f_cur[0])
        eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
        if settings.diagonal_offset is not None:
            a = a * torch.where(
                eye != 0, eye + settings.diagonal_offset**2, 1.0
            )

        if transition_active is not None:
            a = torch.where(transition_active, a, eye)
            b = torch.where(transition_active, b, 0.0)

        theta = torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1)
        x_bar = x_cur[0] + torch.einsum(
            "h,hv->v", theta, x_cur[1 : n + 1] - x_cur[0]
        )
        f_bar = f_cur[0] + torch.einsum("h,hv->v", theta, -df)
        mixed = x_bar + damp * f_bar
    else:
        mixed = x_cur[0] + f_cur[0] * settings.damp_init

    rolled_x = torch.roll(x_cur, 1, 0)
    nxt = AndersonState(
        x_hist=torch.cat((mixed.unsqueeze(0), rolled_x[1:]), dim=0),
        f_hist=torch.roll(f_cur, 1, 0),
    )
    if transition_active is not None:
        nxt = AndersonState(
            x_hist=torch.where(transition_active, nxt.x_hist, prev.x_hist),
            f_hist=torch.where(transition_active, nxt.f_hist, prev.f_hist),
        )

    return mixed.reshape_as(mapped), nxt
