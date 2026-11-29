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
"""Limited-memory Broyden SCF converger (Broyden's first method)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from math import isfinite, sqrt
from typing import cast

import torch
from tad_mctc.tree import Node, child
from torch.utils import _pytree as pytree

from dxtb._src.typing import Tensor

from .converger import (
    SCFConvergerContext,
    SCFConvergerProposal,
    SCFConvergerState,
)
from .data import SCFStep
from .problem import SCFProblem

__all__ = ["BroydenConverger", "BroydenConvergerSettings", "BroydenState"]


def _where_tensor(mask: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Select between tensor leaves ``a`` and ``b`` using boolean ``mask``."""
    return torch.where(mask, a, b)


@dataclass(frozen=True)
class BroydenConvergerSettings:
    """Hyperparameters for limited-memory Broyden quasi-Newton mixing."""

    initial_inverse_scale: float = 0.5
    max_rank: int = 8
    secant_quality_tolerance: float | None = None

    def __post_init__(self) -> None:
        if (
            not isfinite(self.initial_inverse_scale)
            or self.initial_inverse_scale <= 0.0
        ):
            raise ValueError(
                "Broyden initial inverse scale must be finite and positive."
            )
        if self.max_rank < 1:
            raise ValueError("Broyden history rank must be at least 1.")
        tol = self.secant_quality_tolerance
        if tol is not None and not (0.0 <= tol < 1.0):
            raise ValueError(
                "Broyden secant quality tolerance must be in [0, 1)."
            )


class BroydenState(Node):
    """Immutable low-rank inverse-Jacobian history for Broyden mixing."""

    previous_x: Tensor = child()
    previous_f: Tensor = child()
    c_history: Tensor = child()
    d_history: Tensor = child()
    valid_history: Tensor = child(keep_dtype=True)
    history_count: Tensor = child(keep_dtype=True)
    restart_count: Tensor = child(keep_dtype=True)
    last_update_accepted: Tensor = child(keep_dtype=True)


@dataclass(frozen=True)
class BroydenConverger:
    """Limited-memory Broyden quasi-Newton SCF accelerator."""

    settings: BroydenConvergerSettings = BroydenConvergerSettings()

    def propose(
        self,
        problem: SCFProblem | None,
        x: Tensor,
        step: SCFStep,
        converger_state: SCFConvergerState | None,
        context: SCFConvergerContext,
    ) -> SCFConvergerProposal:
        """Update the low-rank inverse Jacobian and propose the next iterate."""
        del problem, step
        flat_x = x.reshape(-1)
        res_f = flat_x - context.proposal_x.reshape(-1)
        old = cast(BroydenState | None, converger_state)
        if old is None:
            zi = torch.zeros((), dtype=torch.int64, device=flat_x.device)
            state = BroydenState(
                previous_x=flat_x,
                previous_f=res_f,
                c_history=flat_x.new_zeros(
                    (self.settings.max_rank, flat_x.numel())
                ),
                d_history=flat_x.new_zeros(
                    (self.settings.max_rank, flat_x.numel())
                ),
                valid_history=torch.zeros(
                    (self.settings.max_rank,),
                    dtype=torch.bool,
                    device=flat_x.device,
                ),
                history_count=zi,
                restart_count=zi.clone(),
                last_update_accepted=torch.zeros(
                    (), dtype=torch.bool, device=flat_x.device
                ),
            )
        else:
            state = _update_inverse(old, flat_x, res_f, self.settings)

        h0 = self.settings.initial_inverse_scale
        delta = -_apply(
            state.c_history, state.d_history, state.valid_history, res_f, h0
        )
        fin = torch.isfinite(delta).all()
        rst = replace(
            state,
            c_history=torch.zeros_like(state.c_history),
            d_history=torch.zeros_like(state.d_history),
            valid_history=torch.zeros_like(state.valid_history),
            history_count=torch.zeros_like(state.history_count),
            restart_count=state.restart_count + 1,
            last_update_accepted=torch.zeros_like(state.last_update_accepted),
        )
        state = pytree.tree_map(partial(_where_tensor, fin), state, rst)
        out = (
            flat_x + context.damp * torch.where(fin, delta, -h0 * res_f)
        ).reshape_as(x)
        if old is not None:
            state = pytree.tree_map(
                partial(_where_tensor, context.transition_active), state, old
            )
        return SCFConvergerProposal(x=out, state=state)


def _apply(
    left: Tensor, right: Tensor, valid: Tensor, vec: Tensor, h0: float
) -> Tensor:
    """Apply ``h0 * I + sum_i c_i d_i^T`` to ``vec`` over valid history slots."""
    coeffs = torch.where(valid, (right * vec.unsqueeze(0)).sum(dim=-1), 0.0)
    return h0 * vec + (left * coeffs.unsqueeze(-1)).sum(dim=0)


def _update_inverse(
    state: BroydenState,
    cur_x: Tensor,
    cur_f: Tensor,
    settings: BroydenConvergerSettings,
) -> BroydenState:
    """Append a Sherman-Morrison rank-1 secant update or restart when full/singular."""
    full = state.history_count >= settings.max_rank
    ec, ed = torch.zeros_like(state.c_history), torch.zeros_like(
        state.d_history
    )
    b_c = torch.where(full, ec, state.c_history)
    b_d = torch.where(full, ed, state.d_history)
    b_val = torch.where(
        full, torch.zeros_like(state.valid_history), state.valid_history
    )
    b_cnt = torch.where(
        full, torch.zeros_like(state.history_count), state.history_count
    )

    h0 = settings.initial_inverse_scale
    s, y = cur_x - state.previous_x, cur_f - state.previous_f
    hy = _apply(b_c, b_d, b_val, y, h0)
    v = _apply(b_d, b_c, b_val, s, h0)
    c = s - hy
    den = torch.dot(y, v)
    ny, nv = torch.linalg.vector_norm(y), torch.linalg.vector_norm(v)
    sc = ny * nv
    qual = den.abs() / torch.where(sc > 0.0, sc, 1.0)
    q_tol = (
        sqrt(torch.finfo(cur_x.dtype).eps)
        if settings.secant_quality_tolerance is None
        else settings.secant_quality_tolerance
    )
    ok = (
        (ny > 0.0)
        & (nv > 0.0)
        & torch.isfinite(den)
        & (den != 0.0)
        & torch.isfinite(sc)
        & torch.isfinite(qual)
        & (qual >= q_tol)
        & torch.isfinite(s).all()
        & torch.isfinite(y).all()
        & torch.isfinite(hy).all()
        & torch.isfinite(v).all()
        & torch.isfinite(c).all()
    )
    d = v / torch.where(ok, den, 1.0)
    ok = ok & torch.isfinite(d).all()
    slot = torch.arange(settings.max_rank, device=cur_x.device) == b_cnt
    ins = slot.unsqueeze(-1) & ok
    return BroydenState(
        previous_x=cur_x,
        previous_f=cur_f,
        c_history=torch.where(ok, torch.where(ins, c.unsqueeze(0), b_c), ec),
        d_history=torch.where(ok, torch.where(ins, d.unsqueeze(0), b_d), ed),
        valid_history=torch.where(
            ok, b_val | (slot & ok), torch.zeros_like(b_val)
        ),
        history_count=torch.where(
            ok, b_cnt + ok.to(torch.int64), torch.zeros_like(b_cnt)
        ),
        restart_count=state.restart_count + (full | ~ok).to(torch.int64),
        last_update_accepted=ok,
    )
