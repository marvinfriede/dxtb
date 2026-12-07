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

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any, ClassVar, cast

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
from .spectral import _scalar_true_host

__all__ = [
    "BroydenConverger",
    "BroydenConvergerSettings",
    "BroydenState",
]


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

    _uses_step: ClassVar[bool] = False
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

        # F(x) = x - G(x); a Broyden rootfinder applies -H F(x)
        delta = -_apply(
            state.c_history, state.d_history, state.valid_history, res_f, h0
        )
        fin = torch.isfinite(delta).all()
        if _scalar_true_host(fin):
            c_fin, d_fin, v_fin = (
                state.c_history,
                state.d_history,
                state.valid_history,
            )
            cnt_fin, rst_fin, acc_fin = (
                state.history_count,
                state.restart_count,
                state.last_update_accepted,
            )
            step_vec = delta
        else:
            c_fin = torch.where(fin, state.c_history, 0.0)
            d_fin = torch.where(fin, state.d_history, 0.0)
            v_fin = state.valid_history & fin
            cnt_fin = torch.where(
                fin, state.history_count, torch.zeros_like(state.history_count)
            )
            rst_fin = state.restart_count + (~fin).to(torch.int64)
            acc_fin = state.last_update_accepted & fin
            step_vec = torch.where(fin, delta, -h0 * res_f)

        act = context.transition_active
        if old is not None and not _scalar_true_host(act):
            next_state = BroydenState(
                previous_x=torch.where(act, state.previous_x, old.previous_x),
                previous_f=torch.where(act, state.previous_f, old.previous_f),
                c_history=torch.where(act, c_fin, old.c_history),
                d_history=torch.where(act, d_fin, old.d_history),
                valid_history=torch.where(act, v_fin, old.valid_history),
                history_count=torch.where(act, cnt_fin, old.history_count),
                restart_count=torch.where(act, rst_fin, old.restart_count),
                last_update_accepted=torch.where(
                    act, acc_fin, old.last_update_accepted
                ),
            )
        elif _scalar_true_host(fin):
            next_state = state
        else:
            next_state = BroydenState(
                previous_x=state.previous_x,
                previous_f=state.previous_f,
                c_history=c_fin,
                d_history=d_fin,
                valid_history=v_fin,
                history_count=cnt_fin,
                restart_count=rst_fin,
                last_update_accepted=acc_fin,
            )

        out = (flat_x + context.damp * step_vec).reshape_as(x)
        return SCFConvergerProposal(x=out, state=next_state)

    def propose_raw(
        self,
        x: Tensor,
        mapped_x: Tensor,
        raw_state: tuple[Any, ...] | None,
        damp: Tensor,
    ) -> tuple[Tensor, tuple[Any, ...]]:
        """Update Broyden history in-place on unwrapped eager CPU tensors."""
        flat_x = x.reshape(-1)
        res_f = flat_x - mapped_x.reshape(-1)
        max_rank = self.settings.max_rank
        h0 = self.settings.initial_inverse_scale
        q_tol = (
            sqrt(torch.finfo(flat_x.dtype).eps)
            if self.settings.secant_quality_tolerance is None
            else self.settings.secant_quality_tolerance
        )
        if raw_state is None:
            c_h = flat_x.new_zeros((max_rank, flat_x.numel()))
            d_h = flat_x.new_zeros((max_rank, flat_x.numel()))
            cnt, rst, acc = 0, 0, False
        else:
            prev_x, prev_f, c_h, d_h, cnt, rst, _ = raw_state
            if cnt >= max_rank:
                cnt = 0
                rst += 1

            s, y = flat_x - prev_x, res_f - prev_f
            if cnt > 0:
                hy = h0 * y + (d_h[:cnt] @ y) @ c_h[:cnt]
                v = h0 * s + (c_h[:cnt] @ s) @ d_h[:cnt]
            else:
                hy, v = h0 * y, h0 * s

            c = s - hy
            den = torch.dot(y, v)
            ny, nv = torch.linalg.vector_norm(y), torch.linalg.vector_norm(v)
            ok = bool(
                (ny > 0.0)
                & (nv > 0.0)
                & torch.isfinite(den)
                & (den != 0.0)
                & (den.abs() >= q_tol * ny * nv)
                & torch.isfinite(c).all()
            )
            if ok:
                d_vec = v / den
                ok = bool(torch.isfinite(d_vec).all())
                if ok:
                    c_h[cnt] = c
                    d_h[cnt] = d_vec
                    cnt += 1

            if not ok:
                cnt = 0
                rst += 1

            acc = ok

        delta = (
            -(h0 * res_f + (d_h[:cnt] @ res_f) @ c_h[:cnt])
            if cnt > 0
            else -h0 * res_f
        )
        if not bool(torch.isfinite(delta).all()):
            cnt = 0
            rst += 1
            acc = False
            delta = -h0 * res_f

        out = (flat_x + damp * delta).reshape_as(x)
        return out, (flat_x, res_f, c_h, d_h, cnt, rst, acc)

    def materialize_raw(
        self, raw_state: tuple[Any, ...] | None
    ) -> BroydenState | None:
        """Convert a ``propose_raw`` tuple into an immutable ``BroydenState``."""
        if raw_state is None:
            return None

        prev_x, prev_f, c_h, d_h, cnt, rst, acc = raw_state
        dev = prev_x.device
        max_rank = self.settings.max_rank
        val_h = torch.arange(max_rank, device=dev) < cnt
        if cnt < max_rank:
            c_h = torch.where(val_h.unsqueeze(-1), c_h, 0.0)
            d_h = torch.where(val_h.unsqueeze(-1), d_h, 0.0)

        return BroydenState(
            previous_x=prev_x,
            previous_f=prev_f,
            c_history=c_h,
            d_history=d_h,
            valid_history=val_h,
            history_count=torch.tensor(cnt, dtype=torch.int64, device=dev),
            restart_count=torch.tensor(rst, dtype=torch.int64, device=dev),
            last_update_accepted=torch.tensor(
                acc, dtype=torch.bool, device=dev
            ),
        )


def _apply(
    left: Tensor, right: Tensor, valid: Tensor, vec: Tensor, h0: float
) -> Tensor:
    """Apply ``h0 * I + sum_i c_i d_i^T`` to ``vec`` over valid history slots."""
    coeffs = torch.where(valid, right @ vec, 0.0)
    return h0 * vec + coeffs @ left


def _update_inverse(
    state: BroydenState,
    cur_x: Tensor,
    cur_f: Tensor,
    settings: BroydenConvergerSettings,
) -> BroydenState:
    """Append a Sherman-Morrison rank-1 secant update or restart when full/singular."""
    full = state.history_count >= settings.max_rank
    if _scalar_true_host(~full):
        b_c, b_d = state.c_history, state.d_history
        b_val, b_cnt = state.valid_history, state.history_count
    else:
        b_c = torch.where(full, 0.0, state.c_history)
        b_d = torch.where(full, 0.0, state.d_history)
        b_val = state.valid_history & ~full
        b_cnt = torch.where(
            full, torch.zeros_like(state.history_count), state.history_count
        )

    # For F(x) = x - G(x), the Sherman-Morrison inverse-Jacobian update is
    # H_new = H + (s - H y) (H^T s)^T / (y^T H^T s) = H + c d^T.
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
    ok_den = (
        (ny > 0.0)
        & (nv > 0.0)
        & torch.isfinite(den)
        & (den != 0.0)
        & torch.isfinite(qual)
        & (qual >= q_tol)
    )
    d = v / torch.where(ok_den, den, 1.0)
    ok = ok_den & torch.isfinite(c).all() & torch.isfinite(d).all()
    slot = torch.arange(settings.max_rank, device=cur_x.device) == b_cnt
    if _scalar_true_host(ok):
        ins = slot.unsqueeze(-1)
        return BroydenState(
            previous_x=cur_x,
            previous_f=cur_f,
            c_history=torch.where(ins, c.unsqueeze(0), b_c),
            d_history=torch.where(ins, d.unsqueeze(0), b_d),
            valid_history=b_val | slot,
            history_count=b_cnt + 1,
            restart_count=state.restart_count + full.to(torch.int64),
            last_update_accepted=ok,
        )

    ins = slot.unsqueeze(-1) & ok
    return BroydenState(
        previous_x=cur_x,
        previous_f=cur_f,
        c_history=torch.where(ok, torch.where(ins, c.unsqueeze(0), b_c), 0.0),
        d_history=torch.where(ok, torch.where(ins, d.unsqueeze(0), b_d), 0.0),
        valid_history=torch.where(
            ok, b_val | (slot & ok), torch.zeros_like(b_val)
        ),
        history_count=torch.where(
            ok, b_cnt + ok.to(torch.int64), torch.zeros_like(b_cnt)
        ),
        restart_count=state.restart_count + (full | ~ok).to(torch.int64),
        last_update_accepted=ok,
    )
