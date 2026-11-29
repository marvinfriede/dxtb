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
"""Fock-space commutator DIIS (Pulay CDIIS) SCF converger."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from typing import ClassVar, cast

import torch
from tad_mctc.tree import Node, child
from torch.utils import _pytree as pytree

from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor

from .converger import (
    SCFConvergerContext,
    SCFConvergerProposal,
    SCFConvergerState,
    simple_mix,
)
from .data import SCFStep
from .problem import SCFProblem, SCFVariable

__all__ = ["CDIISConverger", "CDIISConvergerSettings", "CDIISState"]


def _where_tensor(mask: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Select between tensor leaves ``a`` and ``b`` using boolean ``mask``."""
    return torch.where(mask, a, b)


def _orthogonalized_commutator(
    fock: Tensor,
    density: Tensor,
    overlap: Tensor,
    inverse_sqrt_overlap: Tensor,
    orbital_mask: Tensor,
) -> Tensor:
    """Compute the Löwdin-orthogonalized Pulay commutator ``S^{-1/2}(FDS - SDF)S^{-1/2}``."""
    pair = orbital_mask[..., :, None] & orbital_mask[..., None, :]
    ao_res = torch.where(
        pair, fock @ density @ overlap - overlap @ density @ fock, 0.0
    )
    return torch.where(
        pair, inverse_sqrt_overlap.mT @ ao_res @ inverse_sqrt_overlap, 0.0
    )


@dataclass(frozen=True)
class CDIISConvergerSettings:
    """Hyperparameters for Fock-space commutator DIIS."""

    max_history: int = 8
    condition_limit: float | None = None
    relative_regularization: float | None = None

    def __post_init__(self) -> None:
        if self.max_history < 2:
            raise ValueError("CDIIS history must contain at least two slots.")
        if self.condition_limit is not None and (
            not isfinite(self.condition_limit) or self.condition_limit <= 1.0
        ):
            raise ValueError("CDIIS condition limit must be finite and > 1.")
        if self.relative_regularization is not None and (
            not isfinite(self.relative_regularization)
            or self.relative_regularization <= 0.0
        ):
            raise ValueError(
                "CDIIS regularization must be finite and positive."
            )

    def resolved_condition_limit(self, dtype: torch.dtype) -> float:
        """Return the effective Gram-matrix condition limit for ``dtype``."""
        return (
            self.condition_limit
            if self.condition_limit is not None
            else torch.finfo(dtype).eps ** -0.5
        )

    def resolved_regularization(self, dtype: torch.dtype) -> float:
        """Return the effective diagonal Tikhonov regularization for ``dtype``."""
        return (
            self.relative_regularization
            if self.relative_regularization is not None
            else torch.finfo(dtype).eps ** 0.75
        )


class CDIISState(Node):
    """Immutable Fock and commutator history ``Node`` for Pulay CDIIS."""

    fock_history: Tensor = child()
    error_history: Tensor = child()
    history_count: Tensor = child(keep_dtype=True)
    restart_count: Tensor = child(keep_dtype=True)
    prune_count: Tensor = child(keep_dtype=True)
    last_condition: Tensor = child()
    last_regularization: Tensor = child()
    last_coeff_max: Tensor = child()
    last_solve_ok: Tensor = child(keep_dtype=True)


@dataclass(frozen=True)
class CDIISConverger:
    """Pulay commutator DIIS accelerator operating on AO Fock matrices."""

    required_variable: ClassVar[SCFVariable] = SCFVariable.FOCK
    settings: CDIISConvergerSettings = CDIISConvergerSettings()

    def propose(
        self,
        problem: SCFProblem | None,
        x: Tensor,
        step: SCFStep,
        converger_state: SCFConvergerState | None,
        context: SCFConvergerContext,
    ) -> SCFConvergerProposal:
        """Extrapolate the next AO Fock matrix from Pulay commutator history."""
        if problem is None or problem.variable is not SCFVariable.FOCK:
            raise ValueError("CDIIS requires a Fock working variable.")
        old = cast(CDIISState | None, converger_state) or _empty_state(
            x, self.settings.max_history
        )
        inp = problem.inputs
        pair = inp.orbital_mask[..., :, None] & inp.orbital_mask[..., None, :]
        f_fock = torch.where(
            pair, 0.5 * (context.proposal_x + context.proposal_x.mT), 0.0
        )
        f_err = _orthogonalized_commutator(
            f_fock,
            step.density,
            inp.integrals.overlap,
            inp.inverse_cholesky,
            inp.orbital_mask,
        )

        hist, cnt, obs_ok, rst = _insert_observation(
            old, f_fock, f_err, self.settings.max_history
        )
        g_raw, norm_gram = _gram_and_norm_gram(hist.error_history)
        hist, cnt, cond, c_ok, pruned, c_rst = _prune_history_with_gram(
            hist, cnt, self.settings, norm_gram
        )
        rst = rst | c_rst
        coeffs, reg, s_ok = _solve_pulay_coefficients(
            hist.error_history,
            cnt,
            self.settings,
            _precomputed=(g_raw, cond, c_ok),
        )
        extrap = (coeffs[:, None, None] * hist.fock_history).sum(dim=0)
        extrap = torch.where(pair, 0.5 * (extrap + extrap.mT), 0.0)
        prop_x = simple_mix(x, torch.where(s_ok, extrap, f_fock), context.damp)

        rst = rst | ((cnt >= 2) & ~s_ok)
        f_cnt = torch.where(rst, obs_ok.to(torch.int64), cnt)
        f_hist = _truncate(hist, f_cnt)
        keep = rst & obs_ok
        f1 = torch.cat(
            (f_fock.unsqueeze(0), torch.zeros_like(f_hist.fock_history[1:])),
            dim=0,
        )
        e1 = torch.cat(
            (f_err.unsqueeze(0), torch.zeros_like(f_hist.error_history[1:])),
            dim=0,
        )
        f_hist = replace(
            f_hist,
            fock_history=torch.where(keep, f1, f_hist.fock_history),
            error_history=torch.where(keep, e1, f_hist.error_history),
            history_count=torch.where(keep, torch.ones_like(f_cnt), f_cnt),
            restart_count=old.restart_count + rst.to(torch.int64),
            prune_count=old.prune_count + pruned,
            last_condition=cond,
            last_regularization=reg,
            last_coeff_max=coeffs.abs().amax(),
            last_solve_ok=s_ok,
        )
        sel = pytree.tree_map(
            partial(_where_tensor, context.transition_active), f_hist, old
        )
        return SCFConvergerProposal(
            x=torch.where(context.transition_active, prop_x, x), state=sel
        )


def _empty_state(fock: Tensor, max_history: int) -> CDIISState:
    """Allocate a zero-initialized ``CDIISState`` for ``fock``."""
    zi = torch.zeros((), dtype=torch.int64, device=fock.device)
    zf = fock.new_zeros(())
    return CDIISState(
        fock_history=fock.new_zeros((max_history, *fock.shape)),
        error_history=fock.new_zeros((max_history, *fock.shape)),
        history_count=zi,
        restart_count=zi.clone(),
        prune_count=zi.clone(),
        last_condition=zf,
        last_regularization=zf.clone(),
        last_coeff_max=zf.clone(),
        last_solve_ok=torch.zeros((), dtype=torch.bool, device=fock.device),
    )


def _insert_observation(
    state: CDIISState, fock: Tensor, error: Tensor, max_history: int
) -> tuple[CDIISState, Tensor, Tensor, Tensor]:
    """Prepend ``(fock, error)`` to bounded CDIIS history if finite and non-degenerate."""
    ff, ef = torch.isfinite(fock).all(), torch.isfinite(error).all()
    sf, se = torch.where(ff, fock, 0.0), torch.where(ef, error, 0.0)
    ok = (
        ff
        & ef
        & (
            torch.linalg.vector_norm(se)
            > torch.finfo(error.dtype).eps
            * torch.linalg.vector_norm(sf).clamp_min(1.0)
        )
    )
    m = (
        torch.arange(max_history, device=fock.device) < state.history_count
    ).reshape((-1,) + (1,) * fock.ndim)
    focks = torch.cat(
        (sf.unsqueeze(0), torch.where(m, state.fock_history, 0.0)[:-1]), dim=0
    )
    errs = torch.cat(
        (se.unsqueeze(0), torch.where(m, state.error_history, 0.0)[:-1]), dim=0
    )
    cnt = torch.where(ok, (state.history_count + 1).clamp_max(max_history), 0)
    hist = replace(
        state,
        fock_history=torch.where(ok, focks, 0.0),
        error_history=torch.where(ok, errs, 0.0),
        history_count=cnt,
    )
    return hist, cnt, ok, ~ok & (state.history_count > 0)


def _truncate(history: CDIISState, count: Tensor) -> CDIISState:
    """Zero history entries at or beyond ``count``."""
    m = (
        torch.arange(history.fock_history.shape[0], device=count.device) < count
    ).reshape((-1,) + (1,) * (history.fock_history.ndim - 1))
    return replace(
        history,
        fock_history=torch.where(m, history.fock_history, 0.0),
        error_history=torch.where(m, history.error_history, 0.0),
        history_count=count,
    )


def _gram_and_norm_gram(errors: Tensor) -> tuple[Tensor, Tensor]:
    """Compute raw and overflow-safe unit-norm-rescaled CDIIS error Gram matrices."""
    m = errors.shape[0]
    flat = errors.reshape(m, -1)
    g_raw = flat @ flat.mT
    norms = torch.linalg.vector_norm(flat, dim=-1)
    normed = flat / torch.where(norms > 0.0, norms, 1.0).unsqueeze(-1)
    raw_ng = normed @ normed.mT
    norm_gram = 0.5 * (raw_ng + raw_ng.mT)
    return g_raw, norm_gram


def _condition_from_norm_gram(
    norm_gram: Tensor, count: Tensor
) -> tuple[Tensor, Tensor]:
    """Compute condition number of the active ``count x count`` normalized Gram."""
    m = norm_gram.shape[0]
    act = torch.arange(m, device=norm_gram.device) < count
    gram = torch.where(
        act[:, None] & act[None, :], norm_gram, 0.0
    ) + torch.diag((~act).to(norm_gram.dtype))
    ev = torch.linalg.eigvalsh(gram)
    c = ev.amax() / ev.amin().clamp_min(torch.finfo(norm_gram.dtype).tiny)
    return c, torch.isfinite(ev).all() & torch.isfinite(c)


def _history_condition(errors: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
    """Compute the normalized Gram condition number of the active CDIIS errors."""
    _, norm_gram = _gram_and_norm_gram(errors)
    return _condition_from_norm_gram(norm_gram, count)


def _no_drop_host(drop: Tensor) -> bool:
    """Return ``True`` on CPU when unwrapped ``drop`` is all ``False``."""
    if drop.device.type != "cpu":
        return False
    raw = unwrap_functorch_tensor(drop, allow_vmap=True)
    if raw is None:
        return False
    with disable_functorch():
        return not bool(raw.any())


def _prune_history_with_gram(
    history: CDIISState,
    count: Tensor,
    settings: CDIISConvergerSettings,
    norm_gram: Tensor,
) -> tuple[CDIISState, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Drop oldest CDIIS vectors using precomputed ``norm_gram``."""
    # ``history.error_history`` is static across pruning trips; precomputing
    # the ``m x m`` normalized Gram matrix once avoids repeating ``flat @ flat.mT``
    # up to ``max_history + 2`` times per SCF step, while ``_no_drop_host`` skips
    # redundant ``eigvalsh`` checks when ``count <= 2`` or already well-conditioned.
    lim = settings.resolved_condition_limit(history.error_history.dtype)
    pruned = torch.zeros((), dtype=torch.int64, device=count.device)
    c, ok = _condition_from_norm_gram(norm_gram, count)
    for _ in range(settings.max_history):
        drop = (count > 2) & ~(ok & (c <= lim))
        if _no_drop_host(drop):
            break
        count = torch.where(drop, count - 1, count)
        pruned = pruned + drop.to(torch.int64)
        c, ok = _condition_from_norm_gram(norm_gram, count)
    return (
        _truncate(history, count),
        count,
        c,
        ok,
        pruned,
        (count >= 2) & ~(ok & (c <= lim)),
    )


def _prune_history(
    history: CDIISState, count: Tensor, settings: CDIISConvergerSettings
) -> tuple[CDIISState, Tensor, Tensor, Tensor, Tensor]:
    """Drop oldest CDIIS vectors until the normalized Gram matrix is well conditioned."""
    _, norm_gram = _gram_and_norm_gram(history.error_history)
    trunc, cnt, c, _ok, pruned, rst = _prune_history_with_gram(
        history, count, settings, norm_gram
    )
    return trunc, cnt, c, pruned, rst


def _solve_pulay_coefficients(
    errors: Tensor,
    count: Tensor,
    settings: CDIISConvergerSettings,
    *,
    _precomputed: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Solve the regularized Pulay linear system for unit-sum DIIS weights."""
    if _precomputed is None:
        g_raw, norm_gram = _gram_and_norm_gram(errors)
        c, c_ok = _condition_from_norm_gram(norm_gram, count)
    else:
        g_raw, c, c_ok = _precomputed
    m = g_raw.shape[0]
    dt, dev = g_raw.dtype, g_raw.device
    gram = torch.where(torch.isfinite(g_raw), g_raw, 0.0)
    act = torch.arange(m, device=dev) < count
    sc_r = (torch.diagonal(gram) * act.to(dt)).sum() / count.clamp_min(1).to(dt)
    sc_ok = torch.isfinite(sc_r) & (sc_r > 0.0)
    reg = settings.resolved_regularization(dt) * torch.where(sc_ok, sc_r, 1.0)
    mat = torch.where(
        act[:, None] & act[None, :],
        gram + torch.diag(act.to(dt)) * reg,
        0.0,
    ) + torch.diag((~act).to(dt))
    usable = (
        (count >= 2)
        & torch.isfinite(g_raw).all()
        & sc_ok
        & torch.isfinite(mat).all()
        & c_ok
        & (c <= settings.resolved_condition_limit(dt))
    )
    eye = torch.eye(m, dtype=dt, device=dev)
    chol, info = torch.linalg.cholesky_ex(
        torch.where(usable, torch.where(torch.isfinite(mat), mat, 0.0), eye)
    )
    f_ok = (info == 0) & torch.isfinite(chol).all()
    rhs = torch.where(usable & f_ok, act.to(dt), 0.0)
    z = torch.cholesky_solve(
        rhs.unsqueeze(-1), torch.where(f_ok, chol, eye)
    ).squeeze(-1)
    den = z.sum()
    d_ok = torch.isfinite(den) & (den.abs() > torch.finfo(dt).tiny)
    coeffs = z / torch.where(d_ok, den, 1.0)
    ok = usable & f_ok & d_ok & torch.isfinite(coeffs).all()
    return torch.where(ok & act, coeffs, 0.0), reg, ok
