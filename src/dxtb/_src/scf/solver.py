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
"""Unified ``Node``-based SCF loop controller and convergence settings."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch
from tad_mctc.tree import Node, child, context
from torch.utils import _pytree as pytree

from dxtb._src.calculators.config.scf import ConfigSCF
from dxtb._src.constants import defaults
from dxtb._src.typing import Any, Tensor
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor
from dxtb._src.wavefunction.filling import FermiStatus

from .converger import (
    LinearConverger,
    SCFConverger,
    SCFConvergerContext,
    SCFConvergerState,
    simple_mix,
)
from .data import SCFInputs, SCFResult, SCFStep
from .map import (
    build_scf_result,
    electronic_energy_from_spectral,
    free_energy_from_spectral,
)
from .problem import SCFProblem, SCFVariable

__all__ = [
    "DampingState",
    "DynamicDampingSettings",
    "SCFConvergence",
    "SCFResidual",
    "SCFSolverSettings",
    "fermi_failure_code",
    "post_solve_valid",
    "setup_solver_settings",
    "simple_mix",
    "solve_scf_problem",
]

FERMI_FAILURE_NONE = 0
FERMI_FAILURE_INVALID_TEMPERATURE = 1
FERMI_FAILURE_TOO_MANY_ELECTRONS = 2
FERMI_FAILURE_NONCONVERGENCE = 3
FERMI_FAILURE_ELECTRON_COUNT = 4


@dataclass(frozen=True, eq=False)
class SCFResidual:
    """L2 and max-absolute norms of a projected raw SCF residual."""

    l2: Tensor
    max_abs: Tensor

    def as_tensor(self) -> Tensor:
        """Stack ``(l2, max_abs)`` into a 1D tensor."""
        return torch.stack((self.l2, self.max_abs))


@dataclass(frozen=True, eq=False)
class SCFConvergence:
    """Strict L2 and max-absolute residual stopping predicate."""

    x_atol: float
    x_atol_max: float

    @staticmethod
    def residual(
        delta: Tensor, projection: Callable[[Tensor], Tensor] | None = None
    ) -> SCFResidual:
        """Compute L2 and max-abs norms of ``delta`` after optional projection."""
        if projection is not None:
            delta = projection(delta)
        return SCFResidual(
            l2=torch.linalg.vector_norm(delta), max_abs=delta.abs().amax()
        )

    def converged(self, residual: SCFResidual) -> Tensor:
        """Return boolean tensor indicating whether both residual norms pass."""
        return (residual.l2 < self.x_atol) & (
            residual.max_abs < self.x_atol_max
        )


@dataclass(frozen=True)
class DynamicDampingSettings:
    """Settings for switching linear damping once L2 residual drops below threshold."""

    enabled: bool = False
    factor: float = defaults.DAMP_DYNAMIC_FACTOR
    threshold: float = 0.1


class DampingState(Node):
    """Per-lane scalar damping factor and dynamic-switch indicator."""

    value: Tensor = child()
    switched: Tensor = child(keep_dtype=True)


@dataclass(frozen=True)
class SCFSolverSettings:
    """Resolved iteration, mixing, damping, and tolerance settings."""

    maxiter: int
    mix_guess: bool
    damp: float
    x_atol: float
    x_atol_max: float
    dynamic_damping: DynamicDampingSettings = DynamicDampingSettings()

    def __post_init__(self) -> None:
        if self.maxiter < 0:
            raise ValueError("The SCF solver requires maxiter >= 0.")
        for k, v in (("x_atol", self.x_atol), ("x_atol_max", self.x_atol_max)):
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"SCF {k} must be finite and non-negative.")


class _SolverControlState(Node):
    """Immutable per-iteration loop controller state ``Node``."""

    current_x: Tensor = child()
    map_input_x: Tensor = child()
    converger_state: Any = child(default=None, keep_dtype=True)
    damping_state: DampingState = child()
    step: SCFStep = child()
    iterations: Tensor = child(keep_dtype=True)
    residual: Tensor = child()
    active: Tensor = child(keep_dtype=True)
    first_fermi_failure: Tensor = child(keep_dtype=True)
    converged: Tensor = child(keep_dtype=True)
    terminal_failed: Tensor = child(keep_dtype=True)
    executed_trips: int = context(default=0)

    @property
    def root_x(self) -> Tensor:
        """Return the last active map input iterate."""
        return self.map_input_x


def fermi_failure_code(status: FermiStatus | None, *, like: Tensor) -> Tensor:
    """Encode the highest-priority failure flag of ``status`` as an integer tensor."""
    z = torch.zeros((), dtype=torch.int64, device=like.device)
    if status is None:
        return z
    dev = like.device
    c = torch.where(
        ~status.electron_count_ok.to(dev).all(), FERMI_FAILURE_ELECTRON_COUNT, z
    )
    c = torch.where(
        ~status.converged.to(dev).all(), FERMI_FAILURE_NONCONVERGENCE, c
    )
    c = torch.where(
        status.too_many_electrons.to(dev).any(),
        FERMI_FAILURE_TOO_MANY_ELECTRONS,
        c,
    )
    return torch.where(
        status.invalid_temperature.to(dev).any(),
        FERMI_FAILURE_INVALID_TEMPERATURE,
        c,
    )


def _fermi_ok(status: FermiStatus | None, *, like: Tensor) -> Tensor:
    """Return whether ``status`` reports no Fermi subsolve failure."""
    return fermi_failure_code(status, like=like) == FERMI_FAILURE_NONE


def _fermi_terminal(status: FermiStatus | None, *, like: Tensor) -> Tensor:
    """Return whether ``status`` reports an unrecoverable Fermi error."""
    if status is None:
        return torch.zeros((), dtype=torch.bool, device=like.device)
    dev = like.device
    return (
        status.invalid_temperature.to(dev).any()
        | status.too_many_electrons.to(dev).any()
    )


def _resolve_tolerance(value: float, dtype: torch.dtype) -> float:
    """Clamp ``value`` above the floating-point resolution floor of ``dtype``."""
    res = torch.finfo(dtype).resolution
    return res * 50 if res > value else value


def setup_solver_settings(
    config: ConfigSCF, dtype: torch.dtype
) -> SCFSolverSettings:
    """Build ``SCFSolverSettings`` from ``config`` and working ``dtype``."""
    if config.maxiter < 0:
        raise ValueError("The SCF solver requires maxiter >= 0.")
    assert config.x_atol is not None and config.x_atol_max is not None
    dyn = DynamicDampingSettings(
        config.damp_dynamic, config.damp_dynamic_factor
    )
    return SCFSolverSettings(
        maxiter=config.maxiter,
        mix_guess=config.mix_guess,
        damp=config.damp,
        x_atol=_resolve_tolerance(config.x_atol, dtype),
        x_atol_max=_resolve_tolerance(config.x_atol_max, dtype),
        dynamic_damping=dyn,
    )


def _where_leaf(mask: Tensor, a: Any, b: Any) -> Any:
    """Select between PyTree tensor leaves ``a`` and ``b`` using ``mask``."""
    return torch.where(mask, a, b) if isinstance(a, Tensor) else a


def _nan_to_num_leaf(val: Any) -> Any:
    """Replace NaN/Inf entries with zeros on floating leaves."""
    if isinstance(val, Tensor) and (
        val.is_floating_point() or val.is_complex()
    ):
        return torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
    return val


def _tree_is_finite(tree: Any, *, like: Tensor) -> Tensor:
    """Return scalar boolean tensor indicating finiteness of floating leaves."""
    checks = [
        torch.isfinite(x).all()
        for x in pytree.tree_leaves(tree)
        if isinstance(x, Tensor) and (x.is_floating_point() or x.is_complex())
    ]
    if not checks:
        return torch.ones((), dtype=torch.bool, device=like.device)
    return torch.stack(checks).all()


def _can_stop_fixed_trip_early(active: Tensor) -> bool:
    """Return ``True`` on CPU when no lane remains active after unwrapping."""
    if active.device.type != "cpu":
        return False
    raw = unwrap_functorch_tensor(active, allow_vmap=True)
    if raw is None:
        return False
    with disable_functorch():
        return not bool(raw.any())


def _eval_cand(
    x: Tensor,
    map_fn: Callable[[Tensor], SCFStep],
    proj_state: Callable[[Tensor], Tensor] | None,
    proj_res: Callable[[Tensor], Tensor] | None,
    proj_fock: bool,
) -> tuple[SCFStep, Tensor, SCFResidual, Tensor, Tensor]:
    """Evaluate ``map_fn(x)`` and compute projected residual and failure flags."""
    cand = map_fn(x)
    cx = (
        proj_state(cand.mapped_x)
        if (proj_fock and proj_state)
        else cand.mapped_x
    )
    res = SCFConvergence.residual(cx - x, proj_res)
    fin = _tree_is_finite(cand, like=x)
    term = ~fin | _fermi_terminal(cand.fermi_status, like=x)
    return cand, cx, res, fin, term


def _solver_outcome(
    state: _SolverControlState, *, maxiter: int
) -> _SolverControlState:
    """Finalize ``converged`` on ``state`` for ``maxiter == 0``."""
    conv = torch.zeros_like(state.active) if maxiter == 0 else state.converged
    return replace(state, converged=conv)


def _solve_map(
    guess: Tensor,
    settings: SCFSolverSettings,
    map_fn: Callable[[Tensor], SCFStep],
    *,
    problem: SCFProblem | None = None,
    method: SCFConverger | None = None,
) -> _SolverControlState:
    """Run one SCF fixed-point method through the unified ``Node`` loop."""
    sel = LinearConverger() if method is None else method
    p_state = None if problem is None else problem.project_state
    p_res = None if problem is None else problem.project_residual
    p_fock = problem is not None and problem.variable is SCFVariable.FOCK

    x0 = p_state(guess) if (p_fock and p_state) else guess
    init, ix, ires, _ifin, iterm = _eval_cand(
        x0, map_fn, p_state, p_res, p_fock
    )
    active = ~iterm
    z_int = torch.zeros((), dtype=torch.int64, device=x0.device)
    first_ff = (
        fermi_failure_code(init.fermi_status, like=x0)
        if settings.maxiter > 0
        else z_int
    )
    damp = DampingState(
        value=guess.new_tensor(settings.damp),
        switched=torch.zeros((), dtype=torch.bool, device=guess.device),
    )
    cstate: SCFConvergerState | None = None
    cur_x = torch.where(iterm, x0, ix)
    if settings.maxiter > 0 and settings.mix_guess:
        ctx0 = SCFConvergerContext(1, active, damp.value, cur_x)
        prop0 = sel.propose(
            problem, x0, pytree.tree_map(_nan_to_num_leaf, init), cstate, ctx0
        )
        cur_x, cstate = (p_state(prop0.x) if p_state else prop0.x), prop0.state

    state = _SolverControlState(
        current_x=cur_x,
        map_input_x=x0,
        converger_state=cstate,
        damping_state=damp,
        step=init,
        iterations=torch.ones((), dtype=torch.int64, device=guess.device),
        residual=ires.as_tensor(),
        active=active,
        first_fermi_failure=first_ff,
        converged=torch.zeros_like(active),
        terminal_failed=iterm,
        executed_trips=0,
    )
    pred = SCFConvergence(settings.x_atol, settings.x_atol_max)
    dyn = settings.dynamic_damping
    for idx in range(settings.maxiter):
        if _can_stop_fixed_trip_early(state.active):
            break
        cand, cx, cres, cfin, cterm = _eval_cand(
            state.current_x, map_fn, p_state, p_res, p_fock
        )
        new_ff = fermi_failure_code(cand.fermi_status, like=state.active)
        first_ff = torch.where(
            state.active & (state.first_fermi_failure == FERMI_FAILURE_NONE),
            new_ff,
            state.first_fermi_failure,
        )
        term_ev = state.active & cterm
        f_ok = _fermi_ok(cand.fermi_status, like=state.active)
        conv_ev = state.active & pred.converged(cres) & cfin & f_ok & ~term_ev
        trans = state.active & ~conv_ev & ~term_ev

        prop_x = torch.where(trans, _nan_to_num_leaf(cx), state.current_x)
        ctx = SCFConvergerContext(
            idx + (2 if settings.mix_guess else 1),
            trans,
            state.damping_state.value,
            prop_x,
        )
        prop = sel.propose(
            problem,
            state.current_x,
            pytree.tree_map(_nan_to_num_leaf, cand),
            state.converger_state,
            ctx,
        )
        mx = p_state(prop.x) if p_state else prop.x
        next_damp = state.damping_state
        if dyn.enabled:
            sw = trans & (cres.l2 < dyn.threshold)
            dv = torch.where(
                sw, next_damp.value.new_tensor(dyn.factor), next_damp.value
            )
            next_damp = DampingState(value=dv, switched=next_damp.switched | sw)

        state = _SolverControlState(
            current_x=torch.where(trans, mx, state.current_x),
            map_input_x=torch.where(
                state.active, state.current_x, state.map_input_x
            ),
            converger_state=prop.state,
            damping_state=next_damp,
            step=pytree.tree_map(
                partial(_where_leaf, state.active), cand, state.step
            ),
            iterations=torch.where(
                state.active, state.iterations + 1, state.iterations
            ),
            residual=torch.where(
                state.active, cres.as_tensor(), state.residual
            ),
            active=trans,
            first_fermi_failure=first_ff,
            converged=state.converged | conv_ev,
            terminal_failed=state.terminal_failed | term_ev,
            executed_trips=state.executed_trips + 1,
        )
    return _solver_outcome(state, maxiter=settings.maxiter)


def post_solve_valid(
    step: SCFStep,
    energy: Tensor,
    fenergy: Tensor,
    inputs: SCFInputs,
    x_atol: float | None = None,
) -> Tensor:
    """Verify electron-count conservation, Fermi status, and finiteness post-solve."""
    ovlp = inputs.integrals.overlap
    pair = inputs.orbital_mask[..., :, None] & inputs.orbital_mask[..., None, :]
    ps = torch.where(pair, step.density, 0.0) @ ovlp
    el_cnt = torch.diagonal(ps, dim1=-2, dim2=-1).sum(-1)
    eps_fl = 100.0 * torch.finfo(ovlp.dtype).eps * max(int(ovlp.shape[-1]), 1)
    el_ok = (el_cnt - inputs.nel.sum(-1)).abs() < max(x_atol or 1.0e-4, eps_fl)
    return (
        el_ok
        & _fermi_ok(step.fermi_status, like=el_ok)
        & _tree_is_finite(step, like=el_ok)
        & torch.isfinite(energy).all()
        & torch.isfinite(fenergy).all()
    )


def _solve_scf_with_meta(
    guess: Tensor,
    problem: SCFProblem,
    settings: SCFSolverSettings,
    method: SCFConverger | None = None,
) -> tuple[SCFResult, SCFStep, Tensor, DampingState]:
    """Run ``_solve_map``, finalize observables, and return result + metadata."""
    out = _solve_map(
        guess, settings, problem.map, problem=problem, method=method
    )
    final_step, pot = problem.finalize_step(out.step)
    energy = electronic_energy_from_spectral(final_step, problem.inputs)
    fenergy = free_energy_from_spectral(final_step, problem.inputs)
    valid = post_solve_valid(
        final_step, energy, fenergy, problem.inputs, x_atol=settings.x_atol
    )
    conv = (
        out.converged & valid & (out.first_fermi_failure == FERMI_FAILURE_NONE)
    )
    res = build_scf_result(
        final_step,
        pot,
        problem.inputs,
        iterations=out.iterations,
        converged=conv,
        residual=out.residual[0],
        energy=energy,
        fenergy=fenergy,
    )
    return res, final_step, out.first_fermi_failure, out.damping_state


def solve_scf_problem(
    guess: Tensor,
    problem: SCFProblem,
    settings: SCFSolverSettings,
    method: SCFConverger | None = None,
) -> SCFResult:
    """Solve ``problem`` from ``guess`` and return the unified ``SCFResult``."""
    return _solve_scf_with_meta(guess, problem, settings, method)[0]
