# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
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
"""Unified SCF entry points (eager, implicit, unrolled, and GFN0) and reference occupations."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc import storch
from torch.utils import _pytree as pytree

from dxtb import IndexHelper, OutputHandler
from dxtb._src.components.interactions import (
    Charges,
    InteractionList,
    InteractionListCache,
    Potential,
)
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.typing import Tensor
from dxtb._src.typing.exceptions import (
    SCFConvergenceError,
    SCFConvergenceWarning,
)
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor
from dxtb._src.wavefunction import filling

from .data import (
    InteractionEntry,
    SCFInputs,
    SCFResult,
    SCFStep,
    _build_entries,
    _validate_scf_preamble,
    pack_charges,
    scf_interactions_eligible,
    setup_scf_inputs_core,
    validate_scf_interactions,
)
from .guess import get_guess
from .implicit import attach_potential_root
from .map import (
    build_scf_result,
    electronic_energy_from_spectral,
    evaluate_hamiltonian,
    evaluate_potential,
    fock_initial_guess,
    free_energy_from_spectral,
    potential_from_charges,
    potential_initial_guess,
)
from .problem import SCFDifferentiation, SCFProblem, SCFVariable
from .solver import (
    FERMI_FAILURE_ELECTRON_COUNT,
    FERMI_FAILURE_INVALID_TEMPERATURE,
    FERMI_FAILURE_NONCONVERGENCE,
    FERMI_FAILURE_NONE,
    FERMI_FAILURE_TOO_MANY_ELECTRONS,
    SCFConvergence,
    SCFResidual,
    SCFSolverSettings,
    _fermi_ok,
    _resolve_tolerance,
    _solve_map,
    _solve_scf_with_meta,
    fermi_failure_code,
    post_solve_valid,
    setup_solver_settings,
    solve_scf_problem,
)
from .spectral import (
    inputs_track_derivatives,
    stop_gradient,
    stop_gradient_tree,
)

if TYPE_CHECKING:
    from dxtb.config import ConfigSCF

__all__ = [
    "get_refocc",
    "reference_electron_count",
    "run_system_fixed_trip",
    "solve",
    "solve_primal_fixed_point",
    "solve_primal_scf",
    "solve_scf_core",
]


def _raise_failure_code(code: Tensor) -> None:
    if bool((code == FERMI_FAILURE_INVALID_TEMPERATURE).any()):
        raise ValueError("Electronic Temperature must be non-negative.")
    if bool((code == FERMI_FAILURE_TOO_MANY_ELECTRONS).any()):
        raise ValueError("Number of electrons exceeds the number of orbitals.")
    if bool((code == FERMI_FAILURE_NONCONVERGENCE).any()):
        raise RuntimeError("Fermi energy failed to converge.")
    if bool((code == FERMI_FAILURE_ELECTRON_COUNT).any()):
        raise RuntimeError("Number of electrons changed during Fermi smearing.")


def _check_mask(
    ok: Tensor, msg: str, *codes: Tensor, allow_vmap: bool = True
) -> None:
    raw_ok = unwrap_functorch_tensor(ok, allow_vmap=allow_vmap)
    if raw_ok is None:
        return
    raw_codes = [
        unwrap_functorch_tensor(c, allow_vmap=allow_vmap) for c in codes
    ]
    with disable_functorch():
        for rc in raw_codes:
            if rc is not None and bool((rc != FERMI_FAILURE_NONE).any()):
                _raise_failure_code(rc)
        if not bool(raw_ok.all()):
            err = SCFConvergenceError(msg)
            if raw_ok.ndim > 0:
                idx = int(
                    (~raw_ok).reshape(-1).nonzero(as_tuple=False)[0].item()
                )
                setattr(err, "_vmap_lane", idx)
            raise err


def _variable_problem(
    guess: Tensor, inputs: SCFInputs, config: ConfigSCF, *, primal: bool = False
) -> tuple[Tensor, SCFProblem]:
    lay = inputs.charge_layout
    dip = (
        None if lay.dipole_shape is None else guess.new_zeros(lay.dipole_shape)
    )
    quad = (
        None
        if lay.quadrupole_shape is None
        else guess.new_zeros(lay.quadrupole_shape)
    )
    init = Charges(mono=guess, dipole=dip, quad=quad)
    if config.variable is SCFVariable.CHARGE:
        return pack_charges(init, lay), SCFProblem(
            inputs, SCFVariable.CHARGE, primal=primal
        )
    if config.variable is SCFVariable.POTENTIAL:
        x0, p_lay = potential_initial_guess(init, inputs)
        return x0, SCFProblem(
            inputs, SCFVariable.POTENTIAL, p_lay, primal=primal
        )
    if config.variable is SCFVariable.FOCK:
        return fock_initial_guess(init, inputs), SCFProblem(
            inputs, SCFVariable.FOCK, primal=primal
        )
    raise ValueError(f"Unsupported SCF variable {config.variable!r}.")


def _solve_noniterative(inputs: SCFInputs) -> SCFResult:
    step = evaluate_hamiltonian(
        inputs.integrals.hcore,
        inputs,
        primal=not inputs_track_derivatives(inputs),
    )
    b, dev = inputs.numbers.shape[:-1], inputs.numbers.device
    conv = torch.ones(b, dtype=torch.bool, device=dev)
    if step.fermi_status is not None:
        raw = unwrap_functorch_tensor(
            fermi_failure_code(step.fermi_status, like=conv), allow_vmap=False
        )
        if raw is not None:
            with disable_functorch():
                _raise_failure_code(raw)
    ch = step.charges
    assert ch.mono is not None
    pot = Potential(
        mono=torch.zeros_like(ch.mono),
        dipole=None if ch.dipole is None else torch.zeros_like(ch.dipole),
        quad=None if ch.quad is None else torch.zeros_like(ch.quad),
    )
    return build_scf_result(
        step,
        pot,
        inputs,
        iterations=torch.zeros(b, dtype=torch.int64, device=dev),
        converged=conv,
        residual=inputs.integrals.hcore.new_zeros(b),
    )


def _unwrap_tree_no_vmap(tree: Any) -> Any | None:
    """Unwrap ``GradTrackingTensor`` leaves when no ``vmap``/compile wrapper is active."""
    leaves, spec = pytree.tree_flatten(tree)
    raw_leaves: list[Any] = []
    for lf in leaves:
        if isinstance(lf, Tensor):
            raw = unwrap_functorch_tensor(lf, allow_vmap=False)
            if raw is None:
                return None
            raw_leaves.append(raw)
        else:
            raw_leaves.append(lf)
    return pytree.tree_unflatten(raw_leaves, spec)


def solve_primal_fixed_point(
    guess: Tensor,
    inputs: SCFInputs,
    config: ConfigSCF,
    *,
    target_atol: float | None = None,
) -> tuple[Charges, Tensor, Tensor, Tensor, SCFSolverSettings]:
    """Converge detached primal SCF and validate against user tolerances.

    When ``target_atol`` is set (variational response), the solver tightens its
    stopping target to ``min(user_x_atol, target_atol)`` while still accepting
    runs that satisfy the caller's ``user_settings`` when ``maxiter`` is reached.
    """
    user_settings = setup_solver_settings(config, guess.dtype)
    if target_atol is None:
        run_settings = user_settings
    else:
        tgt = _resolve_tolerance(target_atol, guess.dtype)
        run_settings = replace(
            user_settings,
            x_atol=min(user_settings.x_atol, tgt),
            x_atol_max=min(user_settings.x_atol_max, tgt),
        )

    tracks = inputs_track_derivatives((guess, inputs))
    p_guess = stop_gradient(guess) if tracks else guess
    p_inputs = stop_gradient_tree(inputs) if tracks else inputs
    unwrapped = _unwrap_tree_no_vmap((p_guess, p_inputs))
    if unwrapped is not None:
        u_guess, u_inputs = unwrapped
        with disable_functorch(), torch.no_grad():
            x0, p_prob = _variable_problem(
                u_guess, u_inputs, config, primal=True
            )
            primal = _solve_map(
                x0,
                run_settings,
                p_prob.map,
                problem=p_prob,
                method=config.converger,
            )
    else:
        with torch.no_grad():
            x0, p_prob = _variable_problem(
                p_guess, p_inputs, config, primal=True
            )
            primal = _solve_map(
                x0,
                run_settings,
                p_prob.map,
                problem=p_prob,
                method=config.converger,
            )

    if target_atol is None:
        user_conv = primal.converged
    else:
        res_fin = SCFResidual(l2=primal.residual[0], max_abs=primal.residual[1])
        user_pred = SCFConvergence(
            user_settings.x_atol, user_settings.x_atol_max
        )
        f_ok = _fermi_ok(primal.step.fermi_status, like=primal.converged)
        user_conv = primal.converged | (
            user_pred.converged(res_fin) & ~primal.terminal_failed & f_ok
        )

    p_st = primal.step.fermi_status
    codes = (
        (primal.first_fermi_failure,)
        if p_st is None
        else (
            primal.first_fermi_failure,
            fermi_failure_code(p_st, like=primal.converged),
        )
    )
    _check_mask(
        user_conv,
        f"Implicit SCF did not converge after {config.maxiter} iterations "
        f"using mixer '{config.mixer_name}'.",
        *codes,
    )
    return (
        primal.step.charges,
        primal.iterations,
        user_conv,
        primal.residual[0],
        user_settings,
    )


def _validate_post_solve(
    step: SCFStep, inputs: SCFInputs, x_atol: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    energy = electronic_energy_from_spectral(step, inputs)
    fenergy = free_energy_from_spectral(step, inputs)
    valid = post_solve_valid(step, energy, fenergy, inputs, x_atol=x_atol)
    post = (
        ()
        if step.fermi_status is None
        else (fermi_failure_code(step.fermi_status, like=valid),)
    )
    _check_mask(
        valid, "Implicit SCF failed post-solve physical validation.", *post
    )
    return energy, fenergy, valid


def _solve_implicit(
    guess: Tensor, inputs: SCFInputs, config: ConfigSCF
) -> SCFResult:
    if config.maxiter == 0:
        raise SCFConvergenceError(
            "Implicit differentiation requires maxiter > 0."
        )
    conv_charges, iters, p_conv, res_l2, settings = solve_primal_fixed_point(
        guess, inputs, config
    )
    final_pot, step = attach_potential_root(
        conv_charges,
        inputs,
        rtol=config.response_rtol,
        atol=config.response_atol,
        maxiter=config.response_maxiter,
    )
    energy, fenergy, valid = _validate_post_solve(step, inputs, settings.x_atol)
    return build_scf_result(
        step,
        final_pot,
        inputs,
        iterations=iters,
        converged=p_conv & valid,
        residual=res_l2,
        energy=energy,
        fenergy=fenergy,
    )


def solve_primal_scf(
    numbers: Tensor,
    positions: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    entries: tuple[InteractionEntry, ...],
    ihelp: IndexHelper,
    config: ConfigSCF,
    integrals: IntegralMatrices,
    refocc: Tensor,
    *,
    eager: bool,
    target_atol: float,
) -> tuple[SCFInputs, SCFStep, Potential]:
    """Converge, polish, and validate a detached primal SCF fixed point."""
    _check_scf_cfg(config)
    n0, occ, nel = get_refocc(refocc, chrg, spin, ihelp, validate_spin=eager)
    inputs = setup_scf_inputs_core(
        numbers, integrals, n0, occ, nel, entries, ihelp, config
    )
    guess = get_guess(
        numbers, positions, chrg, ihelp, config.guess, validate=eager
    )
    conv_charges, _, _, _, user_settings = solve_primal_fixed_point(
        guess, inputs, config, target_atol=target_atol
    )
    # One polishing evaluation at the fixed-point charges aligns all spectral
    # quantities (C*, eps*, f*, D*, q*, V*) consistently.
    step = evaluate_potential(
        potential_from_charges(conv_charges, inputs), inputs, primal=True
    )
    final_pot = potential_from_charges(step.charges, inputs)
    _validate_post_solve(step, inputs, user_settings.x_atol)
    return inputs, step, final_pot


def _check_scf_cfg(config: ConfigSCF) -> None:
    if config.maxiter < 0:
        raise ValueError("The SCF solver requires maxiter >= 0.")
    if config.fermi.etemp < 0.0:
        raise ValueError("Electronic Temperature must be non-negative.")
    if config.fermi.maxiter < 0:
        raise ValueError("Fermi maxiter must be non-negative.")


def solve_scf_core(
    numbers: Tensor,
    positions: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    entries: tuple[InteractionEntry, ...],
    ihelp: IndexHelper,
    config: ConfigSCF,
    integrals: IntegralMatrices,
    refocc: Tensor,
    *,
    eager: bool,
) -> SCFResult:
    """Solve single-System SCF from pre-validated inputs and ``InteractionEntry`` tuples."""
    _check_scf_cfg(config)
    check_spin = eager or (
        not config.requires_iterations
        and unwrap_functorch_tensor(chrg, allow_vmap=False) is not None
    )
    n0, occ, nel = get_refocc(
        refocc, chrg, spin, ihelp, validate_spin=check_spin
    )
    inputs = setup_scf_inputs_core(
        numbers, integrals, n0, occ, nel, entries, ihelp, config
    )
    if not config.requires_iterations:
        if entries:
            names = ", ".join(e.component.label for e in entries)
            raise ValueError(
                "Non-self-consistent GFN0 does not support charge-dependent "
                f"Interaction components (received: {names})."
            )
        return _solve_noniterative(inputs)
    guess = get_guess(
        numbers, positions, chrg, ihelp, config.guess, validate=eager
    )
    if config.differentiation is SCFDifferentiation.IMPLICIT:
        return _solve_implicit(guess, inputs, config)
    if config.differentiation is not SCFDifferentiation.UNROLLED:
        raise ValueError(
            f"Unknown differentiation policy '{config.differentiation}'."
        )

    settings = setup_solver_settings(config, guess.dtype)
    x0, prob = _variable_problem(guess, inputs, config, primal=False)
    if not eager:
        return solve_scf_problem(x0, prob, settings, config.converger)

    res, final_step, first_ff, damp = _solve_scf_with_meta(
        x0, prob, settings, config.converger
    )
    if bool((first_ff != FERMI_FAILURE_NONE).any()):
        _raise_failure_code(first_ff)
    if final_step.fermi_status is not None:
        _raise_failure_code(
            fermi_failure_code(final_step.fermi_status, like=res.converged)
        )
    if config.maxiter > 0 and not bool(res.converged):
        msg = (
            f"SCF did not converge after {config.maxiter} iterations "
            f"(mixer={config.mixer_name}, damping {float(damp.value):.2f})."
        )
        if config.force_convergence:
            raise SCFConvergenceError(msg)
        OutputHandler.warn(msg, SCFConvergenceWarning)
    return res


def solve(
    numbers: Tensor,
    positions: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    interactions: InteractionList,
    cache: InteractionListCache,
    ihelp: IndexHelper,
    config: ConfigSCF,
    integrals: IntegralMatrices,
    refocc: Tensor,
    *,
    _entries: tuple[InteractionEntry, ...] | None = None,
    _eager: bool = True,
) -> SCFResult:
    """Solve single-System electronic structure (GFN0, implicit SCF, or unrolled SCF)."""
    if _entries is None:
        _check_scf_cfg(config)
        dev, fdt, b, nat, nsh, _ = _validate_scf_preamble(
            numbers,
            ihelp,
            integrals=integrals,
            positions=positions,
            refocc=refocc,
            chrg=chrg,
            spin=spin,
        )
        if not config.requires_iterations:
            if len(interactions.components) > 0:
                names = ", ".join(c.label for c in interactions.components)
                raise ValueError(
                    "Non-self-consistent GFN0 does not support charge-dependent "
                    f"Interaction components (received: {names})."
                )
            _entries = ()
        else:
            ok, names = scf_interactions_eligible(interactions)
            if not ok:
                raise NotImplementedError(
                    f"SCF does not support interaction extension(s): {names}."
                )
            if ihelp.batch_mode != 0 or numbers.ndim != 1:
                raise NotImplementedError(
                    "The SCF solver supports single-System SCF only; use "
                    "evaluate_packed_systems or Calculator for batches."
                )
            validate_scf_interactions(interactions)
            _entries = _build_entries(
                interactions, cache, dev, fdt, b, nat, nsh
            )
    return solve_scf_core(
        numbers,
        positions,
        chrg,
        spin,
        _entries,
        ihelp,
        config,
        integrals,
        refocc,
        eager=_eager,
    )


run_system_fixed_trip = partial(solve, _eager=False)


def reference_electron_count(refs: Tensor, ihelp: IndexHelper) -> Tensor:
    """Sum reference shell occupations across active shells."""
    shell_occ = ihelp.spread_ushell_to_shell(refs)
    return torch.where(ihelp.orbitals_per_shell != 0, shell_occ, 0.0).sum(
        -1, keepdim=True
    )


def get_refocc(
    refs: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    ihelp: IndexHelper,
    *,
    validate_spin: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute orbital reference populations ``n0``, Aufbau occupations, and ``(n_alpha, n_beta)``."""
    refocc = ihelp.spread_ushell_to_orbital(refs)
    ops = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell)
    n0 = torch.where(
        ops != 0,
        storch.safe_divide(refocc, ops.type(refocc.dtype)),
        torch.tensor(0, device=refs.device, dtype=refs.dtype),
    )
    ref_nel = reference_electron_count(refs, ihelp)
    chrg_f = (
        chrg.to(ref_nel.dtype)
        if isinstance(chrg, Tensor) and chrg.dtype != ref_nel.dtype
        else chrg
    )
    nel = ref_nel - chrg_f
    if nel.shape != ref_nel.shape:
        raise ValueError(
            f"SCF 'chrg' shape {tuple(getattr(chrg, 'shape', ()))} incompatible "
            f"with electron count shape {tuple(ref_nel.shape)}."
        )
    spin_in = (
        spin.reshape(nel.shape)
        if isinstance(spin, Tensor) and spin.ndim == 0 and nel.shape == (1,)
        else spin
    )
    nab = filling.get_alpha_beta_occupation(
        nel, spin_in, validate=validate_spin
    )
    occ = filling.get_aufbau_occupation(
        torch.tensor(ihelp.nao, device=refs.device, dtype=torch.int64), nab
    )
    return n0, occ, nab
