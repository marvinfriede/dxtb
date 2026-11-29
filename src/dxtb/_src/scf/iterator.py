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

from functools import partial

import torch
from tad_mctc import storch

from dxtb import IndexHelper, OutputHandler
from dxtb._src.calculators.config.scf import ConfigSCF, SCFDifferentiation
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
    SCFInputs,
    SCFResult,
    _validate_scf_preamble,
    pack_charges,
    scf_interactions_eligible,
    setup_scf_inputs,
)
from .guess import get_guess
from .implicit import attach_potential_root
from .map import (
    build_scf_result,
    electronic_energy_from_spectral,
    evaluate_hamiltonian,
    fock_initial_guess,
    free_energy_from_spectral,
    potential_initial_guess,
)
from .problem import SCFProblem, SCFVariable
from .solver import (
    FERMI_FAILURE_ELECTRON_COUNT,
    FERMI_FAILURE_INVALID_TEMPERATURE,
    FERMI_FAILURE_NONCONVERGENCE,
    FERMI_FAILURE_NONE,
    FERMI_FAILURE_TOO_MANY_ELECTRONS,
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

__all__ = [
    "get_refocc",
    "reference_electron_count",
    "run_system_fixed_trip",
    "solve",
]


def _raise_failure_code(code: Tensor) -> None:
    """Raise the canonical exception for a nonzero Fermi failure code."""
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
    """Check Fermi failure codes and convergence mask across eager or ``vmap``."""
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
    """Build the initial iterate and ``SCFProblem`` for ``config.variable``."""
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
    """Evaluate a non-iterative Hamiltonian (GFN0-xTB) in one diagonalization."""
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


def _solve_implicit(
    guess: Tensor, inputs: SCFInputs, config: ConfigSCF
) -> SCFResult:
    """Run fast primal SCF and attach compact potential-space implicit AD."""
    if config.maxiter == 0:
        raise SCFConvergenceError(
            "Implicit differentiation requires maxiter > 0."
        )
    settings = setup_solver_settings(config, guess.dtype)
    x0, p_prob = _variable_problem(
        stop_gradient(guess), stop_gradient_tree(inputs), config, primal=True
    )
    primal = _solve_map(
        x0, settings, p_prob.map, problem=p_prob, method=config.converger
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
        primal.converged,
        f"Implicit SCF did not converge after {config.maxiter} iterations "
        f"using mixer '{config.mixer_name}'.",
        *codes,
    )
    final_pot, step = attach_potential_root(
        primal.step.charges,
        inputs,
        rtol=config.response_rtol,
        atol=config.response_atol,
        maxiter=config.response_maxiter,
    )
    energy = electronic_energy_from_spectral(step, inputs)
    fenergy = free_energy_from_spectral(step, inputs)
    valid = post_solve_valid(
        step, energy, fenergy, inputs, x_atol=settings.x_atol
    )
    post = (
        ()
        if step.fermi_status is None
        else (fermi_failure_code(step.fermi_status, like=valid),)
    )
    _check_mask(
        valid, "Implicit SCF failed post-solve physical validation.", *post
    )
    return build_scf_result(
        step,
        final_pot,
        inputs,
        iterations=primal.iterations,
        converged=primal.converged & valid,
        residual=primal.residual[0],
        energy=energy,
        fenergy=fenergy,
    )


def _solve_core(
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
    eager: bool,
) -> SCFResult:
    """Shared single-System SCF dispatcher for ``solve`` and ``run_system_fixed_trip``."""
    if config.maxiter < 0:
        raise ValueError("The SCF solver requires maxiter >= 0.")
    if config.fermi.etemp < 0.0:
        raise ValueError("Electronic Temperature must be non-negative.")
    if config.fermi.maxiter < 0:
        raise ValueError("Fermi maxiter must be non-negative.")
    _validate_scf_preamble(
        numbers, ihelp, positions=positions, refocc=refocc, chrg=chrg, spin=spin
    )
    n0, occ, nel = get_refocc(refocc, chrg, spin, ihelp, validate_spin=eager)
    if not config.requires_iterations:
        if len(interactions.components) > 0:
            names = ", ".join(c.label for c in interactions.components)
            raise ValueError(
                "Non-self-consistent GFN0 does not support charge-dependent "
                f"Interaction components (received: {names})."
            )
        inputs = setup_scf_inputs(
            numbers, integrals, n0, occ, nel, interactions, cache, ihelp, config
        )
        return _solve_noniterative(inputs)

    eligible, names = scf_interactions_eligible(interactions)
    if not eligible:
        raise NotImplementedError(
            f"SCF does not support interaction extension(s): {names}."
        )
    if ihelp.batch_mode != 0 or numbers.ndim != 1:
        raise NotImplementedError(
            "The SCF solver supports single-System SCF only; use "
            "evaluate_packed_systems or Calculator batch evaluation for batches."
        )
    inputs = setup_scf_inputs(
        numbers, integrals, n0, occ, nel, interactions, cache, ihelp, config
    )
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
    if not eager:
        x0, prob = _variable_problem(
            guess, inputs, config, primal=not inputs_track_derivatives(inputs)
        )
        return solve_scf_problem(x0, prob, settings, config.converger)

    x0, prob = _variable_problem(guess, inputs, config, primal=False)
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
) -> SCFResult:
    """
    Solve the single-System electronic structure (GFN0, implicit SCF, or unrolled SCF).

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers. Shape: ``(nat,)``.
    positions : Tensor
        Cartesian coordinates in Bohr. Shape: ``(nat, 3)``.
    chrg : Tensor
        Total molecular charge tensor. Shape: ``(1,)`` or ``()``.
    spin : Tensor | None
        Number of unpaired electrons of shape ``(1,)``, or ``None``.
    interactions : InteractionList
        Self-consistent ``Interaction`` components.
    cache : InteractionListCache
        Precomputed ``InteractionCache`` instances keyed by component label.
    ihelp : IndexHelper
        Single-System basis index mapping (``batch_mode == 0``).
    config : ConfigSCF
        Immutable SCF configuration.
    integrals : IntegralMatrices
        Precomputed AO integral matrices (``hcore``, ``overlap``, multipoles).
    refocc : Tensor
        Reference shell occupations per unique shell.

    Returns
    -------
    SCFResult
        Unified ``Node`` containing converged charges, density, MO coefficients,
        energies, potential, iteration count, convergence flag, and L2 residual.
    """
    return _solve_core(
        numbers,
        positions,
        chrg,
        spin,
        interactions,
        cache,
        ihelp,
        config,
        integrals,
        refocc,
        eager=True,
    )


run_system_fixed_trip = partial(_solve_core, eager=False)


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
            f"SCF 'chrg' shape {tuple(getattr(chrg, 'shape', ()))} is "
            f"incompatible with electron count shape {tuple(ref_nel.shape)}."
        )
    nab = filling.get_alpha_beta_occupation(nel, spin, validate=validate_spin)
    occ = filling.get_aufbau_occupation(
        torch.tensor(ihelp.nao, device=refs.device, dtype=torch.int64), nab
    )
    return n0, occ, nab
