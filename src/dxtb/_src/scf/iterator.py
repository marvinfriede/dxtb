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

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc import storch
from tad_mctc.typing import Tensor
from torch.utils import _pytree as pytree

from dxtb import IndexHelper, OutputHandler
from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.exceptions import SCFConvergenceError, SCFConvergenceWarning
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.utils.tensors import (
    disable_functorch,
    inputs_track_derivatives,
    unwrap_functorch_tensor,
)
from dxtb._src.wavefunction import filling

from .data import (
    InteractionEntry,
    SCFInputs,
    SCFResult,
    SCFStep,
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
    _solve_map,
    _solve_scf_with_meta,
    fermi_failure_code,
    post_solve_terms,
    setup_solver_settings,
    solve_scf_problem,
)
from .spectral import stop_gradient, stop_gradient_tree
from .status import SCFStatus, scf_status, spin_status

if TYPE_CHECKING:
    from dxtb.config import ConfigSCF

__all__ = [
    "get_orbital_refocc",
    "get_refocc",
    "reference_electron_count",
    "solve",
    "solve_primal_fixed_point",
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


def _host_view(t: Tensor | None) -> Tensor | None:
    """Unwrap ``t`` for a host read (also under ``vmap``), or ``None``."""
    raw = None if t is None else unwrap_functorch_tensor(t, allow_vmap=True)
    return None if raw is None or raw.device.type == "meta" else raw


def _check_codes(*codes: Tensor) -> None:
    """Raise on Fermi failure ``codes``, read on the host (also under ``vmap``)."""
    raw_codes = [rc for c in codes if (rc := _host_view(c)) is not None]
    with disable_functorch():
        for rc in raw_codes:
            if bool((rc != FERMI_FAILURE_NONE).any()):
                _raise_failure_code(rc)


def _check_mask(
    ok: Tensor,
    msg: str | Callable[[int], str],
    *codes: Tensor,
    warn: bool = False,
) -> None:
    """
    Raise on Fermi failure ``codes`` and report elements where ``ok`` is false.

    The values are read on the host, also under ``vmap``, and all checks share
    one host read when nothing failed. A false element of ``ok`` raises
    :class:`SCFConvergenceError`, or with ``warn``, every false element warns.
    ``msg`` may be a callable of the element index, so that the message is
    only built on failure.
    """
    raw_ok = _host_view(ok)
    if raw_ok is None:
        return

    raw_codes = [rc for c in codes if (rc := _host_view(c)) is not None]
    with disable_functorch():
        checks = [
            raw_ok.all(),
            *((rc == FERMI_FAILURE_NONE).all() for rc in raw_codes),
        ]
        if bool(torch.stack(checks).all()):
            return

        for rc in raw_codes:
            _raise_failure_code(rc)

        for k, bad in enumerate((~raw_ok).reshape(-1).tolist()):
            if not bad:
                continue

            text = msg if isinstance(msg, str) else msg(k)
            if not warn:
                raise SCFConvergenceError(text)

            OutputHandler.warn(text, SCFConvergenceWarning)


def _variable_problem(
    guess: Tensor, inputs: SCFInputs, config: ConfigSCF, *, primal: bool = False
) -> tuple[Tensor, SCFProblem]:
    lay = inputs.charge_layout
    lead = guess.shape[:-1]
    dip = None if not lay.has_dipole else guess.new_zeros((*lead, lay.nat, 3))
    quad = (
        None if not lay.has_quadrupole else guess.new_zeros((*lead, lay.nat, 6))
    )
    init = Charges(mono=guess, dipole=dip, quadrupole=quad)
    if config.variable is SCFVariable.CHARGE:
        return init.pack(lay), SCFProblem(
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


def _solve_noniterative(inputs: SCFInputs, *, eager: bool = True) -> SCFResult:
    step = evaluate_hamiltonian(
        inputs.integrals.hcore,
        inputs,
        primal=not inputs_track_derivatives(inputs),
    )
    b, dev = inputs.numbers.shape[:-1], inputs.numbers.device
    conv = torch.ones(b, dtype=torch.bool, device=dev)
    code = fermi_failure_code(step.fermi_status, like=conv)
    if step.fermi_status is not None:
        if eager:
            _check_codes(code)

        conv = conv & (code == FERMI_FAILURE_NONE)

    ch = step.charges
    assert ch.mono is not None
    pot = Potential(
        mono=torch.zeros_like(ch.mono),
        dipole=None if ch.dipole is None else torch.zeros_like(ch.dipole),
        quadrupole=(
            None if ch.quadrupole is None else torch.zeros_like(ch.quadrupole)
        ),
    )
    return build_scf_result(
        step,
        pot,
        inputs,
        iterations=torch.zeros(b, dtype=torch.int64, device=dev),
        converged=conv,
        residual=inputs.integrals.hcore.new_zeros(b),
        # Non-iterative: no outer convergence to establish.
        status=scf_status(
            converged=torch.ones((), dtype=torch.bool, device=dev),
            fermi_code=code,
        ),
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
    polish_atol: float | None = None,
) -> tuple[Charges, Tensor, Tensor, Tensor, SCFSolverSettings, Tensor]:
    """Converge detached primal SCF and validate against user tolerances.

    When ``polish_atol`` is tighter than ``config``'s tolerances, the primal
    loop iterates toward ``polish_atol`` (for tighter fixed-point stationarity)
    but still accepts a run that reaches ``config.maxiter`` once the user's
    original tolerances are satisfied, avoiding a redundant second solve.

    Returns the converged charges, iterations, convergence flag, L2
    residual, solver settings, and the status bitmask of the primal solve
    (see :class:`~dxtb._src.scf.status.SCFStatus`).
    """
    settings = setup_solver_settings(config, guess.dtype)
    run_settings = settings
    if polish_atol is not None:
        run_x = min(settings.x_atol, polish_atol)
        run_x_max = min(settings.x_atol_max, polish_atol)
        if run_x < settings.x_atol or run_x_max < settings.x_atol_max:
            run_settings = replace(settings, x_atol=run_x, x_atol_max=run_x_max)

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

    p_st = primal.step.fermi_status
    codes = (
        (primal.first_fermi_failure,)
        if p_st is None
        else (
            primal.first_fermi_failure,
            fermi_failure_code(p_st, like=primal.converged),
        )
    )
    converged = primal.converged
    if run_settings is not settings:
        user_pred = SCFConvergence(settings.x_atol, settings.x_atol_max)
        user_res = SCFResidual(
            l2=primal.residual[..., 0], max_abs=primal.residual[..., 1]
        )
        fermi_ok = primal.first_fermi_failure == FERMI_FAILURE_NONE
        if p_st is not None:
            fermi_ok = fermi_ok & (
                fermi_failure_code(p_st, like=converged) == FERMI_FAILURE_NONE
            )

        user_ok = (
            user_pred.converged(user_res)
            & torch.isfinite(primal.residual).all(dim=-1)
            & fermi_ok
            & ~primal.terminal_failed
        )
        converged = converged | user_ok

    _check_mask(
        converged,
        f"Implicit SCF did not converge after {config.maxiter} iterations "
        f"using mixer '{config.mixer_name}'.",
        *codes,
    )
    status = scf_status(
        converged=converged,
        fermi_code=torch.where(
            codes[0] == FERMI_FAILURE_NONE, codes[-1], codes[0]
        ),
        terminal_failed=primal.terminal_failed,
    )
    return (
        primal.step.charges,
        primal.iterations,
        converged,
        primal.residual[..., 0],
        settings,
        status,
    )


def _validate_post_solve(
    step: SCFStep, inputs: SCFInputs, x_atol: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Check the final step of an implicit solve and return its energies.

    Returns the electronic energy, the free energy, whether the step is
    valid, and the status bits of the check (see
    :class:`~dxtb._src.scf.status.SCFStatus`).
    """
    energy = electronic_energy_from_spectral(step, inputs)
    fenergy = free_energy_from_spectral(step, inputs)
    el_ok, finite = post_solve_terms(step, energy, fenergy, inputs, x_atol)
    code = fermi_failure_code(step.fermi_status, like=el_ok)
    valid = el_ok & (code == FERMI_FAILURE_NONE) & finite
    post = () if step.fermi_status is None else (code,)
    _check_mask(
        valid, "Implicit SCF failed post-solve physical validation.", *post
    )
    status = scf_status(
        converged=torch.ones_like(valid),
        fermi_code=code,
        electron_count_ok=el_ok,
        finite=finite,
    )
    return energy, fenergy, valid, status


def _solve_implicit(
    guess: Tensor, inputs: SCFInputs, config: ConfigSCF
) -> SCFResult:
    if config.maxiter == 0:
        raise SCFConvergenceError(
            "Implicit differentiation requires maxiter > 0."
        )

    conv_charges, iters, p_conv, res_l2, settings, p_status = (
        solve_primal_fixed_point(guess, inputs, config)
    )
    final_pot, step = attach_potential_root(
        conv_charges,
        inputs,
        rtol=config.response_rtol,
        atol=config.response_atol,
        maxiter=config.response_maxiter,
    )
    energy, fenergy, valid, post_status = _validate_post_solve(
        step, inputs, settings.x_atol
    )

    # A Fermi failure of the primal solve takes precedence over the one of
    # the attached step, so the status keeps at most one Fermi bit.
    fermi = int(SCFStatus.FERMI)
    post_status = torch.where(
        (p_status & fermi) != 0, post_status & ~fermi, post_status
    )
    return build_scf_result(
        step,
        final_pot,
        inputs,
        iterations=iters,
        converged=p_conv & valid,
        residual=res_l2,
        status=p_status | post_status,
        energy=energy,
        fenergy=fenergy,
    )


def solve(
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
    eager: bool = True,
) -> SCFResult:
    """
    Solve the electronic structure of a single System (GFN0, implicit SCF, or
    unrolled SCF).

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers (shape: ``(nat,)``).
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor
        Total charge.
    spin : Tensor | None
        Number of unpaired electrons, or ``None``.
    entries : tuple[InteractionEntry, ...]
        Interactions with their caches for this geometry.
    ihelp : IndexHelper
        Index mapping for the basis set.
    config : ConfigSCF
        SCF configuration.
    integrals : IntegralMatrices
        Core Hamiltonian, overlap, and multipole integrals.
    refocc : Tensor
        Reference shell occupations.
    eager : bool, optional
        Raise on an invalid spin or guess and on Fermi failures, and warn
        about (or, with ``config.force_convergence``, raise on)
        non-convergence of each element. These host reads also work under
        ``vmap``. Otherwise, failures are only reported in the result, except
        that non-iterative methods (GFN0) still validate the spin outside of
        ``vmap`` and tracing. Defaults to ``True``.

    Returns
    -------
    SCFResult
        Energies, charges, density, and convergence status.

    Raises
    ------
    ValueError
        Interactions are passed to the non-self-consistent GFN0, or the spin
        does not fit the number of electrons.
    SCFConvergenceError
        Eager SCF did not converge and ``config.force_convergence`` is set.
    """
    check_spin = eager or (
        not config.requires_iterations
        and unwrap_functorch_tensor(chrg, allow_vmap=False) is not None
    )
    n0, occ, nel = get_refocc(
        refocc, chrg, spin, ihelp, validate_spin=check_spin
    )

    # The alpha and beta occupations sum to the uncorrected electron count;
    # an explicit spin that does not fit it is corrected and reported.
    spin_bit = (
        None if spin is None else spin_status(nel.sum(-1, keepdim=True), spin)
    )

    def _with_spin(res: SCFResult) -> SCFResult:
        return (
            res
            if spin_bit is None
            else res.replace(status=res.status | spin_bit)
        )

    inputs = setup_scf_inputs(
        numbers, integrals, n0, occ, nel, entries, ihelp, config
    )
    if not config.requires_iterations:
        if entries:
            names = ", ".join(e.component.label for e in entries)
            raise ValueError(
                "Non-self-consistent GFN0 does not support charge-dependent "
                f"Interaction components (received: {names})."
            )

        return _with_spin(_solve_noniterative(inputs, eager=eager))

    guess = get_guess(
        numbers, positions, chrg, ihelp, config.guess, validate=eager
    )
    if config.differentiation is SCFDifferentiation.IMPLICIT:
        return _with_spin(_solve_implicit(guess, inputs, config))

    if config.differentiation is not SCFDifferentiation.UNROLLED:
        raise ValueError(
            f"Unknown differentiation policy '{config.differentiation}'."
        )

    # Derivatives of this result are taken through the iterations that run
    # below; second and higher derivatives are truncated (see the docstring
    # of SCFDifferentiation.UNROLLED).
    settings = setup_solver_settings(config, guess.dtype)
    x0, prob = _variable_problem(guess, inputs, config, primal=False)
    if not eager:
        return _with_spin(
            solve_scf_problem(x0, prob, settings, config.converger)
        )

    res, final_step, first_ff, damp = _solve_scf_with_meta(
        x0, prob, settings, config.converger
    )
    final_ff = (
        ()
        if final_step.fermi_status is None
        else (fermi_failure_code(final_step.fermi_status, like=res.converged),)
    )

    @cache
    def _damping() -> list[float]:
        raw = _host_view(damp.value)
        return [] if raw is None else raw.reshape(-1).tolist()

    def _message(k: int) -> str:
        d = _damping()

        # The damping is shared by all elements when it is not batched.
        d_str = f", damping {d[k] if k < len(d) else d[0]:.2f}" if d else ""
        return (
            f"SCF did not converge after {config.maxiter} iterations "
            f"(mixer={config.mixer_name}{d_str})."
        )

    if config.maxiter == 0:
        _check_codes(first_ff, *final_ff)
    else:
        _check_mask(
            res.converged,
            _message,
            first_ff,
            *final_ff,
            warn=not config.force_convergence,
        )

    return _with_spin(res)


def reference_electron_count(refs: Tensor, ihelp: IndexHelper) -> Tensor:
    """Sum reference shell occupations across active shells."""
    shell_occ = ihelp.spread_ushell_to_shell(refs)
    return torch.where(ihelp.orbitals_per_shell != 0, shell_occ, 0.0).sum(
        -1, keepdim=True
    )


def get_orbital_refocc(refs: Tensor, ihelp: IndexHelper) -> Tensor:
    """Spread unique-shell reference occupations evenly across atomic orbitals."""
    refocc = ihelp.spread_ushell_to_orbital(refs)
    ops = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell)
    return torch.where(
        ops != 0,
        storch.safe_divide(refocc, ops.type(refocc.dtype)),
        torch.tensor(0, device=refs.device, dtype=refs.dtype),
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
    n0 = get_orbital_refocc(refs, ihelp)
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
