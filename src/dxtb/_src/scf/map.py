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
"""Stateless SCF maps, Hamiltonian evaluation, and electronic observables."""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import torch
from tad_mctc import storch
from tad_mctc.autograd import nested_jvp
from tad_mctc.batch import real_atoms
from tad_mctc.typing import Tensor

from dxtb import IndexHelper, labels
from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.components.interactions.base import (
    accumulate_interaction_potentials,
    interactions_multipole_flags,
)
from dxtb._src.utils.tensors import tracks_derivatives
from dxtb._src.wavefunction.filling import FermiStatus, _FermiCoreState

from ..wavefunction import filling
from .data import (
    MultipoleLayout,
    SCFInputs,
    SCFResult,
    SCFStep,
)
from .spectral import (
    _all_true_host,
    _prepare_matrix,
    _scalar_true_host,
    aufbau_density_matrix,
    fermi_density_and_free_energy,
    fermi_density_matrix,
)

__all__ = [
    "build_scf_result",
    "density_to_charges_and_core_energy",
    "electronic_energy_from_spectral",
    "evaluate_hamiltonian",
    "evaluate_potential",
    "fock_initial_guess",
    "fock_map",
    "free_energy_from_spectral",
    "interaction_energy_from_charges",
    "potential_from_charges",
    "potential_initial_guess",
    "potential_map",
    "potential_to_hamiltonian",
    "scf_map",
    "validate_fock_state",
]

_ATOMIC_ERR = (
    "fermi_partition='atomic' does not support higher-order derivatives "
    "(order >= 2); use fermi_partition='equal'."
)


class _AtomicFermiGuard(torch.autograd.Function):
    """Allow first-order AD and reject order >= 2 for atomic Fermi partition."""

    @staticmethod
    def forward(x: Tensor, order: int) -> Tensor:
        del order
        return x.clone()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        ctx.order = inputs[1]
        ctx.save_for_forward(inputs[0])

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        if ctx.order >= 1:
            raise NotImplementedError(_ATOMIC_ERR)

        return _AtomicFermiGuard.apply(grad_output, 1), None

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any, tangent: Tensor | None, _dorder: Any
    ) -> Tensor | None:
        del _dorder
        (x,) = ctx.saved_for_forward
        if tangent is None:
            return None

        if (
            ctx.order >= 1
            or tracks_derivatives(x)
            or tracks_derivatives(tangent)
        ):
            raise NotImplementedError(_ATOMIC_ERR)

        return _AtomicFermiGuard.apply(tangent, 1)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], x: Tensor, order: int
    ) -> tuple[Tensor, int | None]:
        del info
        return _AtomicFermiGuard.apply(x, order), in_dims[0]


def _guard(x: Tensor) -> Tensor:
    """Attach the first-order-only atomic Fermi guard to floating tensors."""
    return _AtomicFermiGuard.apply(x, 0) if x.is_floating_point() else x


def _add_multipole_h(
    cur: Tensor,
    ints: Tensor,
    val: Tensor,
    idx: IndexHelper,
    *,
    fast_1d: bool = False,
) -> Tensor:
    """Subtract symmetric dipole or quadrupole potential contribution from Fock."""
    orb_to_at = (
        idx._fast_idx_1d("orb_to_at") if (fast_1d and val.ndim == 2) else None
    )
    sp = (
        val.index_select(0, orb_to_at)
        if orb_to_at is not None
        else idx.spread_atom_to_orbital(val, dim=-2, extra=True)
    )
    c = 0.5 * (ints * sp.mT.unsqueeze(-2)).sum(dim=-3)
    return cur - (c + c.mT)


def _raw_potential_to_hamiltonian(
    hcore: Tensor,
    overlap: Tensor,
    dipole_integrals: Tensor | None,
    quadrupole_integrals: Tensor | None,
    index: IndexHelper,
    vmono: Tensor | None,
    vdip: Tensor | None,
    vquad: Tensor | None,
    *,
    fast_1d: bool = False,
) -> Tensor:
    """Assemble AO Fock matrix from core Hamiltonian and raw multipole tensors."""
    h = hcore
    if vmono is not None:
        h = h - 0.5 * overlap * (vmono.unsqueeze(-1) + vmono.unsqueeze(-2))

    if vdip is not None and dipole_integrals is not None:
        h = _add_multipole_h(h, dipole_integrals, vdip, index, fast_1d=fast_1d)

    if vquad is not None and quadrupole_integrals is not None:
        h = _add_multipole_h(
            h, quadrupole_integrals, vquad, index, fast_1d=fast_1d
        )

    return h


def potential_to_hamiltonian(
    hcore: Tensor,
    overlap: Tensor,
    dipole_integrals: Tensor | None,
    quadrupole_integrals: Tensor | None,
    index: IndexHelper,
    potential: Potential,
) -> Tensor:
    """Assemble AO Fock matrix from core Hamiltonian and multipole potentials."""
    return _raw_potential_to_hamiltonian(
        hcore,
        overlap,
        dipole_integrals,
        quadrupole_integrals,
        index,
        potential.mono,
        potential.dipole,
        potential.quadrupole,
    )


def _h_from_pot(pot: Potential, inputs: SCFInputs) -> Tensor:
    """Build the Fock matrix for ``pot`` using ``inputs.integrals``."""
    ints = inputs.integrals
    return _raw_potential_to_hamiltonian(
        ints.hcore,
        ints.overlap,
        ints.dipole,
        ints.quadrupole,
        inputs.index,
        pot.mono,
        pot.dipole,
        pot.quadrupole,
    )


def potential_from_charges(charges: Charges, inputs: SCFInputs) -> Potential:
    """Accumulate multipole potentials across all ``InteractionEntry`` items."""
    if inputs.potential_plan is not None:
        return inputs.potential_plan.eval_potential(
            inputs.interactions, charges, inputs.index
        )

    return accumulate_interaction_potentials(
        inputs.interactions, charges, inputs.index
    )


def _reduce_mp_orbital_to_atom(
    density: Tensor,
    mp_ints: Tensor,
    inputs: SCFInputs,
    *,
    fast_1d: bool = False,
) -> Tensor:
    orb_mp = -(density.unsqueeze(-3) * mp_ints.mT).sum(dim=-1).mT
    orb_to_at = (
        inputs.index._fast_idx_1d("orb_to_at")
        if (fast_1d and density.ndim == 2)
        else None
    )
    if orb_to_at is not None:
        nat = int(inputs.numbers.shape[-1])
        return density.new_zeros((nat, orb_mp.shape[-1])).index_add(
            0, orb_to_at, orb_mp
        )

    return inputs.index.reduce_orbital_to_atom(orb_mp, extra=True, dim=-2)


def _density_to_raw_charges(
    density: Tensor,
    inputs: SCFInputs,
    *,
    need_dipole: bool = True,
    need_quad: bool = True,
    fast_1d: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Compute raw ``(mono, dipole, quad)`` tensors without ``Charges`` allocation."""
    ints = inputs.integrals
    mono = inputs.n0 - (density * ints.overlap.mT).sum(dim=-1)
    dip = (
        None
        if (ints.dipole is None or not need_dipole)
        else _reduce_mp_orbital_to_atom(
            density, ints.dipole, inputs, fast_1d=fast_1d
        )
    )
    quad = (
        None
        if (ints.quadrupole is None or not need_quad)
        else _reduce_mp_orbital_to_atom(
            density, ints.quadrupole, inputs, fast_1d=fast_1d
        )
    )
    return mono, dip, quad


def density_to_charges_and_core_energy(
    density: Tensor,
    inputs: SCFInputs,
    *,
    include_core_energy: bool = True,
    need_dipole: bool = True,
    need_quad: bool = True,
) -> tuple[Charges, Tensor]:
    """Compute Mulliken multipole charges and core energies from AO density."""
    orb_e = (
        (density * inputs.integrals.hcore.mT).sum(dim=-1)
        if include_core_energy
        else inputs.n0
    )
    mono, dip, quad = _density_to_raw_charges(
        density, inputs, need_dipole=need_dipole, need_quad=need_quad
    )
    return Charges(mono=mono, dipole=dip, quadrupole=quad), orb_e


def _fermi_core(
    emo: Tensor, smask: Tensor, inputs: SCFInputs, diff_order: int
) -> tuple[_FermiCoreState, Tensor]:
    """Solve scalar MO Fermi occupations for ``emo``."""
    assert inputs.fermi_settings is not None
    cfg = inputs.fermi_settings
    ch_e = emo.unsqueeze(-2).expand(*inputs.nel.shape, emo.shape[-1])
    ch_m = smask.unsqueeze(-2).expand_as(ch_e)
    state = filling._get_fermi_occupation_core_state(
        inputs.nel,
        ch_e,
        cfg.kt,
        mask=ch_m,
        thr=cfg.threshold,
        maxiter=cfg.maxiter,
        diff_order=diff_order,
    )
    return state, ch_m


def _primal_spectrum(
    hamiltonian: Tensor,
    inputs: SCFInputs,
    *,
    include_fermi_state: bool = True,
    eager_cpu: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, _FermiCoreState | None]:
    """Evaluate primal spectrum and AO density with a single ``eigh``."""
    nao, dev, dt = hamiltonian.shape[-1], hamiltonian.device, hamiltonian.dtype
    all_act = (
        inputs.all_orbitals_active
        if eager_cpu
        else (
            (inputs.all_orbitals_active and dev.type == "cpu")
            if inputs.potential_plan is not None
            else _all_true_host(inputs.orbital_mask)
        )
    )
    h_orth, spec_h, active = _prepare_matrix(
        hamiltonian,
        inputs.inverse_cholesky,
        inputs.orbital_mask,
        all_active=all_act,
    )
    if all_act:
        fin_h = torch.isfinite(h_orth).all(dim=(-1, -2))
        fin = (
            fin_h
            if (inputs.inv_chol_finite and (eager_cpu or dev.type == "cpu"))
            else (
                fin_h
                & torch.isfinite(inputs.inverse_cholesky).all(dim=(-1, -2))
            )
        )
        fin_ok = bool(fin.all()) if eager_cpu else _scalar_true_host(fin)
        evals, u = torch.linalg.eigh(
            spec_h if fin_ok else torch.where(fin[..., None, None], spec_h, 0.0)
        )
        coeffs = inputs.inverse_cholesky.mT @ u
        emo = (
            evals
            if fin_ok
            else torch.where(fin.unsqueeze(-1), evals, float("nan"))
        )
        if (
            fin_ok
            and not include_fermi_state
            and inputs.fermi_settings is not None
            and inputs.fermi_settings.smear
        ):
            cfg = inputs.fermi_settings
            fast_occ = filling.primal_fermi_occupation(
                emo,
                inputs.nel,
                cfg.kt,
                cfg.threshold,
                cfg.maxiter,
                pre_unwrapped=eager_cpu,
            )
            if fast_occ is not None:
                d = (coeffs * fast_occ.sum(-2).unsqueeze(-2)) @ coeffs.mT
                return 0.5 * (d + d.mT), emo, coeffs, fast_occ, None

        pair: Tensor | None = None
    else:
        pair = active.unsqueeze(-1) & active.unsqueeze(-2)
        fin_h = torch.where(pair, torch.isfinite(h_orth), True).all(
            dim=(-1, -2)
        )
        fin = fin_h & torch.isfinite(inputs.inverse_cholesky).all(dim=(-1, -2))
        evals, u = torch.linalg.eigh(
            torch.where(fin[..., None, None], spec_h, 0.0)
        )
        li = torch.where(pair, inputs.inverse_cholesky, 0.0)
        coeffs = li.mT @ torch.where(active.unsqueeze(-1), u, 0.0)

    act_cnt = active.sum(-1)
    idx = torch.arange(nao, device=dev)
    smask = idx < act_cnt.unsqueeze(-1)
    if not all_act:
        emo = torch.where(
            fin.unsqueeze(-1), torch.where(smask, evals, 0.0), float("nan")
        )

    f_state: _FermiCoreState | None = None
    if inputs.fermi_settings is None or not inputs.fermi_settings.smear:
        occ = inputs.occupation
        cnt_f = act_cnt.to(dt).unsqueeze(-1)
        eff = inputs.nel.to(dtype=dt, device=dev).clamp_min(0.0).minimum(cnt_f)
        rk = eff.floor().to(torch.long).minimum(act_cnt.unsqueeze(-1))
        fr = eff - rk.to(dt)
        occ_c = torch.where(
            idx < rk.unsqueeze(-1),
            1.0,
            torch.where(idx == rk.unsqueeze(-1), fr.unsqueeze(-1), 0.0),
        )
        occ_tot = torch.where(smask.unsqueeze(-2), occ_c, 0.0).sum(-2)
        lo = evals.gather(-1, (rk - 1).clamp(0, nao - 1))
        hi = evals.gather(-1, rk.clamp(0, nao - 1))
        nrk = torch.minimum(rk + 1, act_cnt.unsqueeze(-1))
        hi2 = evals.gather(-1, nrk.clamp(0, nao - 1))
        c1 = (rk > 0) & (rk < act_cnt.unsqueeze(-1)) & ((hi - lo).abs() == 0.0)
        c2 = (
            (fr > 0.0)
            & (nrk > 0)
            & (nrk < act_cnt.unsqueeze(-1))
            & ((hi2 - hi).abs() == 0.0)
        )
        ok_d = fin & ~(c1 | c2).any(-1)
    else:
        f_state, ch_m = _fermi_core(emo, smask, inputs, 0)
        occ = f_state.result.occupation
        occ_tot = torch.where(ch_m, occ, 0.0).sum(-2)
        ok_d = fin & torch.isfinite(occ).all(dim=(-1, -2))

    d = (coeffs * occ_tot.unsqueeze(-2)) @ coeffs.mT
    d_sym = (
        0.5 * (d + d.mT)
        if pair is None
        else torch.where(pair, 0.5 * (d + d.mT), 0.0)
    )
    d_out = (
        d_sym
        if _scalar_true_host(ok_d)
        else torch.where(ok_d[..., None, None], d_sym, float("nan"))
    )
    return d_out, emo, coeffs, occ, f_state


def _transitional_diagonalize(
    hamiltonian: Tensor, inputs: SCFInputs
) -> tuple[Tensor, Tensor]:
    """Solve the orthogonalized eigensystem for MO energies and coefficients."""
    fcfg = inputs.fermi_settings
    broad = (
        "lorn"
        if fcfg is not None and fcfg.partition == labels.FERMI_PARTITION_ATOMIC
        else None
    )
    return storch.eighb(
        a=hamiltonian,
        b=None,
        l_inv=inputs.inverse_cholesky,
        is_posdef=True,
        factor=torch.finfo(hamiltonian.dtype).eps ** 0.75,
        broadening_method=broad,
    )


def _evaluate_hamiltonian_raw(
    hamiltonian: Tensor,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
    include_fermi_state: bool = True,
    skip_unused_multipoles: bool = False,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Charges,
    Tensor,
    Any,
    _FermiCoreState | None,
    Tensor | None,
]:
    """Evaluate raw electronic state tensors for ``hamiltonian``."""
    f_trace: Tensor | None = None
    if primal:
        d, emo, coeffs, occ, f_state = _primal_spectrum(
            hamiltonian, inputs, include_fermi_state=include_fermi_state
        )
    else:
        emo, coeffs = _transitional_diagonalize(hamiltonian, inputs)
        f_state = None
        if inputs.fermi_settings is None or not inputs.fermi_settings.smear:
            occ = inputs.occupation
            d = aufbau_density_matrix(
                hamiltonian,
                inputs.nel,
                l_inv=inputs.inverse_cholesky,
                mask=inputs.orbital_mask,
            )
        else:
            cfg = inputs.fermi_settings
            n_act = inputs.orbital_mask.sum(-1, keepdim=True)
            smask = torch.arange(emo.shape[-1], device=emo.device) < n_act
            f_state, _ = _fermi_core(emo, smask, inputs, cfg.diff_order)
            occ = f_state.result.occupation
            kw = {
                "l_inv": inputs.inverse_cholesky,
                "mask": inputs.orbital_mask,
                "diff_steps": filling._diff_steps(cfg.diff_order),
            }
            if (
                include_fenergy
                and cfg.partition == labels.FERMI_PARTITION_EQUAL
            ):
                d, f_trace = fermi_density_and_free_energy(
                    hamiltonian, inputs.nel, cfg.kt, f_state, **kw
                )
            else:
                d = fermi_density_matrix(
                    hamiltonian, inputs.nel, cfg.kt, f_state, **kw
                )

    f_status = None if f_state is None else f_state.result.status
    if skip_unused_multipoles:
        if inputs.potential_plan is not None:
            need_d, need_q = (
                inputs.potential_plan.needs_dipole,
                inputs.potential_plan.needs_quad,
            )
        else:
            need_d, need_q = interactions_multipole_flags(inputs.interactions)
    else:
        need_d, need_q = True, True

    charges, orb_e = density_to_charges_and_core_energy(
        d,
        inputs,
        include_core_energy=not primal or include_fermi_state,
        need_dipole=need_d,
        need_quad=need_q,
    )
    return d, emo, coeffs, occ, charges, orb_e, f_status, f_state, f_trace


def evaluate_hamiltonian(
    hamiltonian: Tensor,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
    include_fermi_state: bool = True,
    skip_unused_multipoles: bool = False,
    map_charges: Any = None,
) -> SCFStep:
    """Evaluate spectrum, AO density, and Mulliken charges for ``hamiltonian``."""
    d, emo, coeffs, occ, charges, orb_e, f_status, f_state, f_trace = (
        _evaluate_hamiltonian_raw(
            hamiltonian,
            inputs,
            primal=primal,
            include_fenergy=include_fenergy,
            include_fermi_state=include_fermi_state,
            skip_unused_multipoles=skip_unused_multipoles,
        )
    )
    mx = hamiltonian if map_charges is None else map_charges(charges)
    return SCFStep(
        mapped_x=mx,
        hamiltonian=hamiltonian,
        density=d,
        emo=emo,
        coefficients=coeffs,
        occupation=occ,
        charges=charges,
        orbital_energy=orb_e,
        fermi_status=f_status,
        fermi_state=f_state,
        fenergy_trace=f_trace,
    )


def evaluate_potential(
    potential: Potential,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
    include_fermi_state: bool = True,
) -> SCFStep:
    """Build Fock matrix from ``potential`` and evaluate its electronic state."""
    return evaluate_hamiltonian(
        _h_from_pot(potential, inputs),
        inputs,
        primal=primal,
        include_fenergy=include_fenergy,
        include_fermi_state=include_fermi_state,
    )


def _pack_charges_for_inputs(charges: Charges, *, inputs: SCFInputs) -> Tensor:
    return charges.pack(inputs.charge_layout)


def _pack_pot_for_inputs(
    charges: Charges, *, inputs: SCFInputs, layout: MultipoleLayout
) -> Tensor:
    return potential_from_charges(charges, inputs).pack(layout)


def _fock_for_inputs(charges: Charges, *, inputs: SCFInputs) -> Tensor:
    return _h_from_pot(potential_from_charges(charges, inputs), inputs)


def scf_map(
    x: Tensor,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fermi_state: bool = True,
) -> SCFStep:
    """Evaluate one stateless SCF map step in packed charge space."""
    pot = potential_from_charges(
        Charges.unpack(x, inputs.charge_layout), inputs
    )
    return evaluate_hamiltonian(
        _h_from_pot(pot, inputs),
        inputs,
        primal=primal,
        include_fermi_state=include_fermi_state,
        map_charges=functools.partial(_pack_charges_for_inputs, inputs=inputs),
    )


def potential_map(
    x: Tensor,
    inputs: SCFInputs,
    layout: MultipoleLayout,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
    include_fermi_state: bool = True,
) -> SCFStep:
    """Evaluate one stateless SCF map step in packed potential space."""
    pot = Potential.unpack(x, layout)
    return evaluate_hamiltonian(
        _h_from_pot(pot, inputs),
        inputs,
        primal=primal,
        include_fenergy=include_fenergy,
        include_fermi_state=include_fermi_state,
        skip_unused_multipoles=primal and not include_fermi_state,
        map_charges=functools.partial(
            _pack_pot_for_inputs, inputs=inputs, layout=layout
        ),
    )


def validate_fock_state(hamiltonian: Tensor, inputs: SCFInputs) -> None:
    """Validate that a Fock iterate matches the configured ``hcore`` shape."""
    expected = inputs.integrals.hcore.shape
    if hamiltonian.shape != expected:
        raise ValueError(
            f"Fock state must be a single-System matrix with shape {expected}; "
            f"received shape {tuple(hamiltonian.shape)}."
        )


def fock_initial_guess(charges: Charges, inputs: SCFInputs) -> Tensor:
    """Build an initial Fock iterate from initial multipole ``charges``."""
    return _h_from_pot(potential_from_charges(charges, inputs), inputs)


def fock_map(
    hamiltonian: Tensor,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fermi_state: bool = True,
) -> SCFStep:
    """Evaluate one stateless SCF map step in AO Fock matrix space."""
    validate_fock_state(hamiltonian, inputs)
    return evaluate_hamiltonian(
        hamiltonian,
        inputs,
        primal=primal,
        include_fermi_state=include_fermi_state,
        skip_unused_multipoles=primal and not include_fermi_state,
        map_charges=functools.partial(_fock_for_inputs, inputs=inputs),
    )


def _eval_raw_pot_tensors(
    mono: Tensor,
    dip: Tensor | None,
    quad: Tensor | None,
    inputs: SCFInputs,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    plan = inputs.potential_plan
    if plan is not None:
        return plan.eval_tensors(
            inputs.interactions, mono, dip, quad, inputs.index
        )

    pot = accumulate_interaction_potentials(
        inputs.interactions,
        Charges(mono=mono, dipole=dip, quadrupole=quad),
        inputs.index,
    )
    assert pot.mono is not None
    return pot.mono, pot.dipole, pot.quadrupole


class RawPrimalStep(NamedTuple):
    """
    Tensors of one detached primal SCF step (see :func:`primal_map_raw`),
    materialized into an :class:`SCFStep` by :func:`materialize_primal_step`.
    """

    mapped_x: Tensor
    """Mapped iterate in the layout of the SCF variable."""

    hamiltonian: Tensor
    """Fock matrix of the input iterate (shape: ``(..., nao, nao)``)."""

    density: Tensor
    """Density matrix (shape: ``(..., nao, nao)``)."""

    emo: Tensor
    """Orbital energies."""

    coefficients: Tensor
    """Orbital coefficients (shape: ``(..., nao, nao)``)."""

    occupation: Tensor
    """Orbital occupations."""

    mono: Tensor
    """Orbital-resolved Mulliken charges (shape: ``(..., nao)``)."""

    dipole: Tensor | None
    """Atom-resolved dipole moments (shape: ``(..., nat, 3)``), if needed."""

    quadrupole: Tensor | None
    """Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``), if needed."""

    fermi_status: FermiStatus | None
    """Status of the Fermi energy search (``None`` without smearing)."""

    fermi_state: _FermiCoreState | None
    """Primal Fermi state (``None`` without smearing)."""


def primal_map_raw(
    x: Tensor,
    inputs: SCFInputs,
    variable: str,
    potential_layout_obj: MultipoleLayout | None,
) -> tuple[Tensor, RawPrimalStep]:
    """Evaluate one detached primal SCF step without ``Node`` allocations."""
    ints = inputs.integrals
    plan = inputs.potential_plan
    if variable == "potential":
        assert potential_layout_obj is not None
        vm, vd, vq = potential_layout_obj.unpack_tensors(x, mul_quad=True)
        h = _raw_potential_to_hamiltonian(
            ints.hcore,
            ints.overlap,
            ints.dipole,
            ints.quadrupole,
            inputs.index,
            vm,
            vd,
            vq,
            fast_1d=True,
        )
        need_d = True if plan is None else plan.needs_dipole
        need_q = True if plan is None else plan.needs_quad
    elif variable == "charge":
        qm0, qd0, qq0 = inputs.charge_layout.unpack_tensors(x, mul_quad=False)
        vm, vd, vq = _eval_raw_pot_tensors(qm0, qd0, qq0, inputs)
        h = _raw_potential_to_hamiltonian(
            ints.hcore,
            ints.overlap,
            ints.dipole,
            ints.quadrupole,
            inputs.index,
            vm,
            vd,
            vq,
            fast_1d=True,
        )
        need_d, need_q = True, True
    else:
        validate_fock_state(x, inputs)
        h = x
        need_d = True if plan is None else plan.needs_dipole
        need_q = True if plan is None else plan.needs_quad

    d, emo, coeffs, occ, f_state = _primal_spectrum(
        h, inputs, include_fermi_state=False, eager_cpu=True
    )
    qm, qd, qq = _density_to_raw_charges(
        d, inputs, need_dipole=need_d, need_quad=need_q, fast_1d=True
    )
    if variable == "charge":
        mx = inputs.charge_layout.pack_tensors(qm, qd, qq, mul_quad=True)
    elif variable == "potential":
        assert potential_layout_obj is not None
        vm_o, vd_o, vq_o = _eval_raw_pot_tensors(qm, qd, qq, inputs)
        mx = potential_layout_obj.pack_tensors(vm_o, vd_o, vq_o, mul_quad=False)
    else:
        vm_o, vd_o, vq_o = _eval_raw_pot_tensors(qm, qd, qq, inputs)
        mx = _raw_potential_to_hamiltonian(
            ints.hcore,
            ints.overlap,
            ints.dipole,
            ints.quadrupole,
            inputs.index,
            vm_o,
            vd_o,
            vq_o,
            fast_1d=True,
        )

    f_status = None if f_state is None else f_state.result.status
    return mx, RawPrimalStep(
        mapped_x=mx,
        hamiltonian=h,
        density=d,
        emo=emo,
        coefficients=coeffs,
        occupation=occ,
        mono=qm,
        dipole=qd,
        quadrupole=qq,
        fermi_status=f_status,
        fermi_state=f_state,
    )


def materialize_primal_step(raw: RawPrimalStep, inputs: SCFInputs) -> SCFStep:
    """Materialize a single ``SCFStep`` after the primal fixed-point loop."""
    return SCFStep(
        mapped_x=raw.mapped_x,
        hamiltonian=raw.hamiltonian,
        density=raw.density,
        emo=raw.emo,
        coefficients=raw.coefficients,
        occupation=raw.occupation,
        charges=Charges(
            mono=raw.mono, dipole=raw.dipole, quadrupole=raw.quadrupole
        ),
        orbital_energy=inputs.n0,
        fermi_status=raw.fermi_status,
        fermi_state=raw.fermi_state,
        fenergy_trace=None,
    )


def potential_initial_guess(
    charges: Charges, inputs: SCFInputs
) -> tuple[Tensor, MultipoleLayout]:
    """Build an initial packed potential iterate and its ``MultipoleLayout``."""
    pot = potential_from_charges(charges, inputs)
    lay = pot.layout(nat=int(inputs.numbers.shape[-1]))
    return pot.pack(lay), lay


def interaction_energy_from_charges(
    charges: Charges, inputs: SCFInputs
) -> Tensor:
    """Sum atom-resolved interaction energies across ``InteractionEntry`` items."""
    if not inputs.interactions:
        assert charges.mono is not None
        return inputs.index.reduce_orbital_to_atom(
            torch.zeros_like(charges.mono)
        )

    terms = [
        e.component.get_energy(e.cache, charges, inputs.index)
        for e in inputs.interactions
    ]
    return torch.stack(terms, dim=0).sum(dim=0)


def electronic_energy_from_spectral(step: SCFStep, inputs: SCFInputs) -> Tensor:
    """Compute atom-resolved electronic SCF energy from ``step`` and ``inputs``."""
    core = inputs.index.reduce_orbital_to_atom(step.orbital_energy)
    return core + interaction_energy_from_charges(step.charges, inputs)


def _aufbau_free_energy_trace(inputs: SCFInputs, dtype: torch.dtype) -> Tensor:
    """Compute closed-form sub-cutoff electronic free-energy trace."""
    assert inputs.fermi_settings is not None
    act_c = inputs.orbital_mask.sum(-1)
    cnt_f = act_c.to(torch.float64).unsqueeze(-1)
    el = inputs.nel.to(torch.float64)
    eff = torch.where(el < 0.0, 0.0, torch.where(el >= cnt_f, cnt_f, el))
    rk = eff.detach().floor().to(torch.long)
    fr = eff - rk
    eps = torch.finfo(dtype).eps
    kt64 = inputs.fermi_settings.kt.to(
        device=inputs.nel.device, dtype=torch.float64
    )
    bw = kt64 * eps * math.log(eps)
    occ, hole = fr.clamp(min=eps), (1.0 - fr).clamp(min=eps)
    fw = kt64 * (occ * torch.log(occ) + hole * torch.log(hole))
    has_f = (fr.detach() > 0.0) & (rk < act_c.unsqueeze(-1))
    tr = cnt_f * bw + torch.where(has_f, fw - bw, 0.0)
    return tr.sum(-1, keepdim=True).to(dtype)


def _atomic_free_energy(step: SCFStep, inputs: SCFInputs) -> Tensor:
    r"""
    Project scalar MO Fermi entropies onto atoms via Mulliken population
    analysis using an "electronic entropy" density matrix:

    .. math::

        E_\kappa^{\mathrm{TS}} = (\mathbf{P}^{\mathrm{TS}} \mathbf{S})_{\kappa\kappa}
        \qquad\text{with}\quad
        \mathbf{P}^{\mathrm{TS}} = \mathbf{C} \cdot \mathrm{diag}(g) \cdot \mathbf{C}^T
    """
    assert inputs.fermi_settings is not None
    cfg = inputs.fermi_settings
    coeffs, emo = _guard(step.coefficients), _guard(step.emo)
    occ, ovlp, kt = (
        _guard(step.occupation),
        _guard(inputs.integrals.overlap),
        _guard(cfg.kt),
    )
    n_act = inputs.orbital_mask.sum(-1, keepdim=True)
    smask = torch.arange(emo.shape[-1], device=emo.device) < n_act
    g_mo = (
        filling.get_fermi_entropy_finite(occ, emo, kt, mask=smask)
        if cfg.smear
        else filling.get_fermi_entropy_low_temperature(occ, kt)
    )
    p_ts = (coeffs * torch.where(smask, g_mo, 0.0).unsqueeze(-2)) @ coeffs.mT
    return _guard(
        inputs.index.reduce_orbital_to_atom((p_ts * ovlp.mT).sum(dim=-1))
    )


def free_energy_from_spectral(step: SCFStep, inputs: SCFInputs) -> Tensor:
    r"""
    Compute atom-resolved electronic free energy :math:`G = -TS` from ``step``.

    .. math::

        G = -TS = k_B T \sum_i \left[
            f_i \ln(f_i) + (1 - f_i) \ln(1 - f_i)
        \right]

    Partitioned across real atoms either equally (``"equal"``, default) or via
    Mulliken population analysis (``"atomic"``; see :func:`_atomic_free_energy`).
    """
    if inputs.fermi_settings is None:
        return inputs.integrals.hcore.new_zeros(inputs.numbers.shape)

    cfg = inputs.fermi_settings
    if cfg.smear and step.fermi_state is None:
        raise RuntimeError(
            "A smeared spectral result must retain its authoritative Fermi state."
        )

    if cfg.partition == labels.FERMI_PARTITION_EQUAL:
        if not cfg.smear:
            tot = _aufbau_free_energy_trace(inputs, step.hamiltonian.dtype)
        elif step.fenergy_trace is not None:
            tot = step.fenergy_trace.unsqueeze(-1)
        else:
            assert step.fermi_state is not None
            n_act = inputs.orbital_mask.sum(-1, keepdim=True)
            smask = (
                torch.arange(step.emo.shape[-1], device=step.emo.device) < n_act
            )
            st, dev = step.fermi_state.result.status, step.emo.device
            vch = (
                st.converged.to(dev)
                & st.electron_count_ok.to(dev)
                & ~st.invalid_temperature.to(dev)
                & ~st.too_many_electrons.to(dev)
                & ~step.fermi_state.too_many.to(dev)
            )
            g_mo = filling.get_fermi_entropy_finite(
                step.occupation, step.emo, cfg.kt, mask=smask
            )
            raw = torch.where(smask, g_mo, 0.0).sum(-1, keepdim=True)
            fin = (
                torch.isfinite(step.occupation).all(dim=(-1, -2)).unsqueeze(-1)
            )
            tot = torch.where(
                fin,
                torch.where(vch.all(-1, keepdim=True), raw, 0.0),
                float("nan"),
            )

        real = real_atoms(inputs.numbers)
        n_real = real.count_nonzero(dim=-1).unsqueeze(-1)
        return torch.where(real, (tot / n_real).expand_as(real), 0.0)

    if cfg.partition == labels.FERMI_PARTITION_ATOMIC:
        return _atomic_free_energy(step, inputs)

    raise ValueError(f"Unknown Fermi free-energy partition {cfg.partition}.")


def build_scf_result(
    step: SCFStep,
    potential: Potential,
    inputs: SCFInputs,
    *,
    iterations: Tensor,
    converged: Tensor,
    residual: Tensor,
    status: Tensor,
    energy: Tensor | None = None,
    fenergy: Tensor | None = None,
) -> SCFResult:
    """Assemble an ``SCFResult`` from a finalized ``SCFStep`` and potential."""
    e = (
        electronic_energy_from_spectral(step, inputs)
        if energy is None
        else energy
    )
    fe = free_energy_from_spectral(step, inputs) if fenergy is None else fenergy
    return SCFResult(
        charges=step.charges,
        coefficients=step.coefficients,
        density=step.density,
        emo=step.emo,
        energy=e,
        fenergy=fe,
        hamiltonian=step.hamiltonian,
        occupation=step.occupation,
        potential=potential,
        iterations=iterations,
        converged=converged,
        residual=residual,
        status=status,
    )
