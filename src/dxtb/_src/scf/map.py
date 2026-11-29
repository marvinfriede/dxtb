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

import math
from dataclasses import replace
from typing import Any

import torch
from tad_mctc import storch
from tad_mctc.autograd import nested_jvp
from tad_mctc.batch import real_atoms
from tad_mctc.math import einsum

from dxtb import IndexHelper, labels
from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.typing import Tensor
from dxtb._src.wavefunction.filling import _FermiCoreState

from ..wavefunction import filling
from .data import (
    PotentialLayout,
    SCFInputs,
    SCFResult,
    SCFStep,
    pack_charges,
    pack_potential,
    potential_layout,
    unpack_charges,
    unpack_potential,
)
from .spectral import (
    _prepare_matrix,
    _tracks_derivatives,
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
            or _tracks_derivatives(x)
            or _tracks_derivatives(tangent)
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
    cur: Tensor, ints: Tensor, val: Tensor, idx: IndexHelper
) -> Tensor:
    """Subtract symmetric dipole or quadrupole potential contribution from Fock."""
    sp = idx.spread_atom_to_orbital(val, dim=-2, extra=True)
    c = 0.5 * einsum("...kij,...jk->...ij", ints, sp)
    return cur - (c + c.mT)


def potential_to_hamiltonian(
    hcore: Tensor,
    overlap: Tensor,
    dipole_integrals: Tensor | None,
    quadrupole_integrals: Tensor | None,
    index: IndexHelper,
    potential: Potential,
) -> Tensor:
    """Assemble AO Fock matrix from core Hamiltonian and multipole potentials."""
    h = hcore
    if potential.mono is not None:
        v = potential.mono
        h = h - 0.5 * overlap * (v.unsqueeze(-1) + v.unsqueeze(-2))
    if potential.dipole is not None and dipole_integrals is not None:
        h = _add_multipole_h(h, dipole_integrals, potential.dipole, index)
    if potential.quad is not None and quadrupole_integrals is not None:
        h = _add_multipole_h(h, quadrupole_integrals, potential.quad, index)
    return h


def _h_from_pot(pot: Potential, inputs: SCFInputs) -> Tensor:
    """Build the Fock matrix for ``pot`` using ``inputs.integrals``."""
    ints = inputs.integrals
    return potential_to_hamiltonian(
        ints.hcore,
        ints.overlap,
        ints.dipole,
        ints.quadrupole,
        inputs.index,
        pot,
    )


def potential_from_charges(charges: Charges, inputs: SCFInputs) -> Potential:
    """Accumulate multipole potentials across all ``InteractionEntry`` items."""
    pot = Potential(mono=torch.zeros_like(charges.mono))
    for entry in inputs.interactions:
        pot = pot + entry.component.get_potential(
            entry.cache, charges, inputs.index
        )
    return pot


def density_to_charges_and_core_energy(
    density: Tensor, inputs: SCFInputs
) -> tuple[Charges, Tensor]:
    """Compute Mulliken multipole charges and core energies from AO density."""
    ints = inputs.integrals
    orb_e = einsum("...ik,...ki->...i", density, ints.hcore)
    mono = inputs.n0 - einsum("...ik,...ki->...i", density, ints.overlap)
    dip = (
        None
        if ints.dipole is None
        else inputs.index.reduce_orbital_to_atom(
            -einsum("...ik,...mki->...im", density, ints.dipole),
            extra=True,
            dim=-2,
        )
    )
    quad = (
        None
        if ints.quadrupole is None
        else inputs.index.reduce_orbital_to_atom(
            -einsum("...ik,...mki->...im", density, ints.quadrupole),
            extra=True,
            dim=-2,
        )
    )
    return Charges(mono=mono, dipole=dip, quad=quad), orb_e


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
    hamiltonian: Tensor, inputs: SCFInputs
) -> tuple[Tensor, Tensor, Tensor, Tensor, _FermiCoreState | None]:
    """Evaluate primal spectrum and AO density with a single ``eigh``."""
    nao, dev, dt = hamiltonian.shape[-1], hamiltonian.device, hamiltonian.dtype
    h_orth, spec_h, active = _prepare_matrix(
        hamiltonian, inputs.inverse_cholesky, inputs.orbital_mask
    )
    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    fin_h = torch.where(pair, torch.isfinite(h_orth), True).all(dim=(-1, -2))
    fin = fin_h & torch.isfinite(inputs.inverse_cholesky).all(dim=(-1, -2))
    evals, u = torch.linalg.eigh(torch.where(fin[..., None, None], spec_h, 0.0))
    li = torch.where(pair, inputs.inverse_cholesky, 0.0)
    coeffs = li.mT @ torch.where(active.unsqueeze(-1), u, 0.0)
    act_cnt = active.sum(-1)
    idx = torch.arange(nao, device=dev)
    smask = idx < act_cnt.unsqueeze(-1)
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

    d = einsum("...ik,...k,...jk->...ij", coeffs, occ_tot, coeffs)
    d_sym = torch.where(pair, 0.5 * (d + d.mT), 0.0)
    return (
        torch.where(ok_d[..., None, None], d_sym, float("nan")),
        emo,
        coeffs,
        occ,
        f_state,
    )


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


def evaluate_hamiltonian(
    hamiltonian: Tensor,
    inputs: SCFInputs,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
) -> SCFStep:
    """Evaluate spectrum, AO density, and Mulliken charges for ``hamiltonian``."""
    f_trace: Tensor | None = None
    if primal:
        d, emo, coeffs, occ, f_state = _primal_spectrum(hamiltonian, inputs)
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
    charges, orb_e = density_to_charges_and_core_energy(d, inputs)
    return SCFStep(
        mapped_x=hamiltonian,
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
) -> SCFStep:
    """Build Fock matrix from ``potential`` and evaluate its electronic state."""
    return evaluate_hamiltonian(
        _h_from_pot(potential, inputs),
        inputs,
        primal=primal,
        include_fenergy=include_fenergy,
    )


def scf_map(x: Tensor, inputs: SCFInputs, *, primal: bool = False) -> SCFStep:
    """Evaluate one stateless SCF map step in packed charge space."""
    pot = potential_from_charges(
        unpack_charges(x, inputs.charge_layout), inputs
    )
    step = evaluate_potential(pot, inputs, primal=primal)
    mx = pack_charges(step.charges, inputs.charge_layout)
    return replace(step, mapped_x=mx, driving_potential=pot)


def potential_map(
    x: Tensor,
    inputs: SCFInputs,
    layout: PotentialLayout,
    *,
    primal: bool = False,
    include_fenergy: bool = True,
) -> SCFStep:
    """Evaluate one stateless SCF map step in packed potential space."""
    pot = unpack_potential(x, layout)
    step = evaluate_potential(
        pot, inputs, primal=primal, include_fenergy=include_fenergy
    )
    mx = pack_potential(potential_from_charges(step.charges, inputs), layout)
    return replace(step, mapped_x=mx, driving_potential=pot)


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
    hamiltonian: Tensor, inputs: SCFInputs, *, primal: bool = False
) -> SCFStep:
    """Evaluate one stateless SCF map step in AO Fock matrix space."""
    validate_fock_state(hamiltonian, inputs)
    step = evaluate_hamiltonian(hamiltonian, inputs, primal=primal)
    mx = _h_from_pot(potential_from_charges(step.charges, inputs), inputs)
    return replace(step, mapped_x=mx)


def potential_initial_guess(
    charges: Charges, inputs: SCFInputs
) -> tuple[Tensor, PotentialLayout]:
    """Build an initial packed potential iterate and its ``PotentialLayout``."""
    pot = potential_from_charges(charges, inputs)
    lay = potential_layout(pot)
    return pack_potential(pot, lay), lay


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
    """Project scalar MO Fermi entropies onto atoms via Mulliken populations."""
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
    p_ts = einsum(
        "...ik,...k,...jk->...ij", coeffs, torch.where(smask, g_mo, 0.0), coeffs
    )
    return _guard(
        inputs.index.reduce_orbital_to_atom(
            einsum("...ij,...ji->...i", p_ts, ovlp)
        )
    )


def free_energy_from_spectral(step: SCFStep, inputs: SCFInputs) -> Tensor:
    """Compute atom-resolved electronic free energy ``G = -TS`` from ``step``."""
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
    )
