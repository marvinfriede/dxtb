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
"""System-level variational Hellmann-Feynman and Wigner-(2n+1) response evaluators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from dxtb import IndexHelper
from dxtb._src.calculators.model import System
from dxtb._src.calculators.singlepoint import (
    Scalar,
    _build_entries,
    _validate_inputs,
    build_integral_matrices,
)
from dxtb._src.components.classicals.dispersion.d4 import (
    DispersionD4,
    _is_standard_atm_only,
    dispersion_d4_hessian,
)
from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.components.interactions.base import (
    accumulate_interaction_potentials,
)
from dxtb._src.components.interactions.field.efieldgrad import (
    ElectricFieldGrad,
    build_electric_field_grad_cache,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.integral.evaluation import (
    contract_integral_gradients,
    contract_integral_hessian,
    evaluate_integrals_with_derivatives,
)
from dxtb._src.scf.data import SCFInputs, SCFStep
from dxtb._src.scf.iterator import solve_primal_scf
from dxtb._src.scf.map import potential_to_hamiltonian
from dxtb._src.scf.response import (
    SYM_A,
    SYM_B,
    SecondOrderCPSCF,
    build_analytic_chi0,
    build_analytic_hardness_k,
    daleckii_krein_weights,
    delta_fock_batch,
    entries_potential_flat,
    multipole_dims,
    pack_multipoles,
    solve_lu_cpscf,
    solve_second_order_cpscf,
    unpack_multipoles_to_charges,
    unpack_multipoles_to_potential,
)
from dxtb._src.scf.spectral import stop_gradient
from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor
from dxtb._src.xtb.h0 import build_hcore

__all__ = [
    "response_dipole",
    "response_dipole_deriv",
    "response_forces",
    "response_hessian",
    "response_pol_deriv",
    "response_polarizability",
    "response_quadrupole",
]

_ORDER1_ATOL = 1.0e-9
_ORDER2_ATOL = 1.0e-10
_ORDER3_ATOL = 1.0e-11


def _f0(pos: Tensor, field: Tensor | None) -> Tensor:
    return (
        pos.new_zeros((3,))
        if field is None
        else field.to(device=pos.device, dtype=pos.dtype)
    )


def _g0(pos: Tensor, field_grad: Tensor | None) -> Tensor:
    return (
        pos.new_zeros((3, 3))
        if field_grad is None
        else field_grad.to(device=pos.device, dtype=pos.dtype)
    )


@dataclass(frozen=True)
class _PrimalResponseState:
    """Converged detached SCF fixed point for variational response evaluation."""

    pos0: Tensor
    c_t: Tensor
    f_t: Tensor | None
    fg_t: Tensor | None
    mats0: IntegralMatrices
    inputs0: SCFInputs
    step: SCFStep
    pot: Potential
    q_flat: Tensor
    v_flat: Tensor
    occ_tot: Tensor
    w_density: Tensor
    int_derivs: tuple[Tensor, Tensor | None, Tensor | None] | None


@dataclass(frozen=True)
class _SurrogateContext:
    """Static MO spectral and classical setup for Wigner ``(2n+1)`` AD."""

    sys: System
    st: _PrimalResponseState
    cls_terms: tuple[Any, ...]
    gamma_tot: Tensor
    w_ch: Tensor
    inv_w_sum: Tensor
    eye_nao: Tensor
    emo_diag: Tensor


def _make_surrogate_context(
    sys: System,
    st: _PrimalResponseState,
    gamma_tot: Tensor,
    w_ch: Tensor,
    inv_w_sum: Tensor,
    cls_terms: tuple[Any, ...] = (),
) -> _SurrogateContext:
    nao = int(st.inputs0.n0.shape[-1])
    return _SurrogateContext(
        sys=sys,
        st=st,
        cls_terms=cls_terms,
        gamma_tot=gamma_tot,
        w_ch=w_ch,
        inv_w_sum=inv_w_sum,
        eye_nao=torch.eye(nao, dtype=st.pos0.dtype, device=st.pos0.device),
        emo_diag=torch.diag_embed(st.step.emo),
    )


def _solve_primal_state(
    sys: System,
    positions: Tensor,
    chrg: Scalar,
    spin: Scalar | None,
    field: Tensor | None,
    field_grad: Tensor | None,
    *,
    target_atol: float,
    with_integral_derivs: bool = False,
) -> _PrimalResponseState:
    """Converge detached primal SCF with tightened tolerance for variational response.

    Why auto-tighten ``x_atol``:
    By Hellmann-Feynman (Order 1) and Wigner's ``(2n + 1)`` theorem (Order 2),
    omitting the ``n``-th order state response leaves an ``O(||dV*||)`` error
    proportional to the primal SCF residual rather than ``O(||dV*||^2)``.
    Tightening the solver target to ``min(x_atol, 1e-9)`` (Order 1) or
    ``min(x_atol, 1e-10)`` (Order 2) adds only 1--3 Broyden/CDIIS steps while
    yielding ``1e-9``--``1e-12`` derivative accuracy. Convergence is still
    checked against the caller's configured ``user_settings`` so intentional
    low-``maxiter`` / loose-tolerance configurations never spuriously fail.
    """
    c_t, s_t, f_t, fg_t = _validate_inputs(
        sys, positions, chrg, spin, field, field_grad
    )
    assert sys.integral_setup is not None and sys.h0_setup is not None

    eager = unwrap_functorch_tensor(positions, allow_vmap=False) is not None
    with torch.no_grad():
        pos0, c0 = stop_gradient(positions), stop_gradient(c_t)
        s0 = None if s_t is None else stop_gradient(s_t)
        f0 = None if f_t is None else stop_gradient(f_t)
        fg0 = None if fg_t is None else stop_gradient(fg_t)

        if eager and with_integral_derivs:
            ov0, dp0, qp0, ds, dd, dq = evaluate_integrals_with_derivatives(
                sys.integral_setup, pos0
            )
            hc0, ref_raw = build_hcore(
                sys.h0_setup, pos0, ov0, charge=c0, ihelp=sys.ihelp
            )
            mats0 = IntegralMatrices(
                hcore=hc0.to(pos0.device),
                overlap=ov0,
                dipole=dp0,
                quadrupole=qp0,
            )
            refocc0 = ref_raw.to(pos0.device)
            int_derivs: tuple[Tensor, Tensor | None, Tensor | None] | None = (
                ds,
                dd,
                dq,
            )
        else:
            mats0, refocc0 = build_integral_matrices(
                sys.integral_setup, sys.h0_setup, sys.ihelp, pos0, c0
            )
            int_derivs = None

        entries0 = _build_entries(sys, pos0, f0, fg0)
        inputs0, step, final_pot = solve_primal_scf(
            sys.numbers,
            pos0,
            c0,
            s0,
            entries0,
            sys.ihelp,
            sys.config.scf,
            mats0,
            refocc0,
            eager=eager,
            target_atol=target_atol,
        )

        assert step.charges.mono is not None and final_pot.mono is not None
        q_flat = pack_multipoles(
            step.charges.mono, step.charges.dipole, step.charges.quad, inputs0
        )
        v_flat = pack_multipoles(
            final_pot.mono, final_pot.dipole, final_pot.quad, inputs0
        )
        occ_tot = step.occupation.sum(dim=-2)
        w_raw = (
            step.coefficients * (occ_tot * step.emo).unsqueeze(-2)
        ) @ step.coefficients.mT
        return _PrimalResponseState(
            pos0=pos0,
            c_t=c0,
            f_t=f0,
            fg_t=fg0,
            mats0=mats0,
            inputs0=inputs0,
            step=step,
            pot=unpack_multipoles_to_potential(v_flat, inputs0),
            q_flat=q_flat,
            v_flat=v_flat,
            occ_tot=occ_tot,
            w_density=0.5 * (w_raw + w_raw.mT),
            int_derivs=int_derivs,
        )


def _sum_classical_energy(
    cls_terms: tuple[Any, ...], r: Tensor, c_t: Tensor
) -> Tensor:
    e_cls = r.new_zeros(())
    for term in cls_terms:
        e_cls = (
            e_cls + term.component.get_energy(r, term.setup, charge=c_t).sum()
        )
    return e_cls


def _sum_interaction_energy(
    sys: System,
    r: Tensor,
    f_t: Tensor | None,
    fg_t: Tensor | None,
    charges: Charges,
) -> Tensor:
    entries = _build_entries(sys, r, f_t, fg_t, energy_only=True)
    e_int = r.new_zeros(())
    for ent in entries:
        e_int = (
            e_int
            + ent.component.get_energy(ent.cache, charges, sys.ihelp).sum()
        )
    return e_int


def _moment_adjoints(
    mats0: IntegralMatrices,
    eval_fn: Callable[[Tensor, Tensor | None, Tensor | None], Tensor],
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Extract AO moment cotangents ``(ws_adj, wd_adj, wq_adj)`` via reverse AD."""
    ov_g = mats0.overlap.detach().requires_grad_(True)
    dp_g = (
        None
        if mats0.dipole is None
        else mats0.dipole.detach().requires_grad_(True)
    )
    qp_g = (
        None
        if mats0.quadrupole is None
        else mats0.quadrupole.detach().requires_grad_(True)
    )
    with disable_functorch(), torch.enable_grad():
        val = eval_fn(ov_g, dp_g, qp_g)
        grads_m = torch.autograd.grad(
            val, [t for t in (ov_g, dp_g, qp_g) if t is not None]
        )
    ws_adj = 0.5 * (grads_m[0] + grads_m[0].mT)
    wd_adj = grads_m[1] if dp_g is not None else None
    wq_adj = (
        grads_m[2]
        if (dp_g is not None and qp_g is not None)
        else (grads_m[1] if (dp_g is None and qp_g is not None) else None)
    )
    return ws_adj, wd_adj, wq_adj


def _hf_nuclear_energy(
    r: Tensor, *, sys: System, st: _PrimalResponseState
) -> Tensor:
    """Evaluate the stationary Hellmann-Feynman + Pulay energy functional at ``r``.

    At SCF stationarity ``(D*, W*, q*, V*)``, ``dL/dD = 0``, ``dL/dq = 0``,
    ``dL/dV = 0``, and ``dG_Fermi/df + eps = mu`` with ``sum(df) = 0``. Hence
    ``dE/dR = dE_cls/dR + Tr(D* dF_AO(V*, R)/dR) - Tr(W* dS(R)/dR) + dE_int(q*, R)/dR``
    with zero coupled-perturbed SCF linear solves and zero matrix-Fermi calls.
    """
    assert sys.integral_setup is not None and sys.h0_setup is not None
    e_cls = _sum_classical_energy(sys.classical_terms, r, st.c_t)
    mats, _ = build_integral_matrices(
        sys.integral_setup, sys.h0_setup, sys.ihelp, r, st.c_t
    )
    fock = potential_to_hamiltonian(
        mats.hcore,
        mats.overlap,
        mats.dipole,
        mats.quadrupole,
        sys.ihelp,
        st.pot,
    )
    e_band = (st.step.density * fock).sum() - (
        st.w_density * mats.overlap
    ).sum()
    return (
        e_cls
        + e_band
        + _sum_interaction_energy(sys, r, st.f_t, st.fg_t, st.step.charges)
    )


def _hf_explicit_r_energy(
    r: Tensor, *, sys: System, st: _PrimalResponseState
) -> Tensor:
    """Evaluate explicit ``r`` terms of Hellmann-Feynman energy at fixed AO moments."""
    assert sys.h0_setup is not None
    e_cls = _sum_classical_energy(sys.classical_terms, r, st.c_t)
    hc, _ = build_hcore(
        sys.h0_setup, r, st.mats0.overlap, charge=st.c_t, ihelp=sys.ihelp
    )
    return (
        e_cls
        + (st.step.density * hc).sum()
        + _sum_interaction_energy(sys, r, st.f_t, st.fg_t, st.step.charges)
    )


def _hf_band_of_moments(
    ov_g: Tensor,
    dp_g: Tensor | None,
    qp_g: Tensor | None,
    *,
    sys: System,
    st: _PrimalResponseState,
) -> Tensor:
    assert sys.h0_setup is not None
    hc_g, _ = build_hcore(
        sys.h0_setup, st.pos0, ov_g, charge=st.c_t, ihelp=sys.ihelp
    )
    fock_g = potential_to_hamiltonian(hc_g, ov_g, dp_g, qp_g, sys.ihelp, st.pot)
    return (st.step.density * fock_g).sum() - (st.w_density * ov_g).sum()


def response_forces(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return analytical nuclear forces ``-dE/dR`` via Hellmann-Feynman + Pulay."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        target_atol=_ORDER1_ATOL,
    )
    if unwrap_functorch_tensor(st.pos0, allow_vmap=False) is not None:
        assert system.integral_setup is not None
        # Split dE_HF/dR = dE_explicit/dR|_{M_0} + sum_m <dE_band/dM_m, dM_m/dR>:
        # contracts ip integrals directly without re-evaluating primal moments
        # or allocating 4D (6, nao, nao, 3*nat) derivative tensors.
        ws_adj, wd_adj, wq_adj = _moment_adjoints(
            st.mats0, partial(_hf_band_of_moments, sys=system, st=st)
        )
        with torch.no_grad():
            g_ints = contract_integral_gradients(
                system.integral_setup, st.pos0, ws_adj, wd_adj, wq_adj
            )
        exp_fn = partial(_hf_explicit_r_energy, sys=system, st=st)
        g_exp = torch.func.grad(exp_fn)(st.pos0)
        return (-(g_exp + g_ints)).contiguous()

    hf_fn = partial(_hf_nuclear_energy, sys=system, st=st)
    return (-torch.func.grad(hf_fn)(st.pos0)).contiguous()


def response_dipole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return electric dipole moment ``-dE/dF`` from converged multipoles."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        _f0(positions, field),
        field_grad,
        target_atol=_ORDER1_ATOL,
    )
    ch = st.step.charges
    assert ch.mono is not None and ch.dipole is not None
    qat = system.ihelp.reduce_orbital_to_atom(ch.mono)
    return (
        (qat.unsqueeze(-2) @ st.pos0).squeeze(-2) + ch.dipole.sum(dim=-2)
    ).contiguous()


def _efg_component_energy(
    g: Tensor, *, pos: Tensor, charges: Charges, ihelp: IndexHelper
) -> Tensor:
    return (
        ElectricFieldGrad(field_grad=g)
        .get_energy(build_electric_field_grad_cache(pos, g), charges, ihelp)
        .sum()
    )


def response_quadrupole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return packed electric quadrupole ``-3 dE/dG`` via Hellmann-Feynman."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        field,
        _g0(positions, field_grad),
        target_atol=_ORDER1_ATOL,
    )
    assert st.fg_t is not None
    efg_fn = partial(
        _efg_component_energy,
        pos=st.pos0,
        charges=st.step.charges,
        ihelp=system.ihelp,
    )
    deriv = torch.func.grad(efg_fn)(st.fg_t)
    rows, cols = torch.tril_indices(3, 3, device=deriv.device).unbind()
    return (-3.0 * deriv[..., rows, cols]).contiguous()


def _build_cpscf_operators(
    st: _PrimalResponseState,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Assemble ``(gamma_tot, w_ch, inv_w_sum, chi0, k_mat)`` at ``st``."""
    fcfg = st.inputs0.fermi_settings
    smear = fcfg is not None and fcfg.smear
    kt = fcfg.kt if fcfg is not None else st.pos0.new_zeros(())
    with torch.no_grad():
        gamma_tot, w_ch, inv_w_sum = daleckii_krein_weights(
            st.step.emo, st.step.occupation, kt, smear
        )
        chi0 = build_analytic_chi0(
            st.inputs0, st.step.coefficients, gamma_tot, w_ch, inv_w_sum
        )
    return (
        gamma_tot,
        w_ch,
        inv_w_sum,
        chi0,
        build_analytic_hardness_k(st.inputs0, st.q_flat),
    )


def _solve_field_cpscf(
    sys: System, st: _PrimalResponseState
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
]:
    """Solve 3-RHS electric-field CPSCF ``(I - K chi0) J_{V,F} = B_F``."""
    orb_to_atom = sys.ihelp._fast_idx_1d("orb_to_at")
    assert orb_to_atom is not None
    _, nat, has_dip, has_quad = multipole_dims(st.inputs0)
    gamma_tot, w_ch, inv_w_sum, chi0, k_mat = _build_cpscf_operators(st)
    with torch.no_grad():
        parts = [-st.pos0.index_select(0, orb_to_atom)]
        if has_dip:
            eye3 = torch.eye(3, dtype=st.pos0.dtype, device=st.pos0.device)
            parts.append((-eye3).unsqueeze(0).expand(nat, 3, 3).reshape(-1, 3))
        if has_quad:
            parts.append(st.pos0.new_zeros((6 * nat, 3)))
        b_field = torch.cat(parts, dim=0)
        jq_f, jv_f, lhs = solve_lu_cpscf(chi0, k_mat, b_field)
    return jq_f, jv_f, b_field, k_mat, chi0, lhs, gamma_tot, w_ch, inv_w_sum


def response_polarizability(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return static polarizability ``-d^2E/dF^2`` via 3-RHS LU CPSCF."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        _f0(positions, field),
        field_grad,
        target_atol=_ORDER2_ATOL,
    )
    jq_f, _, b_field, *_ = _solve_field_cpscf(system, st)
    alpha = -(b_field.mT @ jq_f)
    return (0.5 * (alpha + alpha.mT)).contiguous()


def _dipole_deriv_surrogate_vec(
    r: Tensor,
    *,
    ctx: _SurrogateContext,
    jq_f: Tensor,
    jv_f: Tensor,
    qat0: Tensor,
) -> Tensor:
    """Evaluate 3-component field-directional surrogate energy at geometry ``r``.

    Why IR ``dipole_deriv`` needs only 3 CPSCF RHSs instead of ``3 * nat``:
    By Schwarz's theorem ``d(mu_a)/dR = -d^2E / (dR dF_a)``. Using the 3-RHS
    electric-field response ``(J_{q,F}, J_{V,F})`` solved at ``R_0``, the
    first-order variation of Wigner's ``(2n+1)`` surrogate Lagrangian along
    ``(J_{q,F}[:, a], J_{V,F}[:, a], e_a)`` has exact nuclear gradient
    ``d^2E / (dR dF_a)`` at ``r = R_0`` while skipping all classical terms
    (``d^2 E_cls / (dR dF) == 0``) and evaluating integrals only once.
    """
    sys, st = ctx.sys, ctx.st
    assert sys.integral_setup is not None and sys.h0_setup is not None
    mats, _ = build_integral_matrices(
        sys.integral_setup, sys.h0_setup, sys.ihelp, r, st.c_t
    )
    nao, nat, _, _ = multipole_dims(st.inputs0)
    c_star = st.step.coefficients
    delta_s = c_star.mT @ mats.overlap @ c_star - ctx.eye_nao
    b_orth = ctx.eye_nao - 0.5 * delta_s + 0.375 * (delta_s @ delta_s)

    fock0 = potential_to_hamiltonian(
        mats.hcore,
        mats.overlap,
        mats.dipole,
        mats.quadrupole,
        sys.ihelp,
        st.pot,
    )
    dh0 = (b_orth @ (c_star.mT @ fock0 @ c_star) @ b_orth) - ctx.emo_diag
    dh0_diag = torch.diagonal(dh0, dim1=-2, dim2=-1)

    dfock = delta_fock_batch(jv_f, mats, sys.ihelp, nao, nat)
    ddh = b_orth @ (c_star.mT @ dfock @ c_star) @ b_orth
    ddh_diag = torch.diagonal(ddh, dim1=-2, dim2=-1)
    g_band = (ddh_diag * st.occ_tot).sum(-1) + (
        (ctx.gamma_tot * dh0).unsqueeze(0) * ddh
    ).sum(dim=(-1, -2))
    if (
        st.inputs0.fermi_settings is not None
        and st.inputs0.fermi_settings.smear
    ):
        s0 = ctx.inv_w_sum * (ctx.w_ch @ dh0_diag)
        g_band = g_band + ((ddh_diag @ ctx.w_ch.mT) * s0).sum(-1)

    entries = _build_entries(sys, r, st.f_t, st.fg_t)
    pot_r = accumulate_interaction_potentials(
        entries, st.step.charges, sys.ihelp
    )
    assert pot_r.mono is not None
    v_r_flat = pack_multipoles(pot_r.mono, pot_r.dipole, pot_r.quad, st.inputs0)
    g_int = (v_r_flat.unsqueeze(0) @ jq_f).squeeze(0) - (
        qat0.unsqueeze(0) @ r
    ).squeeze(0)
    return g_band + g_int


def response_dipole_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return Cartesian dipole derivative ``d(mu)/dR`` of shape ``(3, nat, 3)``."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        _f0(positions, field),
        field_grad,
        target_atol=_ORDER2_ATOL,
    )
    jq_f, jv_f, _, _, _, _, gamma_tot, w_ch, inv_w_sum = _solve_field_cpscf(
        system, st
    )
    assert st.step.charges.mono is not None
    qat0 = system.ihelp.reduce_orbital_to_atom(st.step.charges.mono)
    ctx = _make_surrogate_context(system, st, gamma_tot, w_ch, inv_w_sum)
    vec_fn = partial(
        _dipole_deriv_surrogate_vec, ctx=ctx, jq_f=jq_f, jv_f=jv_f, qat0=qat0
    )
    return (-torch.func.jacrev(vec_fn)(st.pos0)).contiguous()


def _surrogate_lagrangian_given_moments(
    q_f: Tensor,
    v_f: Tensor,
    r: Tensor,
    ovlp: Tensor,
    dip_m: Tensor | None,
    quad_m: Tensor | None,
    *,
    ctx: _SurrogateContext,
    dfock_extra: Tensor | None = None,
) -> Tensor:
    """Evaluate Wigner ``(2n+1)`` surrogate Lagrangian at explicit AO moments.

    Why ``L_tilde(q, V, r)`` reproduces all 1st- and 2nd-order derivatives:
    Around fixed converged MOs ``C*`` (``C*^T S(R_0) C* = I``), let
    ``Delta_S(r) = C*^T S(r) C* - I``. The symmetric Loewdin factor
    ``B(Delta_S) = (I + Delta_S)^{-1/2} = I - 1/2 Delta_S + 3/8 Delta_S^2 + O(Delta_S^3)``
    keeps ``C(r) = C* B(Delta_S)`` ``S(r)``-orthonormal through 2nd order in
    ``r - R_0``, capturing all Pulay overlap-derivative and connection terms
    automatically. Expanding the exact grand-canonical band free energy in
    ``Delta_H = B F_MO(V, r) B - diag(eps*)`` to 2nd order via ``gamma_tot``
    and ``(w_ch, inv_w_sum)`` matches the true electronic free energy ``W(V, r)``
    in value, gradient, and Hessian at ``(V*, R_0)`` without any ``eigh`` or
    ``_matrix_fermi`` calls on the 2nd-order AD tape.
    """
    sys, st = ctx.sys, ctx.st
    assert sys.h0_setup is not None
    e_cls = _sum_classical_energy(ctx.cls_terms, r, st.c_t)
    hcore, _ = build_hcore(
        sys.h0_setup, r, ovlp, charge=st.c_t, ihelp=sys.ihelp
    )
    fock = potential_to_hamiltonian(
        hcore,
        ovlp,
        dip_m,
        quad_m,
        sys.ihelp,
        unpack_multipoles_to_potential(v_f, st.inputs0),
    )
    if dfock_extra is not None:
        fock = fock + dfock_extra

    c_star = st.step.coefficients
    delta_s = c_star.mT @ ovlp @ c_star - ctx.eye_nao
    b_orth = ctx.eye_nao - 0.5 * delta_s + 0.375 * (delta_s @ delta_s)
    dh = (b_orth @ (c_star.mT @ fock @ c_star) @ b_orth) - ctx.emo_diag
    dh_diag = torch.diagonal(dh, dim1=-2, dim2=-1)

    w_tilde = (st.occ_tot * dh_diag).sum() + 0.5 * (
        ctx.gamma_tot * dh * dh
    ).sum()
    if (
        st.inputs0.fermi_settings is not None
        and st.inputs0.fermi_settings.smear
    ):
        s_ch = ctx.w_ch @ dh_diag
        w_tilde = w_tilde + 0.5 * (ctx.inv_w_sum * s_ch * s_ch).sum()

    ch = unpack_multipoles_to_charges(q_f, st.inputs0)
    e_int = _sum_interaction_energy(sys, r, st.f_t, st.fg_t, ch)
    nao = int(st.inputs0.n0.shape[-1])
    legendre = -(v_f * q_f).sum() + (v_f[:nao] * st.inputs0.n0).sum()
    return e_cls + w_tilde + legendre + e_int


def _surrogate_lagrangian_linearized(
    q_f: Tensor,
    v_f: Tensor,
    r: Tensor,
    *,
    ctx: _SurrogateContext,
    ds_t: Tensor,
    dfock_dq_t: Tensor | None,
) -> Tensor:
    """Evaluate ``L_tilde`` on 1st-order linearized AO moments ``M_0 + M'_0 dr``.

    Why pre-contracting ``(dD, dTheta)`` and using 1D ``dr @ ds_t`` is exact and fast:
    1. Under ``jacrev``'s ``3*nat``-wide ``vmap``, ``1D_batched @ 2D_unbatched``
       dispatches to a single 2D BLAS GEMM ``(3*nat, 3*nat) @ (3*nat, nao^2)``
       instead of expanding 3D ``bmm`` buffers.
    2. Splitting ``F_dip+quad(V, M_lin(r))`` into ``F_dip+quad(V, M_0) +
       F_dip+quad(V*, dM[dr])`` plus the bilinear remainder ``F_dip+quad(V - V*,
       dM[dr])`` avoids differentiating 4D ``(3|6, nao, nao, 3*nat)`` tensors
       inside ``jacrev(grad)``; the bilinear remainder has zero ``H_RR`` and
       ``B_q`` derivatives at ``(V*, R_0)`` and contributes analytically to
       ``B_V`` via ``Tr(D_eff dF_dip+quad)``.
    """
    st = ctx.st
    nao = int(st.inputs0.n0.shape[-1])
    dr = (r - st.pos0).reshape(-1)
    ov_lin = st.mats0.overlap + (dr @ ds_t).reshape(nao, nao)
    dfock_extra = (
        None if dfock_dq_t is None else (dr @ dfock_dq_t).reshape(nao, nao)
    )
    return _surrogate_lagrangian_given_moments(
        q_f,
        v_f,
        r,
        ov_lin,
        st.mats0.dipole,
        st.mats0.quadrupole,
        ctx=ctx,
        dfock_extra=dfock_extra,
    )


def _surrogate_lagrangian(
    q_f: Tensor, v_f: Tensor, r: Tensor, *, ctx: _SurrogateContext
) -> Tensor:
    """Evaluate Wigner ``(2n+1)`` surrogate Lagrangian with live AO integrals."""
    sys, st = ctx.sys, ctx.st
    assert sys.integral_setup is not None and sys.h0_setup is not None
    mats, _ = build_integral_matrices(
        sys.integral_setup, sys.h0_setup, sys.ihelp, r, st.c_t
    )
    return _surrogate_lagrangian_given_moments(
        q_f, v_f, r, mats.overlap, mats.dipole, mats.quadrupole, ctx=ctx
    )


def _surrogate_at_r0(
    ov_g: Tensor,
    dp_g: Tensor | None,
    qp_g: Tensor | None,
    *,
    ctx: _SurrogateContext,
) -> Tensor:
    st = ctx.st
    return _surrogate_lagrangian_given_moments(
        st.q_flat, st.v_flat, st.pos0, ov_g, dp_g, qp_g, ctx=ctx
    )


def response_hessian(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    matrix: bool = False,
) -> Tensor:
    """Return nuclear Hessian ``d^2E/dR^2`` via Wigner ``(2n+1)`` + 1 LU CPSCF."""
    eager = unwrap_functorch_tensor(positions, allow_vmap=False) is not None
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        target_atol=_ORDER2_ATOL,
        with_integral_derivs=eager,
    )
    orb_to_atom = system.ihelp._fast_idx_1d("orb_to_at")
    assert orb_to_atom is not None
    nao, nat, has_dip, has_quad = multipole_dims(st.inputs0)
    gamma_tot, w_ch, inv_w_sum, chi0, k_mat = _build_cpscf_operators(st)

    cls_terms: list[Any] = []
    h_d4_cls = st.pos0.new_zeros((nat, 3, nat, 3))
    if eager:
        for term in system.classical_terms:
            if type(term.component) is DispersionD4 and _is_standard_atm_only(
                term.setup, st.pos0, None
            ):
                h_d4_cls = h_d4_cls + dispersion_d4_hessian(
                    term.setup, st.pos0, st.c_t
                )
            else:
                cls_terms.append(term)
    else:
        cls_terms = list(system.classical_terms)

    ctx = _make_surrogate_context(
        system, st, gamma_tot, w_ch, inv_w_sum, tuple(cls_terms)
    )

    dof, npot = 3 * nat, int(st.v_flat.shape[0])
    bv_rem: list[tuple[int, Tensor]] = []

    if eager and st.int_derivs is not None:
        assert system.integral_setup is not None
        ds, dd, dq = st.int_derivs
        ov0, dp0, qp0 = st.mats0.overlap, st.mats0.dipole, st.mats0.quadrupole
        ws_adj, wd_adj, wq_adj = _moment_adjoints(
            st.mats0, partial(_surrogate_at_r0, ctx=ctx)
        )
        with torch.no_grad():
            h_ints = contract_integral_hessian(
                system.integral_setup, st.pos0, ws_adj, wd_adj, wq_adj
            )
            ds_t = ds.reshape(nao * nao, dof).mT.contiguous()
            df_dq: Tensor | None = None
            for m0, dm, pot_m in (
                (dp0, dd, st.pot.dipole),
                (qp0, dq, st.pot.quad),
            ):
                if m0 is not None and dm is not None and pot_m is not None:
                    sp_m = pot_m.index_select(0, orb_to_atom)
                    cm = 0.5 * (dm * sp_m.mT[:, None, :, None]).sum(0)
                    term_m = -(cm + cm.transpose(0, 1))
                    df_dq = term_m if df_dq is None else (df_dq + term_m)
            dfock_dq_t = (
                None
                if df_dq is None
                else df_dq.reshape(nao * nao, dof).mT.contiguous()
            )

            if (has_dip and dd is not None) or (has_quad and dq is not None):
                fock0 = potential_to_hamiltonian(
                    st.mats0.hcore, ov0, dp0, qp0, system.ihelp, st.pot
                )
                c_star = st.step.coefficients
                dh0 = (c_star.mT @ fock0 @ c_star) - ctx.emo_diag
                g_mo = torch.diag_embed(st.occ_tot) + gamma_tot * dh0
                if (
                    st.inputs0.fermi_settings is not None
                    and st.inputs0.fermi_settings.smear
                ):
                    s0 = w_ch @ torch.diagonal(dh0, dim1=-2, dim2=-1)
                    g_mo = g_mo + torch.diag_embed(w_ch.mT @ (inv_w_sum * s0))
                de_raw = c_star @ g_mo @ c_star.mT
                d_eff_3d = (0.5 * (de_raw + de_raw.mT)).unsqueeze(-1)
                off_m = nao
                for active_m, dm, n_c in ((has_dip, dd, 3), (has_quad, dq, 6)):
                    if active_m and dm is not None:
                        orb_rem = (
                            -(d_eff_3d.unsqueeze(0) * dm).sum(1).movedim(0, 1)
                        )
                        rem = st.pos0.new_zeros((nat, n_c, dof)).index_add(
                            0, orb_to_atom, orb_rem
                        )
                        bv_rem.append((off_m, rem.reshape(n_c * nat, dof)))
                    if active_m:
                        off_m += n_c * nat

        lag_fn: Callable[[Tensor, Tensor, Tensor], Tensor] = partial(
            _surrogate_lagrangian_linearized,
            ctx=ctx,
            ds_t=ds_t,
            dfock_dq_t=dfock_dq_t,
        )
        # Differentiate wrt r (arg 2), then wrt (q_f, v_f, r) (args 0, 1, 2):
        grad_r_fn = torch.func.grad(lag_fn, argnums=2)
        bq_t, bv_t, h_rr_lin = torch.func.jacrev(grad_r_fn, argnums=(0, 1, 2))(
            st.q_flat, st.v_flat, st.pos0
        )
        h_rr = h_rr_lin + h_d4_cls + h_ints
    else:
        lag_fn = partial(_surrogate_lagrangian, ctx=ctx)
        # Differentiate wrt r (arg 2), then wrt (q_f, v_f, r) (args 0, 1, 2):
        grad_r_fn = torch.func.grad(lag_fn, argnums=2)
        bq_t, bv_t, h_rr = torch.func.jacrev(grad_r_fn, argnums=(0, 1, 2))(
            st.q_flat, st.v_flat, st.pos0
        )

    with torch.no_grad():
        bq = bq_t.reshape(dof, npot).mT
        bv = bv_t.reshape(dof, npot).mT.clone()
        for off_m, rem in bv_rem:
            bv[off_m : off_m + rem.shape[0]] += rem
        h_rr_mat = h_rr.reshape(dof, dof)

        # Stationary conditions of L_tilde wrt (V, q) yield the exact CPSCF
        # Schur-complement system:
        #   -Jq + chi0 Jv = B_V,   K Jq - Jv = -B_q
        #   => (I - K chi0) Jv = B_q + K B_V,   Jq = chi0 Jv + B_V
        #   => H_tot = H_RR + B_q^T Jq + B_V^T Jv.
        jq, jv, _ = solve_lu_cpscf(chi0, k_mat, bq, bv)
        h_resp = (bq.mT @ jq) + (bv.mT @ jv)
        h_tot = 0.5 * (h_rr_mat + h_resp + (h_rr_mat + h_resp).mT)

    return (
        h_tot.contiguous()
        if matrix
        else h_tot.reshape(nat, 3, nat, 3).contiguous()
    )


def _pol_deriv_hf_vec6(
    r: Tensor,
    *,
    sys: System,
    st: _PrimalResponseState,
    resp2: SecondOrderCPSCF,
) -> Tensor:
    """Evaluate the 6 symmetric ``d^2/dF_a dF_b`` Hellmann-Feynman scalars at ``r``."""
    assert sys.integral_setup is not None and sys.h0_setup is not None
    mats, _ = build_integral_matrices(
        sys.integral_setup, sys.h0_setup, sys.ihelp, r, st.c_t
    )
    nao, nat, _, _ = multipole_dims(st.inputs0)
    entries_no_f = _build_entries(sys, r, None, st.fg_t)
    pot0_fn = partial(
        entries_potential_flat, entries=entries_no_f, inputs=st.inputs0
    )
    v_int0, kv_0 = torch.func.jvp(pot0_fn, (st.q_flat,), (resp2.q1[:, 0],))
    _, kv_1 = torch.func.jvp(pot0_fn, (st.q_flat,), (resp2.q1[:, 1],))
    _, kv_2 = torch.func.jvp(pot0_fn, (st.q_flat,), (resp2.q1[:, 2],))
    kv = torch.stack((kv_0, kv_1, kv_2), dim=0)

    fock0 = potential_to_hamiltonian(
        mats.hcore,
        mats.overlap,
        mats.dipole,
        mats.quadrupole,
        sys.ihelp,
        st.pot,
    )
    dfock_v1 = delta_fock_batch(resp2.v1, mats, sys.ihelp, nao, nat)
    dfock_v2 = delta_fock_batch(resp2.v2, mats, sys.ihelp, nao, nat)
    idx_a = torch.tensor(SYM_A, device=r.device)
    idx_b = torch.tensor(SYM_B, device=r.device)

    s_band = (
        (resp2.d2 * fock0.unsqueeze(0)).sum(dim=(-1, -2))
        + (
            resp2.d1.index_select(0, idx_a) * dfock_v1.index_select(0, idx_b)
        ).sum(dim=(-1, -2))
        + (
            resp2.d1.index_select(0, idx_b) * dfock_v1.index_select(0, idx_a)
        ).sum(dim=(-1, -2))
        + (st.step.density.unsqueeze(0) * dfock_v2).sum(dim=(-1, -2))
        - (resp2.w2 * mats.overlap.unsqueeze(0)).sum(dim=(-1, -2))
    )
    s_int0 = (v_int0.unsqueeze(0) * resp2.q2.mT).sum(-1) + (
        resp2.q1.mT.index_select(0, idx_a) * kv.index_select(0, idx_b)
    ).sum(-1)
    assert st.f_t is not None
    rf0 = (r @ st.f_t.unsqueeze(-1)).squeeze(-1)
    s_ef = (
        -(resp2.q2_at * rf0.unsqueeze(0)).sum(-1)
        - (resp2.q1_at.index_select(0, idx_a) * r[:, SYM_B].mT).sum(-1)
        - (resp2.q1_at.index_select(0, idx_b) * r[:, SYM_A].mT).sum(-1)
    )
    return s_band + s_int0 + s_ef


def response_pol_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return polarizability derivative ``d(alpha)/dR`` of shape ``(3, 3, nat, 3)``."""
    st = _solve_primal_state(
        system,
        positions,
        chrg,
        spin,
        _f0(positions, field),
        field_grad,
        target_atol=_ORDER3_ATOL,
    )
    jq_f, jv_f, _, k_mat, chi0, lhs, _, w_ch, inv_w_sum = _solve_field_cpscf(
        system, st
    )
    resp2 = solve_second_order_cpscf(
        st.inputs0,
        st.step,
        st.pot,
        st.q_flat,
        jq_f,
        jv_f,
        k_mat,
        chi0,
        lhs,
        w_ch,
        inv_w_sum,
    )
    vec6_fn = partial(_pol_deriv_hf_vec6, sys=system, st=st, resp2=resp2)
    g6 = -torch.func.jacrev(vec6_fn)(st.pos0)
    rows = [
        torch.stack((g6[0], g6[1], g6[3])),
        torch.stack((g6[1], g6[2], g6[4])),
        torch.stack((g6[3], g6[4], g6[5])),
    ]
    return torch.stack(rows).contiguous()
