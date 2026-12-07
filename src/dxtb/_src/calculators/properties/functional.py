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
r"""
Functional Properties
=====================

Pure functional 1st-, 2nd-, and 3rd-order ``torch.func`` property evaluators
for :class:`~dxtb._src.calculators.model.System`.

For converged SCF systems, nuclear and electric-field derivatives use a
fixed-density Cholesky formulation coupled with Wigner's :math:`(2n+1)`
composition rule. First derivatives take this route with implicit
differentiation only; second and third derivatives take it with either
differentiation policy, since derivatives unrolled through the SCF iterations
are truncated (see :class:`~dxtb._src.scf.problem.SCFDifferentiation`):

.. math::

    S = L L^T , \qquad X = L^{-T} , \qquad
    P_\text{orth}(R, \tilde{P}) = X(R)\,\tilde{P}\,X(R)^T .

Differentiating the orthonormality identity :math:`X^T S X = I` at a converged
stationary density (:math:`[\tilde{P}^*, \tilde{H}^*] = 0`) yields

.. math::

    \mathrm{Tr}\!\left(\mathrm{d}P_\text{orth}\,H^*\right)
    = -\mathrm{Tr}\!\left(W^*\,\mathrm{d}S\right) ,

recovering the exact Pulay force term through ordinary reverse-mode AD at
fixed :math:`\tilde{P}^*`, while SCF stationarity
:math:`\langle \partial\mathcal{E}/\partial\tilde{P},\, \mathrm{d}\tilde{P}^*/\mathrm{d}R \rangle = 0`
eliminates the SCF backward pass for first derivatives.

Composing forward-mode AD (``torch.func.jacfwd``) over the stationary gradient
:math:`g(x, \tilde{P}^*(x)) = \partial\mathcal{E}_\text{fixed}/\partial x|_{\tilde{P}^*}`
realizes Wigner's :math:`(2n+1)` rule: Hessians, polarizabilities, and IR
dipole derivatives (3 field tangents only) require only 1st-order SCF response
:math:`\mathrm{d}\tilde{P}^*/\mathrm{d}x`, and Raman polarizability
derivatives require only 2nd-order field response (:math:`3 \times 3`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from tad_mctc.tools.compile import is_compiling
from tad_mctc.typing import Tensor
from torch.utils import _pytree as pytree

from dxtb import IndexHelper, labels
from dxtb._src.calculators.model import System
from dxtb._src.calculators.properties.vibration import (
    IRResult,
    RamanResult,
    VibResult,
    ir_ints,
    raman_ints_depol,
    vib_analysis,
)
from dxtb._src.calculators.singlepoint import (
    _build_entries,
    _singlepoint_core,
    _validate_inputs,
    build_integral_matrices,
)
from dxtb._src.components.interactions import Charges, MultipoleLayout
from dxtb._src.components.interactions.field.efield import (
    ElectricField,
    build_electric_field_cache,
)
from dxtb._src.components.interactions.field.efieldgrad import (
    ElectricFieldGrad,
    build_electric_field_grad_cache,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.scf.data import (
    InteractionEntry,
    SCFInputs,
    SCFStep,
    setup_scf_inputs,
)
from dxtb._src.scf.guess import get_guess
from dxtb._src.scf.implicit import attach_potential_root
from dxtb._src.scf.iterator import (
    _validate_post_solve,
    get_refocc,
    solve_primal_fixed_point,
)
from dxtb._src.scf.map import (
    density_to_charges_and_core_energy,
    evaluate_potential,
    interaction_energy_from_charges,
    potential_from_charges,
)
from dxtb._src.scf.problem import SCFDifferentiation
from dxtb._src.scf.spectral import stop_gradient, stop_gradient_tree
from dxtb._src.utils.tensors import inputs_track_derivatives
from dxtb._src.wavefunction.wiberg import get_bond_order

__all__ = [
    "batch_ir_from_tensors",
    "batch_raman_from_tensors",
    "batch_vibration_from_hessian",
    "system_bond_orders",
    "system_dipole",
    "system_dipole_deriv",
    "system_energy",
    "system_forces",
    "system_hessian",
    "system_hyperpolarizability",
    "system_ir",
    "system_pol_deriv",
    "system_polarizability",
    "system_quadrupole",
    "system_raman",
    "system_third_order_directional",
    "system_vibration",
]

Scalar = Tensor | float | int
_GeomMeta = tuple[
    pytree.TreeSpec, tuple[int, ...], tuple[int, ...], list[Any], int
]
_WIGNER_PRIMAL_X_ATOL = 1.0e-8


def _fixed_ptilde_available(
    system: System, chrg: Scalar, spin: Scalar | None
) -> bool:
    """
    Return whether fixed-``P_tilde`` Wigner AD can evaluate ``system``.

    Second- and third-order properties use this route whenever it is
    available, also for ``differentiation="unrolled"``: their unrolled
    derivatives carry a truncation error that is not bounded by the SCF
    convergence criterion (see
    :class:`~dxtb._src.scf.problem.SCFDifferentiation`).
    """
    cfg = system.config
    return (
        not is_compiling()
        and not ({"all", "scf"} & set(cfg.exclude))
        and system.h0_setup is not None
        and system.refocc is not None
        and system.integral_setup is not None
        and cfg.ints.level >= labels.INTLEVEL_HCORE
        and cfg.scf.requires_iterations
        and cfg.scf.maxiter > 0
        and cfg.scf.fermi.partition == labels.FERMI_PARTITION_EQUAL
        and not inputs_track_derivatives((chrg, spin, cfg.scf.fermi.etemp))
    )


def _can_use_fixed_ptilde(
    system: System, chrg: Scalar, spin: Scalar | None
) -> bool:
    """
    Return whether first derivatives of ``system`` use fixed-``P_tilde`` AD.

    First derivatives are exact through the unrolled SCF up to the primal
    convergence error (variational stationarity), so they follow the
    configured differentiation policy.
    """
    return (
        system.config.scf.differentiation is SCFDifferentiation.IMPLICIT
        and _fixed_ptilde_available(system, chrg, spin)
    )


def _cholesky_factor(overlap: Tensor, omask: Tensor) -> Tensor:
    """
    Return lower Cholesky factor :math:`L` of padded symmetric overlap
    :math:`S = L L^T`.

    Parameters
    ----------
    overlap : Tensor
        AO overlap matrix of shape ``(..., nao, nao)``.
    omask : Tensor
        Boolean mask of active orbitals of shape ``(..., nao)``.

    Returns
    -------
    Tensor
        Lower-triangular Cholesky factor ``L`` with identity padding on
        inactive orbitals (shape: ``(..., nao, nao)``).
    """
    # Symmetrize active block and pad inactive orbitals with identity.
    s_sym = 0.5 * (overlap + overlap.mT)
    pair = omask[..., :, None] & omask[..., None, :]
    s_pad = torch.where(pair, s_sym, 0.0) + torch.diag_embed(
        (~omask).to(s_sym.dtype)
    )
    return torch.linalg.cholesky(s_pad)


def _p_orth_from_ptilde(l_chol: Tensor, p_tilde: Tensor) -> Tensor:
    r"""
    Recover the AO density matrix at fixed orthogonalized density
    :math:`\tilde{P}`:

    .. math::

        P_\text{orth}(L, \tilde{P}) = L^{-T}\,\tilde{P}\,L^{-1} .

    Parameters
    ----------
    l_chol : Tensor
        Lower Cholesky factor :math:`L` of ``S`` (shape: ``(..., nao, nao)``).
    p_tilde : Tensor
        Fixed orthogonalized density :math:`\tilde{P} = L^T P^* L`
        (shape: ``(..., nao, nao)``).

    Returns
    -------
    Tensor
        Symmetrized AO density matrix (shape: ``(..., nao, nao)``).
    """
    # Solve L^T Z = P_tilde, then L^T P^T = Z^T => P = L^{-T} P_tilde L^{-1}.
    z = torch.linalg.solve_triangular(l_chol.mT, p_tilde, upper=True)
    p = torch.linalg.solve_triangular(l_chol.mT, z.mT, upper=True).mT
    return 0.5 * (p + p.mT)


def _pack_geom_tree(
    tree: Any, overlap: Tensor
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], _GeomMeta]:
    """Split a geometry PyTree into floating, non-floating, and static leaves."""
    leaves, spec = pytree.tree_flatten(tree)
    f_vals: list[Tensor] = []
    nf_vals: list[Tensor] = []
    f_idx: list[int] = []
    nf_idx: list[int] = []
    static: list[Any] = list(leaves)
    ovlp_slot = -1
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, Tensor):
            static[idx] = None
            if leaf.is_floating_point() or leaf.is_complex():
                if ovlp_slot < 0 and leaf is overlap:
                    ovlp_slot = len(f_vals)

                f_idx.append(idx)
                f_vals.append(leaf)
            else:
                nf_idx.append(idx)
                nf_vals.append(leaf)

    assert ovlp_slot >= 0
    return (
        tuple(f_vals),
        tuple(nf_vals),
        (spec, tuple(f_idx), tuple(nf_idx), static, ovlp_slot),
    )


def _unpack_geom_tree(
    f_vals: tuple[Tensor, ...],
    nf_vals: tuple[Tensor, ...],
    meta: _GeomMeta,
) -> Any:
    """Reconstruct a geometry PyTree from packed floating/non-floating leaves."""
    spec, f_idx, nf_idx, static, _ = meta
    leaves = list(static)
    for idx, val in zip(f_idx, f_vals, strict=True):
        leaves[idx] = val

    for idx, val in zip(nf_idx, nf_vals, strict=True):
        leaves[idx] = val

    return pytree.tree_unflatten(leaves, spec)


def _build_geom_float(
    pos: Tensor,
    *,
    sys: System,
    chrg: Tensor,
    field: Tensor | None,
    fgrad: Tensor | None,
    meta_box: list[_GeomMeta],
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Build integral matrices and interaction caches for ``pos``."""
    assert sys.integral_setup is not None and sys.h0_setup is not None
    mats = build_integral_matrices(sys.integral_setup, sys.h0_setup, pos, chrg)
    assert mats.overlap is not None
    entries = _build_entries(sys, pos, field, fgrad)
    f_vals, nf_vals, meta = _pack_geom_tree((mats, entries), mats.overlap)
    meta_box.append(meta)
    return f_vals, nf_vals


def _solve_step_from_geom(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    mats: IntegralMatrices,
    entries: tuple[InteractionEntry, ...],
    *,
    attach: bool,
) -> tuple[SCFStep, SCFInputs]:
    """Solve primal implicit SCF from prebuilt geometry data, optionally attaching AD."""
    assert sys.refocc is not None
    cfg = sys.config.scf
    with nullcontext() if attach else torch.no_grad():
        refocc = sys.refocc
        if not attach:
            pos, mats, refocc, entries = stop_gradient_tree(
                (pos, mats, refocc, entries)
            )

        n0, occ, nel = get_refocc(
            refocc, chrg, spin, sys.ihelp, validate_spin=False
        )
        inputs = setup_scf_inputs(
            sys.numbers, mats, n0, occ, nel, entries, sys.ihelp, cfg
        )
        guess = get_guess(
            sys.numbers, pos, chrg, sys.ihelp, cfg.guess, validate=False
        )

        # Polish loose user tolerances toward 1e-8 for O(||dq||) stationarity
        # accuracy in one solve; falls back to user tolerances if maxiter hits.
        polish_atol = max(
            _WIGNER_PRIMAL_X_ATOL, 50.0 * torch.finfo(guess.dtype).resolution
        )
        conv_q, _, _, _, settings, _ = solve_primal_fixed_point(
            guess, inputs, cfg, polish_atol=polish_atol
        )
        if attach:
            _, step = attach_potential_root(
                conv_q,
                inputs,
                rtol=cfg.response_rtol,
                atol=cfg.response_atol,
                maxiter=cfg.response_maxiter,
            )
        else:
            pot_root = potential_from_charges(
                stop_gradient_tree(conv_q), inputs
            )
            step = evaluate_potential(
                pot_root, inputs, primal=True, include_fenergy=False
            )

        _validate_post_solve(step, inputs, settings.x_atol)

    return step, inputs


def _e_el_fixed_from_leaves(
    f_vals: tuple[Tensor, ...],
    l_chol: Tensor,
    nf_vals: tuple[Tensor, ...],
    meta: _GeomMeta,
    sys: System,
    n0: Tensor,
    p_tilde: Tensor,
    omask: Tensor,
    layout: MultipoleLayout,
) -> Tensor:
    r"""
    Return scalar electronic energy at fixed orthogonalized density
    :math:`\tilde{P}`:

    .. math::

        \mathcal{E}_\text{fixed}(f, L; \tilde{P})
        = \mathrm{Tr}\!\left(P_\text{orth}(L, \tilde{P})\,H_0\right)
        + E_\text{int}\!\left(q(P_\text{orth}, S, \dots)\right) .

    Parameters
    ----------
    f_vals : tuple[Tensor, ...]
        Packed floating leaves of ``(mats, entries)``.
    l_chol : Tensor
        Lower Cholesky factor :math:`L` of ``mats.overlap``.
    nf_vals : tuple[Tensor, ...]
        Packed non-floating tensor leaves.
    meta : _GeomMeta
        PyTree metadata produced by :func:`_pack_geom_tree`.
    sys : System
        Bound molecular system.
    n0 : Tensor
        Orbital reference populations of shape ``(nao,)`` from :class:`SCFInputs`.
    p_tilde : Tensor
        Fixed orthogonalized density :math:`\tilde{P} = L^T P^* L`.
    omask : Tensor
        Active-orbital boolean mask from :class:`SCFInputs`.
    layout : MultipoleLayout
        Multipole charge layout from :class:`SCFInputs`.

    Returns
    -------
    Tensor
        Scalar electronic energy.
    """
    mats, entries = _unpack_geom_tree(f_vals, nf_vals, meta)
    assert mats.hcore is not None and mats.overlap is not None
    empty = mats.overlap.new_empty((0,))
    p_orth = _p_orth_from_ptilde(l_chol, p_tilde)
    light_inputs = SCFInputs(
        numbers=sys.numbers,
        index=sys.ihelp,
        integrals=mats,
        n0=n0,
        nel=empty,
        occupation=empty,
        interactions=entries,
        charge_layout=layout,
        inverse_cholesky=empty,
        orbital_mask=omask,
    )
    charges, orb_e = density_to_charges_and_core_energy(p_orth, light_inputs)
    core = sys.ihelp.reduce_orbital_to_atom(orb_e)
    e_int = interaction_energy_from_charges(charges, light_inputs)
    return (core + e_int).sum(-1)


# Differentiate fixed-P_tilde electronic energy w.r.t. floating leaves
# (argnums=0) and Cholesky factor L (argnums=1).
_GRAD_EL_FIXED_LEAVES = torch.func.grad(_e_el_fixed_from_leaves, argnums=(0, 1))


def _exact_grad_el_pos(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    fgrad: Tensor | None,
    *,
    attach: bool = True,
) -> Tensor:
    r"""
    Return electronic nuclear gradient :math:`\mathrm{d}E_\text{el}/\mathrm{d}R`
    via fixed-:math:`\tilde{P}` reverse-mode VJP.

    Parameters
    ----------
    sys : System
        Bound molecular system.
    pos : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    chrg : Tensor
        Validated total charge of shape ``(1,)``.
    spin : Tensor | None
        Validated spin polarization of shape ``(1,)``, or ``None``.
    field : Tensor | None
        External electric field of shape ``(3,)``.
    fgrad : Tensor | None
        External electric field gradient of shape ``(3, 3)``.
    attach : bool, optional
        If ``True`` (default), attach implicit SCF response to
        :math:`\tilde{P}^*(R)` so outer transforms (``jacfwd``,
        ``create_graph=True``) obtain exact higher-order derivatives via
        Wigner's :math:`(2n+1)` rule. If ``False``, detach :math:`\tilde{P}^*`
        and skip the SCF backward pass.

    Returns
    -------
    Tensor
        Electronic nuclear gradient of shape ``(nat, 3)``.
    """
    # Keep non-tensor TreeSpec metadata outside torch.func.vjp(..., has_aux=True),
    # whose auxiliary return value must be a PyTree of tensors.
    meta_box: list[_GeomMeta] = []
    build_fn = partial(
        _build_geom_float,
        sys=sys,
        chrg=chrg,
        field=field,
        fgrad=fgrad,
        meta_box=meta_box,
    )
    f_vals, pullback, nf_vals = torch.func.vjp(build_fn, pos, has_aux=True)
    meta = meta_box[0]
    mats, entries = _unpack_geom_tree(f_vals, nf_vals, meta)
    step, inputs = _solve_step_from_geom(
        sys, pos, chrg, spin, mats, entries, attach=attach
    )
    assert mats.overlap is not None

    # Compute S = L L^T once; reuse L for P_tilde = L^T P* L and fold dE/dL
    # back onto the overlap gradient slot via chol_pullback.
    chol_fn = partial(_cholesky_factor, omask=inputs.orbital_mask)
    l_chol, chol_pullback = torch.func.vjp(chol_fn, mats.overlap)
    l_p = l_chol if attach else stop_gradient(l_chol)
    p_tilde = l_p.mT @ step.density @ l_p
    if not attach:
        p_tilde = stop_gradient(p_tilde)

    g_vals, g_lchol = _GRAD_EL_FIXED_LEAVES(
        f_vals,
        l_chol,
        nf_vals,
        meta,
        sys,
        inputs.n0,
        p_tilde,
        inputs.orbital_mask,
        inputs.charge_layout,
    )
    (g_ovlp,) = chol_pullback(g_lchol)
    ovlp_slot = meta[4]
    g_vals_merged = (
        *g_vals[:ovlp_slot],
        g_vals[ovlp_slot] + g_ovlp,
        *g_vals[ovlp_slot + 1 :],
    )
    (g_pos,) = pullback(g_vals_merged)
    return g_pos


def _classical_energy(sys: System, pos: Tensor, chrg: Tensor) -> Tensor:
    """Return scalar classical energy summed across ``sys.classicals``."""
    if not sys.classicals:
        return pos.new_zeros(())

    energies = sys.classicals.get_energy(pos, sys.classical_cache, charge=chrg)
    return torch.stack(list(energies.values())).sum()


# Differentiate classical energy w.r.t. positions (argnums=1).
_GRAD_CLS_POS = torch.func.grad(_classical_energy, argnums=1)
_HESS_CLS_POS = torch.func.jacrev(_GRAD_CLS_POS, argnums=1)


def _exact_grad_pos(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    fgrad: Tensor | None,
    *,
    attach: bool = True,
) -> Tensor:
    """Return total nuclear gradient ``dE/dR`` via fixed-``P_tilde`` VJP."""
    g_el = _exact_grad_el_pos(sys, pos, chrg, spin, field, fgrad, attach=attach)
    if sys.classicals:
        return _GRAD_CLS_POS(sys, pos, chrg) + g_el

    return g_el


def _efield_energy_fixed(
    field: Tensor, pos: Tensor, charges: Charges, ihelp: IndexHelper
) -> Tensor:
    """Return scalar electric-field interaction energy at fixed ``charges``."""
    return (
        ElectricField(field=field)
        .get_energy(build_electric_field_cache(pos, field), charges, ihelp)
        .sum(-1)
    )


def _efield_grad_energy_fixed(
    fgrad: Tensor, pos: Tensor, charges: Charges, ihelp: IndexHelper
) -> Tensor:
    """Return scalar field-gradient interaction energy at fixed ``charges``."""
    return (
        ElectricFieldGrad(field_grad=fgrad)
        .get_energy(build_electric_field_grad_cache(pos, fgrad), charges, ihelp)
        .sum(-1)
    )


# Differentiate field / field-gradient interaction energies w.r.t. field (argnums=0).
_GRAD_EFIELD = torch.func.grad(_efield_energy_fixed, argnums=0)
_GRAD_EFGRAD = torch.func.grad(_efield_grad_energy_fixed, argnums=0)


def _solve_fixed_charges(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    fgrad: Tensor | None,
    *,
    attach: bool,
) -> Charges:
    """
    Solve SCF and return converged multipole charges for field shortcuts.

    External electric fields and field gradients enter only through the linear
    field interaction terms (neither ``S`` nor ``H_0`` depends on them). By SCF
    stationarity (Hellmann-Feynman), holding ``charges`` fixed yields exact 1st
    field derivatives without an SCF backward pass, while ``attach=True``
    preserves ``dq*/dF`` for higher-order Wigner response.
    """
    assert sys.integral_setup is not None and sys.h0_setup is not None
    mats = build_integral_matrices(sys.integral_setup, sys.h0_setup, pos, chrg)
    entries = _build_entries(sys, pos, field, fgrad)
    step, _ = _solve_step_from_geom(
        sys, pos, chrg, spin, mats, entries, attach=attach
    )
    return step.charges if attach else stop_gradient_tree(step.charges)


def _exact_dipole(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor,
    fgrad: Tensor | None,
    *,
    attach: bool = True,
) -> Tensor:
    """Return electric dipole ``-dE/dF`` holding converged charges fixed."""
    q_fixed = _solve_fixed_charges(
        sys, pos, chrg, spin, field, fgrad, attach=attach
    )
    return -_GRAD_EFIELD(field, pos, q_fixed, sys.ihelp)


def _exact_grad_fgrad(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    fgrad: Tensor,
    *,
    attach: bool = True,
) -> Tensor:
    """Return field-gradient derivative ``dE/dG`` holding converged charges fixed."""
    q_fixed = _solve_fixed_charges(
        sys, pos, chrg, spin, field, fgrad, attach=attach
    )
    return _GRAD_EFGRAD(fgrad, pos, q_fixed, sys.ihelp)


# Forward-mode Wigner higher-order transforms (default attach=True):
# argnums=1 differentiates w.r.t. positions; argnums=4 w.r.t. field.
_HESS_EL_POS = torch.func.jacfwd(_exact_grad_el_pos, argnums=1)
_JAC_DIP_FIELD_FWD = torch.func.jacfwd(_exact_dipole, argnums=4)
_JAC2_DIP_FIELD_FWD = torch.func.jacfwd(_JAC_DIP_FIELD_FWD, argnums=4)
_JAC_GRAD_EL_FIELD_FWD = torch.func.jacfwd(_exact_grad_el_pos, argnums=4)
_JAC2_GRAD_EL_FIELD_FWD = torch.func.jacfwd(_JAC_GRAD_EL_FIELD_FWD, argnums=4)


def _energy_core(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    fgrad: Tensor | None,
    *,
    include_free_energy: bool = True,
) -> Tensor:
    """Return scalar total energy from pre-validated inputs."""
    res = _singlepoint_core(sys, pos, chrg, spin, field, fgrad, eager=False)
    if not include_free_energy and res.fenergy is not None:
        return (res.energy - res.fenergy).sum(-1)

    return res.energy.sum(-1)


def system_energy(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    include_free_energy: bool = True,
) -> Tensor:
    """
    Calculate the total energy :math:`E` of ``system`` at ``positions``.

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.
    include_free_energy : bool, optional
        Include the electronic free-energy contribution of a finite electronic
        temperature. Defaults to ``True``.

    Returns
    -------
    Tensor
        Total energy (shape: ``()``).
    """
    norm = _validate_inputs(system, positions, chrg, spin, field, field_grad)
    return _energy_core(
        system, positions, *norm, include_free_energy=include_free_energy
    )


_GRAD_E_POS = torch.func.grad(_energy_core, argnums=1)
_HESS_E_POS = torch.func.jacrev(_GRAD_E_POS, argnums=1)
_JAC_E_FIELD = torch.func.jacrev(_energy_core, argnums=4)
_JAC_E_FGRAD = torch.func.jacrev(_energy_core, argnums=5)


def _dipole_core(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor,
    fgrad: Tensor | None,
) -> Tensor:
    return -_JAC_E_FIELD(sys, pos, chrg, spin, field, fgrad)


_JAC_DIP_FIELD = torch.func.jacrev(_dipole_core, argnums=4)
_JAC_DIP_POS = torch.func.jacrev(_dipole_core, argnums=1)
_JAC_POL_POS = torch.func.jacrev(_JAC_DIP_FIELD, argnums=1)
_JAC_POL_FIELD = torch.func.jacrev(_JAC_DIP_FIELD, argnums=4)


def system_forces(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the nuclear forces :math:`f` via ``torch.func``.

    .. math::

        f = -\dfrac{\partial E}{\partial R}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Atomic forces (shape: ``(nat, 3)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad
    )
    if _can_use_fixed_ptilde(system, c, s):
        attach = inputs_track_derivatives((system, positions, ft, fgt))
        return (
            -_exact_grad_pos(system, positions, c, s, ft, fgt, attach=attach)
        ).contiguous()

    return (-_GRAD_E_POS(system, positions, c, s, ft, fgt)).contiguous()


def system_hessian(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    matrix: bool = False,
) -> Tensor:
    r"""
    Calculate the nuclear Hessian :math:`H` via ``torch.func``.

    .. math::

        H = \dfrac{\partial^2 E}{\partial R^2}
          = -\dfrac{\partial f}{\partial R}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.
    matrix : bool, optional
        Reshape the Hessian to a matrix of shape ``(nat*3, nat*3)``. Defaults
        to ``False``.

    Returns
    -------
    Tensor
        Nuclear Hessian (shape: ``(nat, 3, nat, 3)``, or
        ``(nat*3, nat*3)`` with ``matrix=True``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad
    )
    if _fixed_ptilde_available(system, c, s):
        h_el = _HESS_EL_POS(system, positions, c, s, ft, fgt)
        hess = (
            (_HESS_CLS_POS(system, positions, c) + h_el).contiguous()
            if system.classicals
            else h_el.contiguous()
        )
    else:
        hess = _HESS_E_POS(system, positions, c, s, ft, fgt).contiguous()

    if matrix:
        dof = int(positions.shape[-2]) * 3
        return hess.reshape(*positions.shape[:-2], dof, dof)

    return hess


def system_dipole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the electric dipole moment :math:`\mu` via ``torch.func``.

    .. math::

        \mu = -\dfrac{\partial E}{\partial F}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``, which evaluates the derivative at zero field.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Electric dipole moment (shape: ``(3,)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_field=True
    )
    assert ft is not None
    if _can_use_fixed_ptilde(system, c, s):
        attach = inputs_track_derivatives((system, positions, ft, fgt))
        return _exact_dipole(
            system, positions, c, s, ft, fgt, attach=attach
        ).contiguous()

    return _dipole_core(system, positions, c, s, ft, fgt).contiguous()


def system_quadrupole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the traceless electric quadrupole moment :math:`\Theta` via
    ``torch.func``.

    .. math::

        \Theta_{ij} = -3 \, \dfrac{\partial E}{\partial G_{ij}}

    where :math:`G` is the electric field gradient. The result is packed in
    lower-triangular order ``xx, yx, yy, zx, zy, zz``.

    .. note::

        This is the derivative of a rotation-covariant energy. It agrees with
        the analytical quadrupole moment for the diagonal elements, whereas
        the off-diagonal elements of the analytical result double the
        contribution of the point charges and dipoles (following ``tblite``).

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``, which evaluates the derivative at zero field gradient.

    Returns
    -------
    Tensor
        Traceless quadrupole moment (shape: ``(6,)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_fgrad=True
    )
    assert fgt is not None
    if _can_use_fixed_ptilde(system, c, s):
        attach = inputs_track_derivatives((system, positions, ft, fgt))
        deriv = _exact_grad_fgrad(
            system, positions, c, s, ft, fgt, attach=attach
        )
    else:
        deriv = _JAC_E_FGRAD(system, positions, c, s, ft, fgt)

    rows, cols = torch.tril_indices(3, 3, device=deriv.device).unbind()
    return (-3.0 * deriv[..., rows, cols]).contiguous()


def system_polarizability(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the static polarizability tensor :math:`\alpha` via
    ``torch.func``.

    .. math::

        \alpha = \dfrac{\partial \mu}{\partial F}
               = -\dfrac{\partial^2 E}{\partial F^2}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``, which evaluates the derivative at zero field.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Polarizability tensor (shape: ``(3, 3)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_field=True
    )
    assert ft is not None
    if _fixed_ptilde_available(system, c, s):
        return _JAC_DIP_FIELD_FWD(system, positions, c, s, ft, fgt).contiguous()

    return _JAC_DIP_FIELD(system, positions, c, s, ft, fgt).contiguous()


def system_dipole_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the Cartesian dipole derivative :math:`\mu'` via
    ``torch.func``.

    .. math::

        \mu' = \dfrac{\partial \mu}{\partial R}
             = -\dfrac{\partial^2 E}{\partial F \partial R}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``, which evaluates the derivative at zero field.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Cartesian dipole derivative (shape: ``(3, nat, 3)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_field=True
    )
    assert ft is not None
    if _fixed_ptilde_available(system, c, s):
        # Classical terms are field-independent: d(mu)/dR = -d(dE_el/dR)/dF
        # needs only 3 forward field tangents via Wigner (2n+1).
        return (
            (-_JAC_GRAD_EL_FIELD_FWD(system, positions, c, s, ft, fgt))
            .movedim(-1, -3)
            .contiguous()
        )

    return _JAC_DIP_POS(system, positions, c, s, ft, fgt).contiguous()


def system_pol_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the Cartesian polarizability derivative :math:`\chi` via
    ``torch.func``.

    .. math::

        \chi = \alpha'
             = \dfrac{\partial \alpha}{\partial R}
             = -\dfrac{\partial^3 E}{\partial F^2 \partial R}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``, which evaluates the derivative at zero field.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Cartesian polarizability derivative (shape: ``(3, 3, nat, 3)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_field=True
    )
    assert ft is not None
    if _fixed_ptilde_available(system, c, s):
        # d(alpha)/dR = -d^2(dE_el/dR)/dF^2 needs only 3x3 field tangents.
        return (
            (-_JAC2_GRAD_EL_FIELD_FWD(system, positions, c, s, ft, fgt))
            .movedim((-2, -1), (-4, -3))
            .contiguous()
        )

    return _JAC_POL_POS(system, positions, c, s, ft, fgt).contiguous()


def system_hyperpolarizability(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the static first hyperpolarizability tensor :math:`\beta`
    via ``torch.func``.

    .. math::

        \beta = \dfrac{\partial \alpha}{\partial F}
              = \dfrac{\partial^2 \mu}{\partial F^2}
              = -\dfrac{\partial^3 E}{\partial F^3}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``, which evaluates the derivative at zero field.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Hyperpolarizability tensor (shape: ``(3, 3, 3)``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad, default_field=True
    )
    assert ft is not None
    if _fixed_ptilde_available(system, c, s):
        return _JAC2_DIP_FIELD_FWD(
            system, positions, c, s, ft, fgt
        ).contiguous()

    return _JAC_POL_FIELD(system, positions, c, s, ft, fgt).contiguous()


def _grad_energy_pos(
    pos: Tensor,
    *,
    system: System,
    chrg: Tensor,
    spin: Tensor | None,
    field: Tensor | None,
    field_grad: Tensor | None,
) -> Tensor:
    """
    Evaluate nuclear energy gradient ``dE/dR`` at ``pos``.

    Third directional derivatives differentiate this gradient twice, so it
    uses the fixed-``P_tilde`` route whenever available.
    """
    if _fixed_ptilde_available(system, chrg, spin):
        return _exact_grad_pos(system, pos, chrg, spin, field, field_grad)

    return _GRAD_E_POS(system, pos, chrg, spin, field, field_grad)


def _hvp_contraction(
    pos: Tensor,
    *,
    grad_fn: Callable[[Tensor], Tensor],
    d2: Tensor,
    d3: Tensor,
) -> Tensor:
    """Contract Hessian-vector product along ``d2`` with ``d3``."""
    _, hvp = torch.func.jvp(grad_fn, (pos,), (d2,))
    return (hvp * d3).sum()


def system_third_order_directional(
    system: System,
    positions: Tensor,
    v1: Tensor,
    v2: Tensor | None = None,
    v3: Tensor | None = None,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    r"""
    Calculate the third directional derivative of the energy with respect
    to the positions via nested forward-mode products.

    .. math::

        \sum_{ijk} \dfrac{\partial^3 E}{\partial R_i \partial R_j \partial R_k}
        v_{1,i} \, v_{2,j} \, v_{3,k}

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    v1 : Tensor
        First direction (shape: ``(nat, 3)``).
    v2 : Tensor | None, optional
        Second direction (shape: ``(nat, 3)``). Defaults to ``v1``.
    v3 : Tensor | None, optional
        Third direction (shape: ``(nat, 3)``). Defaults to ``v1``.
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Third directional derivative (shape: ``()``).
    """
    c, s, ft, fgt = _validate_inputs(
        system, positions, chrg, spin, field, field_grad
    )
    d2, d3 = (v1 if v2 is None else v2), (v1 if v3 is None else v3)
    grad_fn = partial(
        _grad_energy_pos,
        system=system,
        chrg=c,
        spin=s,
        field=ft,
        field_grad=fgt,
    )
    hvp_fn = partial(_hvp_contraction, grad_fn=grad_fn, d2=d2, d3=d3)
    _, third = torch.func.jvp(hvp_fn, (positions,), (v1,))
    return third


def system_bond_orders(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """
    Calculate the Wiberg bond orders from the SCF density and the overlap.

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.

    Returns
    -------
    Tensor
        Wiberg bond order matrix (shape: ``(nat, nat)``).
    """
    res = system.singlepoint(positions, chrg, spin, field, field_grad)
    if res.overlap is None or res.density is None:
        raise RuntimeError("Bond orders require overlap and density matrices.")

    return get_bond_order(res.overlap, res.density, system.ihelp)


def system_vibration(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """
    Perform vibrational analysis: calculate the nuclear Hessian and
    diagonalize the mass-weighted Hessian to obtain the vibrational
    frequencies and normal modes.

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.
    project_translational : bool, optional
        Project out translational modes. Defaults to ``True``.
    project_rotational : bool, optional
        Project out rotational modes. Defaults to ``True``.

    Returns
    -------
    VibResult
        Vibrational frequencies (shape: ``(nfreqs,)``) and normal modes
        (shape: ``(nat*3, nfreqs)``).
    """
    hess = system_hessian(system, positions, chrg, spin, field, field_grad)
    return vib_analysis(
        system.numbers,
        positions,
        hess,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )


def system_ir(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> IRResult:
    """
    Calculate the frequencies and intensities of the IR spectrum from the
    vibrational analysis and the Cartesian dipole derivative.

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.
    project_translational : bool, optional
        Project out translational modes. Defaults to ``True``.
    project_rotational : bool, optional
        Project out rotational modes. Defaults to ``True``.

    Returns
    -------
    IRResult
        Frequencies (shape: ``(nfreqs,)``) and intensities
        (shape: ``(nfreqs,)``) of the IR spectrum.
    """
    vr = system_vibration(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )
    dmu = system_dipole_deriv(system, positions, chrg, spin, field, field_grad)
    return IRResult(vr.freqs, ir_ints(dmu, vr.modes))


def system_raman(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> RamanResult:
    """
    Calculate the frequencies, static intensities, and depolarization
    ratios of the Raman spectrum from the vibrational analysis and the
    Cartesian polarizability derivative.

    Formula taken from `here <https://doi.org/10.1080/00268970701516412>`__.

    Parameters
    ----------
    system : System
        Setup of the molecule.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    chrg : Tensor | float | int, optional
        Total charge. Defaults to 0.
    spin : Tensor | float | int | None, optional
        Number of unpaired electrons. Defaults to ``None``.
    field : Tensor | None, optional
        External homogeneous electric field (shape: ``(3,)``). Defaults to
        ``None``.
    field_grad : Tensor | None, optional
        External electric field gradient (shape: ``(3, 3)``). Defaults to
        ``None``.
    project_translational : bool, optional
        Project out translational modes. Defaults to ``True``.
    project_rotational : bool, optional
        Project out rotational modes. Defaults to ``True``.

    Returns
    -------
    RamanResult
        Frequencies, intensities, and depolarization ratios (each of shape
        ``(nfreqs,)``) of the Raman spectrum.
    """
    vr = system_vibration(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )
    da = system_pol_deriv(system, positions, chrg, spin, field, field_grad)
    ints, depol = raman_ints_depol(da, vr.modes)
    return RamanResult(vr.freqs, ints, depol)


def _pad_1d(items: list[Tensor], width: int) -> Tensor:
    return torch.stack(
        [
            F.pad(t, (0, width - t.shape[-1])) if t.shape[-1] < width else t
            for t in items
        ]
    )


def _systems_for_batch(systems: Sequence[System], nb: int) -> list[System]:
    if len(systems) == 1:
        return [systems[0]] * nb

    if len(systems) == nb:
        return list(systems)

    raise ValueError(
        f"Expected 1 or {nb} systems for batch of size {nb}, got {len(systems)}."
    )


def batch_vibration_from_hessian(
    systems: Sequence[System],
    positions: Tensor,
    hessian: Tensor,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """Run ``vib_analysis`` for 1D, conformer, or right-padded 2D structures."""
    kw = {
        "project_translational": project_translational,
        "project_rotational": project_rotational,
    }
    if positions.ndim == 2:
        return vib_analysis(systems[0].numbers, positions, hessian, **kw)

    nb, max_nat = int(positions.shape[0]), int(positions.shape[-2])
    vrs = []
    for b, sys_b in enumerate(_systems_for_batch(systems, nb)):
        nat_b = int(sys_b.numbers.shape[0])
        vrs.append(
            vib_analysis(
                sys_b.numbers,
                positions[b, :nat_b],
                hessian[b, :nat_b, :, :nat_b, :],
                **kw,
            )
        )

    mm, md = max(int(v.freqs.shape[-1]) for v in vrs), 3 * max_nat
    modes = torch.stack(
        [
            F.pad(
                v.modes, (0, mm - v.modes.shape[-1], 0, md - v.modes.shape[-2])
            )
            for v in vrs
        ]
    )
    return VibResult(_pad_1d([v.freqs for v in vrs], mm), modes)


def batch_ir_from_tensors(
    systems: Sequence[System], vr: VibResult, dmu: Tensor
) -> IRResult:
    """Compute IR intensities from 1D or batched ``VibResult`` and ``dmu_dr``."""
    if vr.freqs.ndim == 1:
        return IRResult(vr.freqs, ir_ints(dmu, vr.modes))

    nb, mm = int(vr.freqs.shape[0]), int(vr.freqs.shape[-1])
    ints = []
    for b, sys_b in enumerate(_systems_for_batch(systems, nb)):
        nat_b = int(sys_b.numbers.shape[0])
        ints.append(ir_ints(dmu[b, :, :nat_b, :], vr.modes[b, : 3 * nat_b, :]))

    return IRResult(vr.freqs, _pad_1d(ints, mm))


def batch_raman_from_tensors(
    systems: Sequence[System], vr: VibResult, da: Tensor
) -> RamanResult:
    """Compute Raman intensities and depolarization ratios for 1D or 2D batches."""
    if vr.freqs.ndim == 1:
        ints, depol = raman_ints_depol(da, vr.modes)
        return RamanResult(vr.freqs, ints, depol)

    nb, mm = int(vr.freqs.shape[0]), int(vr.freqs.shape[-1])
    ps = []
    for b, sys_b in enumerate(_systems_for_batch(systems, nb)):
        nat_b = int(sys_b.numbers.shape[0])
        ps.append(
            raman_ints_depol(
                da[b, :, :, :nat_b, :], vr.modes[b, : 3 * nat_b, :]
            )
        )

    return RamanResult(
        vr.freqs,
        _pad_1d([p[0] for p in ps], mm),
        _pad_1d([p[1] for p in ps], mm),
    )
