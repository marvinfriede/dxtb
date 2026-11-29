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
"""
Implementation: Overlap and Multipoles (PyTorch)
================================================

Overlap, dipole and quadrupole integrals built from the interchangeable
``compute_1d`` kernels (see
:mod:`dxtb._src.integral.driver.pytorch.impls.kernels`). The overlap is the
zeroth moment of the same pipeline.

The pipeline groups all shell pairs into at most six canonical ``lb >= lk``
angular-momentum buckets, evaluates every shell pair once in a single fused
pass, and mirrors it into the other triangle about a common origin before
shifting internal xTB moments to the ket atom.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch

from dxtb._src.constants import labels
from dxtb._src.typing import Tensor
from dxtb._src.utils import wrap_gather
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor

from .impls import pairs as pair_builder
from .impls.kernels import get_kernel
from .impls.pairs import AngularGroupPlan, PairPlan, assemble_matrix
from .impls.pipeline import (
    DIPOLE_COMPONENTS,
    OVERLAP_COMPONENTS,
    QUADRUPOLE_COMPONENTS,
    QUADRUPOLE_LOWER_COMPONENTS,
    Kernel1D,
)
from .setup import (
    GroupPrimitives,
    PytorchIntegralSetup,
    _build_group_primitives,
)

__all__ = [
    "build_overlap",
    "build_dipole",
    "build_quadrupole",
    "contract_pytorch_grad_and_hessian",
    "contract_pytorch_gradients",
    "contract_pytorch_hessian",
    "evaluate_moments",
    "evaluate_pytorch_moments_with_derivatives",
]

# Cartesian axes (a, b) of the six lower-triangle quadrupole components
# (x = 0, y = 1, z = 2), in the order of QUADRUPOLE_LOWER_COMPONENTS.
#              xx yx yy zx zy zz
_AXIS_A = [0, 1, 1, 2, 2, 2]
_AXIS_B = [0, 0, 1, 0, 1, 2]

_OVERLAP_DIPOLE_COMPONENTS = OVERLAP_COMPONENTS + DIPOLE_COMPONENTS
_ALL_10_COMPONENTS = (
    OVERLAP_COMPONENTS + DIPOLE_COMPONENTS + QUADRUPOLE_LOWER_COMPONENTS
)

_COMP_SLICES: dict[tuple[tuple[int, int, int], ...], slice] = {
    OVERLAP_COMPONENTS: slice(0, 1),
    DIPOLE_COMPONENTS: slice(1, 4),
    QUADRUPOLE_LOWER_COMPONENTS: slice(4, 10),
    _OVERLAP_DIPOLE_COMPONENTS: slice(0, 4),
    _ALL_10_COMPONENTS: slice(0, 10),
}


def _select_comp_axes(
    plan: PairPlan,
    unique: tuple[tuple[int, int, int], ...],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(ex_idx, ey_idx, ez_idx)`` from ``plan.comp_axes``."""
    slc = _COMP_SLICES.get(unique)
    if slc is not None and plan.comp_axes is not None:
        sub = plan.comp_axes[:, slc]
        return sub[0], sub[1], sub[2]
    return (
        torch.tensor([c[0] for c in unique], dtype=torch.long, device=device),
        torch.tensor([c[1] for c in unique], dtype=torch.long, device=device),
        torch.tensor([c[2] for c in unique], dtype=torch.long, device=device),
    )


def _resolve_group_primitives(
    setup: PytorchIntegralSetup, kernel: Kernel1D
) -> tuple[GroupPrimitives, ...]:
    """Return precomputed group primitives or build them when omitted."""
    if setup.groups:
        return setup.groups
    return _build_group_primitives(
        kernel, setup.pair_plan, setup.alphas, setup.coeffs
    )


def _evaluate_grouped_moments(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    components: tuple[tuple[int, int, int], ...],
) -> Tensor:
    """Build origin-centered moment matrices in one fused angular-group pass."""
    plan = pair_builder._resolve_plan(None, positions.device, setup.pair_plan)
    kernel = get_kernel(setup.algorithm)
    if not plan.groups:
        return assemble_matrix(
            kernel,
            None,
            setup.alphas,
            setup.coeffs,
            positions,
            components,
            plan=plan,
        )

    prim_groups = _resolve_group_primitives(setup, kernel)
    unique = tuple(dict.fromkeys(components))
    nuniq = len(unique)
    emax = max(max(comp) for comp in unique)
    nao = plan.nao
    dev, dt = positions.device, positions.dtype
    ex_idx, ey_idx, ez_idx = _select_comp_axes(plan, unique, dev)

    all_idx: list[Tensor] = []
    all_val: list[Tensor] = []
    for grp, pg in zip(plan.groups, prim_groups):
        pos_a = positions.index_select(0, grp.atom_b)
        vec = positions.index_select(0, grp.atom_k) - pos_a
        r2 = (vec * vec).sum(-1)
        sij = torch.exp(-pg.mu * r2[:, None, None]) * pg.pref

        if emax == 0 and grp.lb == 0 and grp.lk == 0:
            blocks = sij.sum((-2, -1))[:, None, None, None]
            if nuniq > 1:
                blocks = blocks.expand(-1, nuniq, -1, -1)
        else:
            v4 = vec[:, :, None, None]
            rpi = v4 * pg.aj_oij
            rpj = v4 * pg.ai_oij
            rpc = None if emax == 0 else (rpi + pos_a[:, :, None, None])
            e0 = kernel(grp.lb, grp.lk, emax, pg.xij, rpi, rpj, rpc=rpc)
            by_ax = e0.unbind(-3)
            tx = by_ax[0][grp.ix, grp.jx]
            ty = by_ax[1][grp.iy, grp.jy]
            tz = by_ax[2][grp.iz, grp.jz]

            prods = (
                tx[:, :, ex_idx] * ty[:, :, ey_idx] * tz[:, :, ez_idx]
            ).movedim(2, 0)
            sph = (prods * sij).sum((-2, -1)).permute(3, 0, 1, 2)
            if grp.itrafo is not None:
                sph = grp.itrafo.to(dtype=dt) @ sph
            if grp.jtrafo_t is not None:
                sph = sph @ grp.jtrafo_t.to(dtype=dt)
            blocks = sph

        blocks = blocks * grp.weight.to(dtype=dt)
        all_idx.append(grp.idx_flat)
        all_val.append(blocks.permute(1, 0, 2, 3).reshape(nuniq, -1))

    flat = positions.new_zeros((nuniq, nao * nao))
    if all_idx:
        flat = flat.index_copy(1, torch.cat(all_idx), torch.cat(all_val, dim=1))
    tri = flat.reshape(nuniq, nao, nao)
    raw = tri + tri.transpose(-1, -2)

    if nuniq == len(components):
        return raw
    return raw[[unique.index(comp) for comp in components]]


def build_overlap(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """Build the normalized overlap matrix of shape ``(nao, nao)``."""
    return _evaluate_grouped_moments(setup, positions, OVERLAP_COMPONENTS)[0]


def build_dipole(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """Build the origin-centered dipole matrix of shape ``(3, nao, nao)``."""
    return _evaluate_grouped_moments(setup, positions, DIPOLE_COMPONENTS)


def build_quadrupole(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """Build the origin-centered quadrupole matrix of shape ``(9, nao, nao)``."""
    return _evaluate_grouped_moments(setup, positions, QUADRUPOLE_COMPONENTS)


def _shift_dipole_to_ket(
    dipole: Tensor, overlap: Tensor, ket_positions: Tensor
) -> Tensor:
    r"""
    Shift the dipole integral from the common origin to the ket atom.

    With the ket atom at :math:`R_j`, the shifted operator is
    :math:`r_a - R_{a,j}`:

    .. math::

        D_{a,ij} = \langle i | r_a - R_{a,j} | j \rangle
                 = D^0_{a,ij} - R_{a,j} S_{ij}

    Parameters
    ----------
    dipole : Tensor
        Dipole integral :math:`D^0` about the common origin, shape
        ``(..., 3, nao, nao)``.
    overlap : Tensor
        Overlap integral :math:`S`, shape ``(..., nao, nao)``.
    ket_positions : Tensor
        Position of the atom of each orbital, shape ``(..., nao, 3)``.

    Returns
    -------
    Tensor
        Ket-centered dipole integral, shape ``(..., 3, nao, nao)``.
    """
    # R_{a,j} S_ij for every axis a -> D_a = D^0_a - R_{a,j} S_ij
    shift = ket_positions.transpose(-1, -2).unsqueeze(-2) * overlap.unsqueeze(
        -3
    )
    return dipole - shift


def _shift_quadrupole_to_ket(
    quadrupole: Tensor,
    dipole: Tensor,
    overlap: Tensor,
    ket_positions: Tensor,
) -> Tensor:
    r"""
    Shift the six-component quadrupole integral from the common origin to the
    ket atom.

    Expanding the shifted operator gives, for every component :math:`ab`,

    .. math::

        \begin{align}
            Q_{ab,ij} &= \langle i | (r_a - R_{a,j})(r_b - R_{b,j}) | j \rangle \\
            &= Q^0_{ab,ij} - R_{b,j} D^0_{a,ij} - R_{a,j} D^0_{b,ij}
               + R_{a,j} R_{b,j} S_{ij}
        \end{align}

    Parameters
    ----------
    quadrupole : Tensor
        Quadrupole integral :math:`Q^0` about the common origin, shape
        ``(..., 6, nao, nao)``, in the order xx, yx, yy, zx, zy, zz.
    dipole : Tensor
        Dipole integral :math:`D^0` about the *same* common origin (not the
        ket-centered one), shape ``(..., 3, nao, nao)``.
    overlap : Tensor
        Overlap integral :math:`S`, shape ``(..., nao, nao)``.
    ket_positions : Tensor
        Position of the atom of each orbital, shape ``(..., nao, 3)``.

    Returns
    -------
    Tensor
        Ket-centered quadrupole integral, shape ``(..., 6, nao, nao)``.
    """
    # Ket-atom coordinates R_{a,j} and R_{b,j} for each of the 6 components
    r_a = ket_positions[..., _AXIS_A].transpose(-1, -2).unsqueeze(-2)
    r_b = ket_positions[..., _AXIS_B].transpose(-1, -2).unsqueeze(-2)
    rb_da = r_b * dipole[..., _AXIS_A, :, :]  # R_{b,j} D^0_{a,ij}
    ra_db = r_a * dipole[..., _AXIS_B, :, :]  # R_{a,j} D^0_{b,ij}
    ra_rb_s = (r_a * r_b) * overlap.unsqueeze(-3)  # R_{a,j} R_{b,j} S_ij
    # Q_ab = Q^0_ab - R_b D^0_a - R_a D^0_b + R_a R_b S
    return quadrupole - rb_da - ra_db + ra_rb_s


def evaluate_moments(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """
    Evaluate the normalized overlap and the ket-centered dipole and
    quadrupole (not yet traceless, see
    :func:`~dxtb._src.integral.evaluation.evaluate_integrals`).
    """
    # The overlap and the ket-centered moments do not depend on where the
    # molecule sits. The raw moments about the common origin, however, grow
    # with the distance to that origin, and the shift to the ket atom then
    # subtracts large, nearly equal terms (in single precision, the
    # quadrupole loses about 1e-2 for a molecule 100 Bohr from the origin).
    # Using the centroid as the common origin keeps these terms small.
    positions = positions - positions.mean(dim=-2, keepdim=True)
    if intlevel >= labels.INTLEVEL_QUADRUPOLE:
        comps = _ALL_10_COMPONENTS
    elif intlevel >= labels.INTLEVEL_DIPOLE:
        comps = _OVERLAP_DIPOLE_COMPONENTS
    else:
        comps = OVERLAP_COMPONENTS

    raw = _evaluate_grouped_moments(setup, positions, comps)
    overlap = raw[0]
    if intlevel < labels.INTLEVEL_DIPOLE:
        return overlap, None, None

    ket_positions = wrap_gather(
        positions, -2, setup.pair_plan.orbitals_to_atom, extra=True
    )
    raw_dipole = raw[1:4]
    dipole = _shift_dipole_to_ket(raw_dipole, overlap, ket_positions)
    if intlevel < labels.INTLEVEL_QUADRUPOLE:
        return overlap, dipole, None

    raw_quadrupole = raw[4:10]
    quadrupole = _shift_quadrupole_to_ket(
        raw_quadrupole, raw_dipole, overlap, ket_positions
    )
    return overlap, dipole, quadrupole


def _unwrap_detached(tensor: Tensor) -> Tensor:
    """Return a plain detached tensor stripped of functorch AD wrappers."""
    raw = unwrap_functorch_tensor(tensor, allow_vmap=False)
    return (tensor if raw is None else raw).detach()


def _inter_pair_ket_moments(
    plan: PairPlan,
    grp: AngularGroupPlan,
    pg: GroupPrimitives,
    kernel: Kernel1D,
    vec: Tensor,
    emax: int,
    comps: tuple[tuple[int, int, int], ...],
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    r"""
    Evaluate ket-B and ket-A pair blocks solely from ``vec = R_B - R_A``.

    Translation invariance:
    - Same-atom shell pairs (``A == B``, ``vec == 0``) have constant
      ket-centered moments and zero nuclear derivatives, so only inter-atomic
      pairs ``grp.inter_sel`` are evaluated here.
    - Setting ``rpc = rpj = P - R_B`` places the multipole origin directly on
      ket center ``B``, making ``M^{(B)}_{12}(vec) = <mu_A | (r - R_B)^e | nu_B>``
      a function of the 3-vector ``vec = R_B - R_A`` alone.
    - Because ``r - R_A = (r - R_B) + vec``, the ket-A moments needed for the
      transposed AO block ``(2, 1) = (nu_B, mu_A)`` follow algebraically from
      ``M^{(B)}_{12}`` without a second 1D recurrence:
      ``D^{(A)} = D^{(B)} + vec * S`` and
      ``Q^{(A)}_{ab} = Q^{(B)}_{ab} + v_b D^{(B)}_a + v_a D^{(B)}_b + v_a v_b S``.
    """
    sel = grp.inter_sel
    mu = pg.mu.index_select(0, sel).detach()
    pref = pg.pref.index_select(0, sel).detach()
    r2 = (vec * vec).sum(-1)
    sij = torch.exp(-mu * r2[:, None, None]) * pref

    if emax == 0 and grp.lb == 0 and grp.lk == 0:
        return sij.sum((-2, -1))[:, None, None], None, None, None, None

    ex_idx, ey_idx, ez_idx = _select_comp_axes(plan, comps, vec.device)
    xij = pg.xij.index_select(0, sel).detach()
    aj_oij = pg.aj_oij.index_select(0, sel).detach()
    ai_oij = pg.ai_oij.index_select(0, sel).detach()

    v4 = vec[:, :, None, None]
    rpi = v4 * aj_oij
    rpj = v4 * ai_oij
    e0 = kernel(
        grp.lb, grp.lk, emax, xij, rpi, rpj, rpc=(None if emax == 0 else rpj)
    )
    by_ax = e0.unbind(-3)
    tx = by_ax[0][grp.ix, grp.jx]
    ty = by_ax[1][grp.iy, grp.jy]
    tz = by_ax[2][grp.iz, grp.jz]
    prods = (tx[:, :, ex_idx] * ty[:, :, ey_idx] * tz[:, :, ez_idx]).movedim(
        2, 0
    )
    sph = (prods * sij).sum((-2, -1)).permute(3, 0, 1, 2)
    dt = vec.dtype
    if grp.itrafo is not None:
        sph = grp.itrafo.detach().to(dtype=dt) @ sph
    if grp.jtrafo_t is not None:
        sph = sph @ grp.jtrafo_t.detach().to(dtype=dt)

    s_b = sph[:, 0]
    if emax < 1:
        return s_b, None, None, None, None

    d_b = sph[:, 1:4]
    d_a = d_b + vec[:, :, None, None] * s_b[:, None, :, :]
    if emax < 2:
        return s_b, d_b, d_a, None, None

    q_b = sph[:, 4:10]
    va = vec[:, _AXIS_A, None, None]
    vb = vec[:, _AXIS_B, None, None]
    da = d_b[:, _AXIS_A]
    db = d_b[:, _AXIS_B]
    q_a = q_b + vb * da + va * db + va * vb * s_b[:, None, :, :]
    return s_b, d_b, d_a, q_b, q_a


def _pytorch_pair_grad_and_hess(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None,
    w_quad_raw: Tensor | None,
    *,
    with_hessian: bool,
) -> tuple[Tensor, Tensor | None]:
    """Contract AO weights into nuclear gradient and optional Hessian via ``vec``.

    Because all inter-atomic pair contributions decouple across ``vec = R_B - R_A``,
    one reverse pass wrt ``vec`` gives ``g_v = dE_pair/dvec`` (scattered as
    ``+g_v`` to ``B`` and ``-g_v`` to ``A``), and three column reverse passes
    give ``H_v = d^2E_pair/dvec^2`` (scattered as ``+H_v`` to ``(A, A)`` and
    ``(B, B)``, ``-H_v`` to ``(A, B)``, and ``-H_v^T`` to ``(B, A)``) instead of
    ``3 * nat`` full-molecule passes.
    """
    pos = _unwrap_detached(positions)
    ws_d = _unwrap_detached(w_ovlp)
    wd_d = None if w_dip is None else _unwrap_detached(w_dip)
    wq_d = None if w_quad_raw is None else _unwrap_detached(w_quad_raw)

    nat = pos.shape[0]
    emax = (
        2
        if intlevel >= labels.INTLEVEL_QUADRUPOLE
        else (1 if intlevel >= labels.INTLEVEL_DIPOLE else 0)
    )
    comps = (
        _ALL_10_COMPONENTS
        if emax == 2
        else (_OVERLAP_DIPOLE_COMPONENTS if emax == 1 else OVERLAP_COMPONENTS)
    )
    kernel = get_kernel(setup.algorithm)
    prim_groups = _resolve_group_primitives(setup, kernel)

    grad_pos = pos.new_zeros((nat, 3))
    flat_h = pos.new_zeros((nat * nat, 3, 3)) if with_hessian else None

    with disable_functorch(), torch.enable_grad():
        for grp, pg in zip(setup.pair_plan.groups, prim_groups):
            if grp.inter_sel.numel() == 0:
                continue
            vec0 = (
                (
                    pos.index_select(0, grp.inter_atom_k)
                    - pos.index_select(0, grp.inter_atom_b)
                )
                .detach()
                .requires_grad_(True)
            )
            rows, cols = grp.inter_rows, grp.inter_cols
            ws_12 = ws_d[rows, cols] + ws_d.mT[rows, cols]

            s_b, d_b, d_a, q_b, q_a = _inter_pair_ket_moments(
                setup.pair_plan, grp, pg, kernel, vec0, emax, comps
            )
            tot = (ws_12 * s_b).sum()
            if (
                emax >= 1
                and wd_d is not None
                and d_b is not None
                and d_a is not None
            ):
                wd_1 = wd_d[:, rows, cols].permute(1, 0, 2, 3)
                wd_2 = wd_d.mT[:, rows, cols].permute(1, 0, 2, 3)
                tot = tot + (wd_1 * d_b + wd_2 * d_a).sum()
            if (
                emax >= 2
                and wq_d is not None
                and q_b is not None
                and q_a is not None
            ):
                wq_1 = wq_d[:, rows, cols].permute(1, 0, 2, 3)
                wq_2 = wq_d.mT[:, rows, cols].permute(1, 0, 2, 3)
                tot = tot + (wq_1 * q_b + wq_2 * q_a).sum()

            (gv_t,) = torch.autograd.grad(tot, vec0, create_graph=with_hessian)
            gv_d = gv_t.detach()
            grad_pos.index_add_(0, grp.inter_atom_k, gv_d)
            grad_pos.index_add_(0, grp.inter_atom_b, -gv_d)

            if with_hessian and flat_h is not None:
                h_cols = [
                    torch.autograd.grad(
                        gv_t[:, k].sum(), vec0, retain_graph=(k < 2)
                    )[0]
                    for k in range(3)
                ]
                h_pair = torch.stack(h_cols, dim=-1).detach()
                ab, ak = grp.inter_atom_b, grp.inter_atom_k
                flat_h.index_add_(0, ab * nat + ab, h_pair)
                flat_h.index_add_(0, ak * nat + ak, h_pair)
                flat_h.index_add_(0, ab * nat + ak, -h_pair)
                flat_h.index_add_(0, ak * nat + ab, -h_pair.mT)

    hess = (
        None
        if flat_h is None
        else flat_h.view(nat, nat, 3, 3).permute(0, 2, 1, 3).contiguous()
    )
    return grad_pos, hess


def _eval_inter_moments_vec(
    vec: Tensor,
    *,
    pair_plan: PairPlan,
    grp: AngularGroupPlan,
    pg: GroupPrimitives,
    kernel: Kernel1D,
    emax: int,
    comps: tuple[Any, ...],
) -> tuple[Tensor, ...]:
    """Evaluate active inter-atom moment blocks along pair vector ``vec``."""
    s_b, d_b, d_a, q_b, q_a = _inter_pair_ket_moments(
        pair_plan, grp, pg, kernel, vec, emax, comps
    )
    if emax == 0:
        return (s_b,)
    assert d_b is not None and d_a is not None
    if emax == 1:
        return (s_b, d_b, d_a)
    assert q_b is not None and q_a is not None
    return (s_b, d_b, d_a, q_b, q_a)


def evaluate_pytorch_moments_with_derivatives(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor | None,
    Tensor | None,
]:
    """Evaluate raw PyTorch moments and 1st nuclear derivatives via 3 tangents."""
    raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
    pos = (positions if raw_pos is None else raw_pos).detach()
    dev, dt = pos.device, pos.dtype
    nat = pos.shape[0]
    nao = setup.pair_plan.nao

    with disable_functorch(), torch.no_grad():
        ovlp, dip, quad_raw = evaluate_moments(setup, pos, intlevel)

    emax = (
        2
        if intlevel >= labels.INTLEVEL_QUADRUPOLE
        else (1 if intlevel >= labels.INTLEVEL_DIPOLE else 0)
    )
    comps = (
        _ALL_10_COMPONENTS
        if emax == 2
        else (_OVERLAP_DIPOLE_COMPONENTS if emax == 1 else OVERLAP_COMPONENTS)
    )
    kernel = get_kernel(setup.algorithm)
    prim_groups = _resolve_group_primitives(setup, kernel)

    ds_flat = pos.new_zeros((nao * nao * nat * 3,))
    dd_flat = pos.new_zeros((3, nao * nao * nat * 3)) if emax >= 1 else None
    dq_flat = pos.new_zeros((6, nao * nao * nat * 3)) if emax >= 2 else None
    eye3 = torch.eye(3, dtype=dt, device=dev)

    with disable_functorch(), torch.enable_grad():
        for grp, pg in zip(setup.pair_plan.groups, prim_groups):
            npairs = grp.inter_sel.numel()
            if npairs == 0:
                continue
            vec0 = (
                pos.index_select(0, grp.inter_atom_k)
                - pos.index_select(0, grp.inter_atom_b)
            ).detach()
            rows, cols = grp.inter_rows, grp.inter_cols
            ab_b = grp.inter_atom_b[:, None, None]
            ak_b = grp.inter_atom_k[:, None, None]
            rc_12 = (rows * nao + cols) * (nat * 3)
            rc_21 = (cols.mT * nao + rows.mT) * (nat * 3)

            vec_fn = partial(
                _eval_inter_moments_vec,
                pair_plan=setup.pair_plan,
                grp=grp,
                pg=pg,
                kernel=kernel,
                emax=emax,
                comps=comps,
            )
            for axis in range(3):
                tangent = eye3[axis].expand(npairs, 3)
                _, jvp_out = torch.func.jvp(vec_fn, (vec0,), (tangent,))
                idx_b_12 = (rc_12 + ab_b * 3 + axis).reshape(-1)
                idx_k_12 = (rc_12 + ak_b * 3 + axis).reshape(-1)
                idx_b_21 = (rc_21 + ab_b.mT * 3 + axis).reshape(-1)
                idx_k_21 = (rc_21 + ak_b.mT * 3 + axis).reshape(-1)

                dv_s = jvp_out[0]
                ds_flat.index_add_(0, idx_b_12, -dv_s.reshape(-1))
                ds_flat.index_add_(0, idx_k_12, dv_s.reshape(-1))
                ds_flat.index_add_(0, idx_b_21, -dv_s.mT.reshape(-1))
                ds_flat.index_add_(0, idx_k_21, dv_s.mT.reshape(-1))

                if emax >= 1 and dd_flat is not None:
                    dv_db = jvp_out[1].permute(1, 0, 2, 3).reshape(3, -1)
                    dv_da = (
                        jvp_out[2]
                        .transpose(-1, -2)
                        .permute(1, 0, 2, 3)
                        .reshape(3, -1)
                    )
                    dd_flat.index_add_(1, idx_b_12, -dv_db)
                    dd_flat.index_add_(1, idx_k_12, dv_db)
                    dd_flat.index_add_(1, idx_b_21, -dv_da)
                    dd_flat.index_add_(1, idx_k_21, dv_da)

                if emax >= 2 and dq_flat is not None:
                    dv_qb = jvp_out[3].permute(1, 0, 2, 3).reshape(6, -1)
                    dv_qa = (
                        jvp_out[4]
                        .transpose(-1, -2)
                        .permute(1, 0, 2, 3)
                        .reshape(6, -1)
                    )
                    dq_flat.index_add_(1, idx_b_12, -dv_qb)
                    dq_flat.index_add_(1, idx_k_12, dv_qb)
                    dq_flat.index_add_(1, idx_b_21, -dv_qa)
                    dq_flat.index_add_(1, idx_k_21, dv_qa)

    ds = ds_flat.view(nao, nao, nat * 3)
    dd = None if dd_flat is None else dd_flat.view(3, nao, nao, nat * 3)
    dq_raw = None if dq_flat is None else dq_flat.view(6, nao, nao, nat * 3)
    return ovlp, dip, quad_raw, ds, dd, dq_raw


def contract_pytorch_gradients(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad_raw: Tensor | None = None,
) -> Tensor:
    """Contract AO weights into PyTorch nuclear integral gradients."""
    if (
        w_ovlp.ndim == 2
        and unwrap_functorch_tensor(w_ovlp, allow_vmap=False) is not None
        and (
            w_dip is None
            or unwrap_functorch_tensor(w_dip, allow_vmap=False) is not None
        )
        and (
            w_quad_raw is None
            or unwrap_functorch_tensor(w_quad_raw, allow_vmap=False) is not None
        )
    ):
        grad_pos, _ = _pytorch_pair_grad_and_hess(
            setup,
            positions,
            intlevel,
            w_ovlp,
            w_dip,
            w_quad_raw,
            with_hessian=False,
        )
        return grad_pos

    _, _, _, ds, dd, dq_raw = evaluate_pytorch_moments_with_derivatives(
        setup, positions, intlevel
    )
    nat = positions.shape[-2]
    nao = setup.pair_plan.nao
    dof = nat * 3
    grad = w_ovlp.reshape(*w_ovlp.shape[:-2], -1) @ ds.reshape(nao * nao, dof)
    if dd is not None and w_dip is not None:
        grad = grad + (
            w_dip.reshape(*w_dip.shape[:-3], -1)
            @ dd.reshape(3 * nao * nao, dof)
        )
    if dq_raw is not None and w_quad_raw is not None:
        grad = grad + (
            w_quad_raw.reshape(*w_quad_raw.shape[:-3], -1)
            @ dq_raw.reshape(6 * nao * nao, dof)
        )
    return grad.reshape(*w_ovlp.shape[:-2], nat, 3)


def contract_pytorch_grad_and_hessian(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad_raw: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Contract AO weights into PyTorch nuclear gradient and Hessian together."""
    grad_pos, hess = _pytorch_pair_grad_and_hess(
        setup,
        positions,
        intlevel,
        w_ovlp,
        w_dip,
        w_quad_raw,
        with_hessian=True,
    )
    assert hess is not None
    return grad_pos, hess


def contract_pytorch_hessian(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad_raw: Tensor | None = None,
) -> Tensor:
    """Contract AO weights into PyTorch nuclear integral Hessian via 3 passes."""
    _, hess = contract_pytorch_grad_and_hessian(
        setup, positions, intlevel, w_ovlp, w_dip, w_quad_raw
    )
    return hess
