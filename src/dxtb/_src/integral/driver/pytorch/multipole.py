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

import torch

from dxtb._src.constants import labels
from dxtb._src.typing import Tensor
from dxtb._src.utils import wrap_gather

from .impls import pairs as pair_builder
from .impls.kernels import get_kernel
from .impls.pairs import PairPlan, assemble_matrix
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
    "evaluate_moments",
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
