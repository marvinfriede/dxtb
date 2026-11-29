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
Halogen Bond Correction: Class
==============================

This module implements the halogen bond correction class. The
:class:`dxtb.components.Halogen` class is constructed similar to the
:class:`dxtb.components.Repulsion` class.

The numbers-dependent data is gathered once into a :class:`HalogenSetup`
(:func:`setup_halogen`); :func:`halogen_energy` then evaluates the energy
for given positions. Only the rows of the halogen atoms are evaluated, which
makes the cost proportional to the number of halogens times the number of
atoms. All tensors have a fixed shape, i.e., halogen-base pairs and nearest
neighbors are selected with masks instead of index lists.
"""

from __future__ import annotations

from typing import Any

import torch
from tad_mctc.data.radii import ATOMIC_RADII
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import Tensor, override

from dxtb import IndexHelper
from dxtb._src.constants import xtb
from dxtb._src.utils.tensors import unwrap_functorch_tensor

from ..base import Classical

__all__ = [
    "Halogen",
    "HalogenSetup",
    "LABEL_HALOGEN",
    "halogen_energy",
    "setup_halogen",
]


LABEL_HALOGEN = "Halogen"
"""Label for the :class:`.Halogen` component, coinciding with the class name."""


class HalogenSetup(Node):
    """
    Numbers-dependent data of the halogen bond correction.

    It only becomes useful if ``numbers`` remain unchanged and ``positions``
    vary, i.e., during geometry optimization.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    xbond: Tensor = child()
    """Halogen bond strengths of all atoms (shape: ``(..., nat)``)."""

    atomic_radii: Tensor = child()
    """Scaled atomic radii of all atoms (shape: ``(..., nat)``)."""

    damp: Tensor = child()
    """Damping factor in Lennard-Jones like potential."""

    cutoff: Tensor = child()
    """Real space cutoff for halogen bonding interactions."""

    halogen_mask: Tensor = child(keep_dtype=True)
    """Halogen atoms (shape: ``(..., nat)``)."""

    base_mask: Tensor = child(keep_dtype=True)
    """Base atoms (shape: ``(..., nat)``)."""

    halogen_index: Tensor = child(keep_dtype=True)
    """
    Indices of the halogen atoms (shape: ``(..., nhal)``). In a padded batch,
    structures with fewer halogens are filled up with distinct non-halogen
    atoms, which ``halogen_mask`` marks as inactive.
    """


def setup_halogen(
    halogen: Halogen, numbers: Tensor, ihelp: IndexHelper
) -> HalogenSetup:
    """
    Gather the numbers-dependent data for the energy calculation.

    Parameters
    ----------
    halogen : Halogen
        Halogen bond correction.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    ihelp : IndexHelper
        Helper class for indexing.

    Returns
    -------
    HalogenSetup
        Setup for the halogen bond correction.
    """
    halogen_mask = torch.zeros_like(numbers, dtype=torch.bool)
    for atomic_number in halogen.halogens:
        halogen_mask = halogen_mask | (numbers == atomic_number)

    base_mask = torch.zeros_like(numbers, dtype=torch.bool)
    for atomic_number in halogen.bases:
        base_mask = base_mask | (numbers == atomic_number)

    # Sorting puts the halogens first, followed by all other atoms, so the
    # first `nhal` entries are the halogens (and distinct filler atoms).
    nhal = int(halogen_mask.sum(-1).max())
    order = torch.argsort((~halogen_mask).to(torch.int8), dim=-1, stable=True)

    radii = ATOMIC_RADII(device=halogen.device, dtype=halogen.dtype)[numbers]

    return HalogenSetup(
        numbers=numbers,
        xbond=ihelp.spread_uspecies_to_atom(halogen.bond_strength),
        atomic_radii=radii * halogen.rscale,
        damp=halogen.damp.clone(),
        cutoff=halogen.cutoff.clone(),
        halogen_mask=halogen_mask,
        base_mask=base_mask,
        halogen_index=order[..., :nhal],
    )


def halogen_energy(setup: HalogenSetup, positions: Tensor) -> Tensor:
    """
    Calculate the atomwise energy of the halogen bond correction.

    Every halogen atom X interacts with all base atoms J within the cutoff.
    The angle-dependent damping uses the nearest neighbor K of the halogen.

    Parameters
    ----------
    setup : HalogenSetup
        Numbers-dependent data of the halogen bond correction.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Atomwise energy contributions from halogen bonds (shape:
        ``(..., nat)``). The energy of a pair is assigned to the halogen.
    """
    index = setup.halogen_index
    is_halogen = setup.halogen_mask.gather(-1, index)

    # find all halogen-base pairs (rows: halogens, columns: all atoms)
    pair_mask = is_halogen.unsqueeze(-1) & setup.base_mask.unsqueeze(-2)

    # Return if no pairs are present. The zero is built from all inputs, which
    # keeps the shape and the gradients (all zero) for positions and
    # parameters.
    if _has_no_pairs(pair_mask):
        return 0.0 * (
            positions.sum(dim=-1)
            + setup.xbond
            + setup.atomic_radii
            + setup.damp
            + setup.cutoff
        )

    # squared distances from the halogens to all atoms (delta[x, j] points
    # from halogen x to atom j)
    xpos = _gather_positions(positions, index)
    delta = positions.unsqueeze(-3) - xpos.unsqueeze(-2)
    r2 = torch.sum(delta * delta, dim=-1)

    # find nearest neighbor of halogen (skipping padding and atoms at the
    # same position as the halogen, including the halogen itself)
    neighbor_mask = (
        is_halogen.unsqueeze(-1)
        & (setup.numbers != 0).unsqueeze(-2)
        & (r2 > 0.0)
    )
    knear = _gather_positions(positions, _nearest_neighbor(neighbor_mask, r2))

    # Only pairs within the cutoff contribute. Unity distances for all other
    # pairs avoid divisions by zero (and NaN gradients) in masked elements.
    active = pair_mask & (r2 <= setup.cutoff.square())
    d2xj = torch.where(active, r2, torch.ones_like(r2))  # distance hal-acc

    dxk = knear - xpos
    d2xk = torch.sum(dxk * dxk, dim=-1)  # distance hal-neighbor
    d2xk = torch.where(neighbor_mask.any(-1), d2xk, torch.ones_like(d2xk))

    dkj = knear.unsqueeze(-2) - positions.unsqueeze(-3)
    d2kj = torch.sum(dkj * dkj, dim=-1)  # distance acc-neighbor

    rxj = torch.sqrt(d2xj)
    xy = torch.sqrt(d2xk.unsqueeze(-1) * d2xj)

    # Lennard-Jones like potential
    xradii = setup.atomic_radii.gather(-1, index)
    r0xj = xradii.unsqueeze(-1) + setup.atomic_radii.unsqueeze(-2)
    lj6 = torch.pow(r0xj / rxj, 6.0)
    lj12 = torch.pow(lj6, 2.0)
    lj = (lj12 - setup.damp * lj6) / (1.0 + lj12)

    # cosine of angle (base-halogen-neighbor) via rule of cosines
    cosa = (d2xk.unsqueeze(-1) + d2xj - d2kj) / xy

    # angle-dependent damping function
    fdamp = torch.pow(0.5 - 0.25 * cosa, 6.0)

    xbond = setup.xbond.gather(-1, index)
    energies = torch.where(
        active, lj * fdamp * xbond.unsqueeze(-1), torch.zeros_like(lj)
    )

    # assign the energy of every halogen row to its atom
    return torch.zeros_like(setup.xbond).scatter_add(
        -1, index, torch.sum(energies, dim=-1)
    )


def _gather_positions(positions: Tensor, index: Tensor) -> Tensor:
    """
    Select the positions of the given atoms.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    index : Tensor
        Atom indices (shape: ``(..., n)``).

    Returns
    -------
    Tensor
        Cartesian coordinates of the selected atoms (shape: ``(..., n, 3)``).
    """
    return torch.gather(
        positions, -2, index.unsqueeze(-1).expand(*index.shape, 3)
    )


def _nearest_neighbor(neighbor_mask: Tensor, r2: Tensor) -> Tensor:
    """
    Index of the nearest allowed neighbor of every row atom.

    Parameters
    ----------
    neighbor_mask : Tensor
        Allowed neighbors (shape: ``(..., n, nat)``).
    r2 : Tensor
        Squared distances from the row atoms to all atoms (shape:
        ``(..., n, nat)``).

    Returns
    -------
    Tensor
        Index of the nearest neighbor (shape: ``(..., n)``). Rows without
        allowed neighbors get index 0.
    """
    masked_r2 = torch.where(neighbor_mask, r2, torch.full_like(r2, torch.inf))
    return torch.argmin(masked_r2, dim=-1)


def _has_no_pairs(pair_mask: Tensor) -> bool:
    """
    Check if there are no halogen-base pairs at all.

    Under ``vmap``, the whole batch is checked. If the mask cannot be inspected
    (e.g., while compiling), the full evaluation is used.
    """
    mask = unwrap_functorch_tensor(pair_mask, allow_vmap=True)
    return mask is not None and not bool(mask.any())


class Halogen(Classical):
    """
    Representation of the halogen bond correction.
    """

    halogens: tuple[int, ...] = context(default=(17, 35, 53, 85))
    """Atomic numbers of halogen atoms considered in correction."""

    bases: tuple[int, ...] = context(default=(7, 8, 15, 16))
    """Atomic numbers of base atoms considered in correction."""

    damp: Tensor = child()
    """Damping factor in Lennard-Jones like potential."""

    rscale: Tensor = child()
    """Scaling factor for atomic radii."""

    bond_strength: Tensor = child()
    """Halogen bond strengths for unique species."""

    cutoff: Tensor = child(default=xtb.DEFAULT_XB_CUTOFF)
    """
    Real space cutoff for halogen bonding interactions.

    :default: :data:`xtb.DEFAULT_XB_CUTOFF`
    """

    def _normalize(self) -> dict[str, Any]:
        updates = super()._normalize()
        if not isinstance(self.cutoff, Tensor):
            updates["cutoff"] = torch.tensor(
                self.cutoff, device=self.damp.device, dtype=self.damp.dtype
            )
        return updates

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **_: Any
    ) -> HalogenSetup:
        """
        Store variables for energy calculation.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Helper class for indexing.

        Returns
        -------
        HalogenSetup
            Setup for the halogen bond correction.
        """
        if ihelp is None:
            raise ValueError(
                "IndexHelper is required for halogen bond correction."
            )
        return setup_halogen(self, numbers, ihelp)

    @override
    def get_energy(
        self, positions: Tensor, cache: HalogenSetup, **_: Any
    ) -> Tensor:
        """
        Calculate the halogen bonding energy.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : HalogenSetup
            Setup for the halogen bond correction.

        Returns
        -------
        Tensor
             Atomwise energy contributions from halogen bonds.
        """
        if not isinstance(cache, HalogenSetup):
            raise TypeError(
                f"Cache in {self.label} is not of type 'HalogenSetup'."
            )
        return halogen_energy(cache, positions)
