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
r"""
Repulsion: Class
================

This module implements the classical repulsion energy term,

.. math::

    E_\text{rep} = \frac{1}{2} \sum_{A \neq B}
    \frac{Z_A^\text{eff} Z_B^\text{eff}}{R_{AB}}
    \exp\left(-\sqrt{\alpha_A \alpha_B} R_{AB}^{k_f}\right) ,

with the atomic numbers and parameters gathered once into a
:class:`RepulsionSetup` (:func:`setup_repulsion`).
:func:`repulsion_energy` then evaluates the energy for given positions using
ordinary PyTorch operations, so all derivatives use one path.

Example
-------

.. code-block:: python

    import torch
    from dxtb import GFN1_XTB, IndexHelper
    from dxtb.components.repulsion import new_repulsion

    numbers = torch.tensor([14, 1, 1, 1, 1])
    positions = torch.tensor([
        [0.00000000000000, 0.00000000000000, 0.00000000000000],
        [1.61768389755830, 1.61768389755830, -1.61768389755830],
        [-1.61768389755830, -1.61768389755830, -1.61768389755830],
        [1.61768389755830, -1.61768389755830, 1.61768389755830],
        [-1.61768389755830, 1.61768389755830, 1.61768389755830],
    ])

    rep = new_repulsion(torch.unique(numbers), GFN1_XTB)
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)

    cache = rep.get_cache(numbers, ihelp)
    energy = rep.get_energy(positions, cache)

    print(energy.sum(-1))  # Output: tensor(0.0303)
"""

from __future__ import annotations

from typing import Any

import torch
from tad_mctc import storch
from tad_mctc.batch import real_pairs
from tad_mctc.tree import Node, child

from dxtb import IndexHelper
from dxtb._src.constants import xtb
from dxtb._src.typing import Tensor, override

from ..base import Classical

__all__ = [
    "LABEL_REPULSION",
    "Repulsion",
    "RepulsionSetup",
    "repulsion_energy",
    "setup_repulsion",
]


LABEL_REPULSION = "Repulsion"
"""Label for the :class:`.Repulsion` component, coinciding with the class name."""


class RepulsionSetup(Node):
    """
    Numbers-dependent data of the classical repulsion.

    It only becomes useful if ``numbers`` remain unchanged and ``positions``
    vary, i.e., during geometry optimization.
    """

    arep: Tensor = child()
    """
    Pair screening parameters :math:`\\sqrt{\\alpha_A \\alpha_B}` (shape:
    ``(..., nat, nat)``).
    """

    zeff: Tensor = child()
    """
    Products of the effective nuclear charges (shape: ``(..., nat, nat)``).
    """

    kexp: Tensor = child()
    """
    Scaling of the interatomic distance in the exponential damping function
    of the repulsion energy (shape: ``(..., nat, nat)``).
    """

    mask: Tensor = child(keep_dtype=True)
    """Mask for real atom pairs, excluding padding and the diagonal."""

    cutoff: Tensor = child()
    """Real space cutoff for repulsion interactions."""


def setup_repulsion(
    numbers: Tensor,
    ihelp: IndexHelper,
    arep: Tensor,
    zeff: Tensor,
    kexp: Tensor,
    cutoff: Tensor,
    *,
    klight: Tensor | None = None,
    en: Tensor | None = None,
    enscale: Tensor | None = None,
) -> RepulsionSetup:
    """
    Gather the numbers-dependent pair parameters for the energy calculation.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    ihelp : IndexHelper
        Helper class for indexing.
    arep : Tensor
        Atom-specific screening parameters for unique species.
    zeff : Tensor
        Effective nuclear charges for unique species.
    kexp : Tensor
        Scaling of the interatomic distance in the exponential damping
        function of the repulsion energy.
    cutoff : Tensor
        Real space cutoff for repulsion interactions.
    klight : Tensor | None, optional
        Distance scaling for pairs of light elements, i.e., H and He (only
        GFN2).
    en : Tensor | None, optional
        Electronegativities for unique species (only with ``enscale``).
    enscale : Tensor | None, optional
        Electronegativity-difference scaling of the screening parameters.

    Returns
    -------
    RepulsionSetup
        Setup for the classical repulsion.
    """
    # spread
    atom_arep = ihelp.spread_uspecies_to_atom(arep)
    atom_zeff = ihelp.spread_uspecies_to_atom(zeff)
    atom_kexp = ihelp.spread_uspecies_to_atom(
        kexp.expand(torch.unique(numbers).shape)
    )

    # mask for padding
    mask = real_pairs(numbers, mask_diagonal=True)

    # Without the eps, the first backward returns nan's as described in
    # https://github.com/pytorch/pytorch/issues/2421. The second backward
    # gives nan's in gradgradcheck, because the epsilon is smaller than the
    # step size. But the actual gradient should be correct.
    eps = torch.finfo(atom_arep.dtype).tiny
    pair_arep = torch.where(
        mask,
        torch.sqrt(atom_arep.unsqueeze(-1) * atom_arep.unsqueeze(-2) + eps),
        torch.zeros_like(mask, dtype=atom_arep.dtype),
    )

    if en is not None and enscale is not None:
        atom_en = ihelp.spread_uspecies_to_atom(en)
        den2 = (atom_en.unsqueeze(-1) - atom_en.unsqueeze(-2)) ** 2
        pair_arep = pair_arep * (1.0 + (0.01 * den2 + 0.01 * den2**2) * enscale)

    pair_zeff = atom_zeff.unsqueeze(-1) * atom_zeff.unsqueeze(-2) * mask
    pair_kexp = atom_kexp.unsqueeze(-1) * mask

    # GFN2 uses a different value for H and He
    if klight is not None:
        light_mask = ~real_pairs(numbers <= 2)
        pair_kexp = torch.where(light_mask, pair_kexp, klight) * mask

    return RepulsionSetup(
        arep=pair_arep,
        zeff=pair_zeff,
        kexp=pair_kexp,
        mask=mask,
        cutoff=cutoff.clone(),
    )


def repulsion_energy(setup: RepulsionSetup, positions: Tensor) -> Tensor:
    """
    Calculate the atomwise classical repulsion energy.

    Parameters
    ----------
    setup : RepulsionSetup
        Numbers-dependent data of the classical repulsion.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Atomwise repulsion energy (shape: ``(..., nat)``). Each pair energy
        is split equally between both atoms.
    """
    # Distances of padding pairs and the diagonal are set to a small value,
    # which avoids divisions by zero.
    eps = positions.new_tensor(torch.finfo(positions.dtype).eps)
    distances = torch.where(
        setup.mask, storch.cdist(positions, positions, p=2), eps
    )

    # Eq.13: R_AB ** k_f
    r1k = torch.pow(distances, setup.kexp)

    # Eq.13: exp(- (alpha_A * alpha_B)**0.5 * R_AB ** k_f )
    exp_term = torch.exp(-setup.arep * r1k)

    # Eq.13: repulsion energy
    energies = torch.where(
        setup.mask * (distances <= setup.cutoff),
        storch.safe_divide(setup.zeff * exp_term, distances),
        torch.zeros_like(distances),
    )

    # every pair appears twice (A-B and B-A), each half goes to the row atom
    return 0.5 * torch.sum(energies, dim=-1)


class Repulsion(Classical):
    """
    Representation of the classical repulsion.
    """

    arep: Tensor = child()
    """Atom-specific screening parameters for unique species."""

    zeff: Tensor = child()
    """Effective nuclear charges for unique species."""

    kexp: Tensor = child()
    """
    Scaling of the interatomic distance in the exponential damping function of
    the repulsion energy.
    """

    klight: Tensor | None = child(default=None)
    """
    Scaling of the interatomic distance in the exponential damping function of
    the repulsion energy for light elements, i.e., H and He (only GFN2).
    """

    en: Tensor | None = child(default=None)
    """Element-specific electronegativities used by optional EN scaling."""

    enscale: Tensor | None = child(default=None)
    """Optional electronegativity-difference scaling of pair screening."""

    cutoff: Tensor = child(default=xtb.DEFAULT_REPULSION_CUTOFF)
    """
    Real space cutoff for repulsion interactions.

    :default: :data:`xtb.DEFAULT_REPULSION_CUTOFF`
    """

    def _normalize(self) -> dict[str, Any]:
        updates = super()._normalize()
        if not isinstance(self.cutoff, Tensor):
            updates["cutoff"] = torch.tensor(
                self.cutoff, device=self.arep.device, dtype=self.arep.dtype
            )
        return updates

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **_: Any
    ) -> RepulsionSetup:
        """
        Store variables for energy and gradient calculation.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Helper class for indexing.

        Returns
        -------
        RepulsionSetup
            Setup for the classical repulsion.
        """
        if ihelp is None:
            raise ValueError("IndexHelper must be passed for repulsion.")

        return setup_repulsion(
            numbers,
            ihelp,
            self.arep,
            self.zeff,
            self.kexp,
            self.cutoff,
            klight=self.klight,
            en=self.en,
            enscale=self.enscale,
        )

    @override
    def get_energy(
        self, positions: Tensor, cache: RepulsionSetup, **_: Any
    ) -> Tensor:
        """
        Get repulsion energy.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : RepulsionSetup
            Setup for the classical repulsion.

        Returns
        -------
        Tensor
            Atomwise repulsion energy.
        """
        if not isinstance(cache, RepulsionSetup):
            raise TypeError(
                f"Cache in {self.label} is not of type 'RepulsionSetup'."
            )
        return repulsion_energy(cache, positions)
