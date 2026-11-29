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
"""
Short-Range Bond Correction: Class
==================================

This module implements the short-range bond correction class. The
:class:`dxtb.components.ShortRangeBond` class is constructed similar to the
:class:`dxtb.components.Repulsion` class.

The numbers-dependent data is gathered once into a
:class:`ShortRangeBondSetup` (:func:`setup_srb`);
:func:`short_range_bond_energy` then evaluates the energy for given positions.
"""

from __future__ import annotations

from functools import partial

import torch
from tad_mctc import Structure, storch
from tad_mctc.data import en as element_en
from tad_mctc.ncoord import CNModel
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper
from dxtb._src.components.base import numbers_to_tensors
from dxtb._src.typing import Any, CountingFunction, Tensor, override

from ..base import Classical, ComponentCache

__all__ = [
    "LABEL_SRB",
    "ShortRangeBond",
    "ShortRangeBondSetup",
    "setup_srb",
    "short_range_bond_energy",
]


LABEL_SRB = "ShortRangeBond"
"""Label for the :class:`.ShortRangeBond` component, coinciding with the class name."""


class ShortRangeBondSetup(Node):
    """
    Numbers-dependent data of the short-range bond correction.

    It only becomes useful if ``numbers`` remain unchanged and ``positions``
    vary, i.e., during geometry optimization.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    # per-atom parameters

    r0: Tensor = child()
    """Reference bond radii of all atoms (shape: ``(..., nat)``)."""

    cnfak: Tensor = child()
    """Coordination-number scaling of the radii (shape: ``(..., nat)``)."""

    en: Tensor = child()
    """Fitted electronegativities of all atoms (shape: ``(..., nat)``)."""

    pauling: Tensor = child()
    """Pauling electronegativities of all atoms (shape: ``(..., nat)``)."""

    # global parameters

    shift: Tensor = child()
    """Shift of the bond radii."""

    prefactor: Tensor = child()
    """Prefactor of the correction energy."""

    steepness: Tensor = child()
    """Steepness of the correction potential."""

    enscale: Tensor = child()
    """Scaling of the steepness with the Pauling electronegativity difference."""

    enpoly: Tensor = child()
    """Polynomial coefficients for the fitted electronegativity difference."""

    pair_cutoff2: Tensor = child()
    """Squared real space cutoff of the atom pairs."""

    # coordination number

    rcov: Tensor = child()
    """Covalent radii of all elements (indexed by atomic number)."""

    counting_function: CountingFunction = context()
    """Counting function of the coordination number."""

    cn_cutoff: float = context()
    """Real space cutoff of the coordination number."""

    cn_max: Tensor = child()
    """Maximum coordination number."""

    cn_kcn: Tensor = child()
    """Steepness of the counting function."""


def setup_srb(
    srb: ShortRangeBond, numbers: Tensor, ihelp: IndexHelper
) -> ShortRangeBondSetup:
    """
    Gather the numbers-dependent data for the energy calculation.

    The setup owns copies of all parameters, so later changes to the
    component do not change it.

    Parameters
    ----------
    srb : ShortRangeBond
        Short-range bond correction.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    ihelp : IndexHelper
        Helper class for indexing.

    Returns
    -------
    ShortRangeBondSetup
        Setup for the short-range bond correction.
    """
    return ShortRangeBondSetup(
        numbers=numbers,
        r0=ihelp.spread_uspecies_to_atom(srb.r0).clone(),
        cnfak=ihelp.spread_uspecies_to_atom(srb.cnfak).clone(),
        en=ihelp.spread_uspecies_to_atom(srb.en).clone(),
        pauling=element_en.PAULING(**srb.dd)[numbers],
        shift=srb.shift.clone(),
        prefactor=srb.prefactor.clone(),
        steepness=srb.steepness.clone(),
        enscale=srb.enscale.clone(),
        enpoly=srb.enpoly.clone(),
        pair_cutoff2=srb.pair_cutoff2.clone(),
        rcov=srb.rcov.clone(),
        counting_function=srb.counting_function,
        # A Python float: the coordination number applies it as a hard mask.
        cn_cutoff=float(srb.cn_cutoff),
        cn_max=srb.cn_max.clone(),
        cn_kcn=srb.cn_kcn.clone(),
    )


def short_range_bond_energy(
    setup: ShortRangeBondSetup, positions: Tensor
) -> Tensor:
    r"""
    Calculate the atomwise energy of the short-range bond correction.

    For every heteronuclear pair A, B of the elements boron to fluorine
    within the pair cutoff,

    .. math::

        E_{AB} = k \exp\left(-\alpha_{AB} (R_{AB} - R^0_{AB})^2\right)

    where the width :math:`\alpha_{AB}` grows with the difference of the
    Pauling electronegativities. The reference distance :math:`R^0_{AB}` is
    the sum of two coordination-number-dependent radii, shortened by a
    polynomial in the difference of the fitted electronegativities.

    Parameters
    ----------
    setup : ShortRangeBondSetup
        Numbers-dependent data of the short-range bond correction.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Atomwise energy contributions (shape: ``(..., nat)``). Each pair
        energy is split equally between both atoms.
    """
    # The setup may hold one structure for several geometries (e.g., the
    # conformers of a molecule), so the numbers follow the positions' shape.
    structure = Structure(
        numbers=setup.numbers.expand(positions.shape[:-1]),
        positions=positions,
    )
    cn_model = CNModel(
        count=partial(setup.counting_function, kcn=setup.cn_kcn),
        cutoff=setup.cn_cutoff,
        cn_max=setup.cn_max,
        rcov=setup.rcov,
    )
    cn = cn_model(structure)

    # Heteronuclear pairs of the elements B to F. This excludes padding and
    # the diagonal.
    numbers = setup.numbers
    eligible = (numbers >= 5) & (numbers <= 9)
    pair_mask = (
        eligible.unsqueeze(-1)
        & eligible.unsqueeze(-2)
        & (numbers.unsqueeze(-1) != numbers.unsqueeze(-2))
    )

    # Distances of all other pairs are set to a small value, which avoids NaN
    # gradients from the zero distances on the diagonal.
    eps = positions.new_tensor(torch.finfo(positions.dtype).eps)
    distances = torch.where(
        pair_mask, storch.cdist(positions, positions, p=2), eps
    )
    pair_mask = pair_mask & (distances**2 < setup.pair_cutoff2)

    # reference distance: sum of the coordination-number-dependent radii,
    # shortened by 1 - sum_k c_k |en_A - en_B|^k
    radius = setup.r0 + setup.cnfak * cn + setup.shift
    en_diff = torch.abs(setup.en.unsqueeze(-1) - setup.en.unsqueeze(-2))
    orders = torch.arange(
        1,
        setup.enpoly.shape[-1] + 1,
        device=en_diff.device,
        dtype=en_diff.dtype,
    )
    polynomial = torch.sum(setup.enpoly * en_diff.unsqueeze(-1) ** orders, -1)
    reference = (radius.unsqueeze(-1) + radius.unsqueeze(-2)) * (
        1.0 - polynomial
    )

    # width of the Gaussian, scaled by the Pauling electronegativity difference
    pauling_diff = setup.pauling.unsqueeze(-1) - setup.pauling.unsqueeze(-2)
    width = setup.steepness * (1.0 + setup.enscale * pauling_diff**2)

    energies = setup.prefactor * torch.exp(
        -width * (distances - reference) ** 2
    )
    energies = torch.where(pair_mask, energies, torch.zeros_like(energies))

    # every pair appears twice (A-B and B-A), each half goes to the row atom
    return 0.5 * torch.sum(energies, dim=-1)


class ShortRangeBond(Classical):
    """Short-range correction for heteronuclear B--F pairs."""

    r0: Tensor = child()
    """Reference bond radii of the unique elements."""

    cnfak: Tensor = child()
    """Coordination-number scaling of the radii of the unique elements."""

    en: Tensor = child()
    """Fitted electronegativities of the unique elements."""

    rcov: Tensor = child()
    """Covalent radii of all elements."""

    counting_function: CountingFunction = context()
    """Counting function of the coordination number."""

    shift: Tensor = child()
    """Shift of the bond radii."""

    prefactor: Tensor = child()
    """Prefactor of the correction energy."""

    steepness: Tensor = child()
    """Steepness of the correction potential."""

    enscale: Tensor = child()
    """Scaling of the steepness with the Pauling electronegativity difference."""

    enpoly: Tensor = child()
    """Polynomial coefficients for the fitted electronegativity difference."""

    pair_cutoff2: Tensor = child()
    """Squared real space cutoff of the atom pairs."""

    cn_cutoff: Tensor = child()
    """Real space cutoff of the coordination number."""

    cn_max: Tensor = child()
    """Maximum coordination number."""

    cn_kcn: Tensor = child()
    """Steepness of the counting function."""

    def _normalize(self) -> dict[str, Any]:
        # scalar parameters may be given as Python numbers
        return {
            **super()._normalize(),
            **numbers_to_tensors(
                self,
                (
                    "shift",
                    "prefactor",
                    "steepness",
                    "enscale",
                    "pair_cutoff2",
                    "cn_cutoff",
                    "cn_max",
                    "cn_kcn",
                ),
                self.r0,
            ),
        }

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **_: Any
    ) -> ShortRangeBondSetup:
        """
        Store variables that are independent of the atomic positions.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Helper class for indexing.

        Returns
        -------
        ShortRangeBondSetup
            Setup for the short-range bond correction.
        """
        if ihelp is None:
            raise ValueError(
                "IndexHelper is required for short-range bond correction."
            )
        return setup_srb(self, numbers, ihelp)

    @override
    def get_energy(
        self, positions: Tensor, cache: ComponentCache, **_: Any
    ) -> Tensor:
        """
        Calculate the short-range bond correction energy.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : ShortRangeBondSetup
            Setup for the short-range bond correction.

        Returns
        -------
        Tensor
            Atomwise energy contributions, each pair energy split equally
            between both atoms.
        """
        if not isinstance(cache, ShortRangeBondSetup):
            raise TypeError(
                f"Cache in {self.label} is not of type 'ShortRangeBondSetup'."
            )
        return short_range_bond_energy(cache, positions)
