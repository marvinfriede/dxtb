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
External Fields: Electric Field
===============================

Interaction of the charge density with an external electric field.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import child
from tad_mctc.typing import Tensor, override

from dxtb import IndexHelper
from dxtb._src.constants.labels.integrals import INTLEVEL_DIPOLE
from dxtb._src.utils.tensors import normalize_device

from ..base import Interaction, InteractionCache

__all__ = [
    "ElectricField",
    "LABEL_EFIELD",
    "build_electric_field_cache",
    "new_efield",
]


LABEL_EFIELD = "ElectricField"
"""Label for the 'ElectricField' interaction, coinciding with the class name."""


def build_electric_field_cache(
    positions: Tensor, field: Tensor
) -> ElectricFieldCache:
    """
    Calculate the atom-resolved potentials of the electric field.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    field : Tensor
        Electric field vector (shape: ``(3,)``).

    Returns
    -------
    ElectricFieldCache
        Restart data for the electric field interaction.
    """
    # (..., nat, 3) @ (3, 1) -> (..., nat)
    vat = (positions @ field.unsqueeze(-1)).squeeze(-1)

    # (..., nat, 3)
    vdp = field.expand_as(positions)

    return ElectricFieldCache(vat=vat, vdp=vdp)


class ElectricFieldCache(InteractionCache):
    """
    Restart data for the electric field interaction.
    """

    vat: Tensor = child()
    """
    Atom-resolved monopolar potental from instantaneous electric field.
    """

    vdp: Tensor = child()
    """
    Atom-resolved dipolar potential from instantaneous electric field.
    """


class ElectricField(Interaction):
    """
    Instantaneous electric field.

    The calculators take the field as the ``field`` argument of each
    evaluation and create this interaction internally.
    """

    int_level: ClassVar[int] = INTLEVEL_DIPOLE
    """The field couples to the atomic dipole moments."""

    field: Tensor = child()
    """Instantaneous electric field vector."""

    # pylint: disable=unused-argument
    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> ElectricFieldCache:
        """
        Create restart data for individual interactions.

        Parameters
        ----------
        positions : Tensor | None, optional
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

        Returns
        -------
        ElectricFieldCache
            Restart data for the interaction.

        Raises
        ------
        ValueError
            `positions` are not given.

        Note
        ----
        If this interaction is evaluated within the `InteractionList`,
        `numbers` and `IndexHelper` will be passed as argument, too. The
        field does not depend on them (see `Interaction.get_cache()`).
        """
        if positions is None:
            raise ValueError("Electric field requires atomic positions.")

        return build_electric_field_cache(positions, self.field)

    @override
    def get_monopole_atom_energy(
        self, cache: ElectricFieldCache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the monopolar contribution of the electric field energy.

        Parameters
        ----------
        cache : ElectricFieldCache
            Restart data for the interaction.
        qat : Tensor
            Atomic charges of all atoms.

        Returns
        -------
        Tensor
            Atom-wise electric field interaction energies.
        """
        return -cache.vat * qat

    @override
    def get_dipole_atom_energy(
        self,
        cache: ElectricFieldCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Calculate the dipolar contribution of the electric field energy.

        Parameters
        ----------
        cache : ElectricFieldCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved shadow charges (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Atom-wise electric field interaction energies.
        """
        assert qdp is not None

        return (-cache.vdp * qdp).sum(dim=-1)

    @override
    def get_monopole_atom_potential(
        self, cache: ElectricFieldCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the electric field potential.

        Parameters
        ----------
        cache : ElectricFieldCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-wise electric field potential.
        """
        return -cache.vat

    @override
    def get_dipole_atom_potential(
        self, cache: ElectricFieldCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the electric field dipole potential.

        Parameters
        ----------
        cache : ElectricFieldCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-wise electric field dipole potential.
        """
        return -cache.vdp

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}(field={self.field})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)


def new_efield(
    field: Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> ElectricField:
    """
    Create an instance of the electric field interaction.

    Parameters
    ----------
    field : Tensor
        Electric field vector consisting of the three cartesian components.
    device : torch.device | None, optional
        Expected device of the `field` argument. If ``None`` (default), the
        device of the `field` argument is used.
    dtype : torch.dtype | None, optional
        Expected data type of the `field` argument. If ``None`` (default), the
        data type of the `field` argument is used.

    Returns
    -------
    ElectricField
        Instance of the electric field interaction.

    Raises
    ------
    RuntimeError
        Shape of `field` is not a vector of length 3.
    DeviceError
        Passed device and device of `field` do not match.
    DtypeError
        Passed dtype and dtype of `field` do not match.
    """
    if field.shape != torch.Size([3]):
        raise RuntimeError("Electric field must be a vector of length 3.")

    if device is not None:
        if normalize_device(device) != field.device:
            raise DeviceError(
                f"Passed device ({device}) and device of electric field "
                f"({field.device}) do not match."
            )

    if dtype is not None:
        if dtype != field.dtype:
            raise DtypeError(
                f"Passed dtype ({dtype}) and dtype of electric field "
                f"({field.dtype}) do not match."
            )

    return ElectricField(field=field)
