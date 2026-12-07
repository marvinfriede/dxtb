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
Components: Interaction List
============================

Container for interactions.
"""

from __future__ import annotations

from typing import Any, Literal, overload

import torch
from tad_mctc.typing import Tensor, override

from dxtb import IndexHelper

from ..base import validate_custom_cache
from ..list import ComponentList, ComponentListCache
from .base import Interaction
from .container import Charges, Potential
from .coulomb.multipole import AES2
from .coulomb.secondorder import ES2
from .coulomb.thirdorder import ES3
from .dispersion.d4sc import DispersionD4SC
from .field.efield import ElectricField
from .field.efieldgrad import ElectricFieldGrad
from .solvation.alpb import GeneralizedBorn

__all__ = ["InteractionList", "InteractionListCache", "InteractionListSetup"]


BUILTIN_INTERACTIONS = (ES2, ES3, AES2, DispersionD4SC, GeneralizedBorn)
"""
Built-in interactions, matched by exact type: a subclass of a built-in is a
custom component.
"""


class InteractionListSetup(ComponentListCache):
    """
    Setup of the built-in interactions, i.e., the data that depends only on
    the atomic numbers (see :meth:`Interaction.get_setup`).
    """


class InteractionListCache(ComponentListCache):
    """
    Restart data for individual interactions for one geometry.
    """


class InteractionList(ComponentList[Interaction]):
    """
    List of interactions.
    """

    component_type = Interaction

    def get_energy(
        self,
        charges: Charges | Tensor,
        cache: InteractionListCache,
        ihelp: IndexHelper,
    ) -> Tensor:
        """
        Compute the energy for a list of interactions.

        Parameters
        ----------
        charges : Charges | Tensor
            Collection of charges. Monopolar partial charges are
            orbital-resolved.
        cache : InteractionListCache
            Restart data for the interaction.
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Atom-resolved energy vector for orbital partial charges.
        """
        if isinstance(charges, Tensor):
            charges = Charges(mono=charges)

        if len(self.components) <= 0:
            return ihelp.reduce_orbital_to_atom(torch.zeros_like(charges.mono))

        return torch.stack(
            [
                interaction.get_energy(
                    cache.get(interaction.label), charges, ihelp
                )
                for interaction in self.components
            ]
        ).sum(dim=0)

    def get_setup(
        self, numbers: Tensor, ihelp: IndexHelper
    ) -> InteractionListSetup:
        """
        Build the setup of the built-in interactions.

        Built-in interactions (exact type) build their setup once here; a
        custom interaction, including a subclass of a built-in, builds its
        cache for each geometry with its own ``get_cache``.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        ihelp: IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        InteractionListSetup
            Setups of the built-in interactions, keyed by label.
        """
        setups: dict[str, Any] = {}
        for interaction in self.components:
            if type(interaction) not in BUILTIN_INTERACTIONS:
                continue

            setup = interaction.get_setup(numbers, ihelp)
            if setup is not None:
                setups[interaction.label] = setup

        return InteractionListSetup(caches=setups)

    def get_cache(
        self,
        numbers: Tensor,
        positions: Tensor,
        ihelp: IndexHelper,
        *,
        setup: InteractionListSetup | None = None,
    ) -> InteractionListCache:
        """
        Create restart data for individual interactions for one geometry.

        An interaction with a setup builds its cache from it
        (:meth:`Interaction.build_cache`); any other interaction builds it
        with :meth:`Interaction.get_cache`.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        ihelp: IndexHelper
            Index mapping for the basis set.
        setup : InteractionListSetup | None, optional
            Setup from :meth:`get_setup`, e.g., built once for a
            :class:`~dxtb.calculators.System`. Defaults to ``None``, which
            builds the setup here.

        Returns
        -------
        InteractionListCache
            Restart data for the interactions.
        """
        if setup is None:
            setup = self.get_setup(numbers, ihelp)

        caches: dict[str, Any] = {}
        for interaction in self.components:
            label = interaction.label
            if label in setup:
                cache = interaction.build_cache(setup[label], positions)
            else:
                cache = interaction.get_cache(
                    numbers=numbers, positions=positions, ihelp=ihelp
                )
                validate_custom_cache(
                    interaction,
                    cache,
                    {"device": positions.device, "dtype": positions.dtype},
                )

            if cache is not None:
                caches[label] = cache

        return InteractionListCache(caches=caches)

    def get_potential(
        self, cache: InteractionListCache, charges: Charges, ihelp: IndexHelper
    ) -> Potential:
        """
        Compute the potential for a list of interactions.

        Parameters
        ----------
        cache : InteractionListCache
            Restart data for the interactions.
        charges : Charges
            Collection of charges. Monopolar partial charges are
            orbital-resolved.
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Potential vector for each orbital partial charge.
        """
        # create empty potential
        pot = Potential(mono=torch.zeros_like(charges.mono))

        # exit with empty potential if no interactions present
        if len(self.components) <= 0:
            return pot

        # add up potentials from all interactions out of place
        for interaction in self.components:
            p = interaction.get_potential(
                cache.get(interaction.label), charges, ihelp
            )
            pot = pot + p

        return pot

    ###########################################################################

    @overload
    def get_interaction(
        self, name: Literal["DispersionD4SC"]
    ) -> DispersionD4SC: ...

    @overload
    def get_interaction(
        self, name: Literal["ElectricField"]
    ) -> ElectricField: ...

    @overload
    def get_interaction(
        self, name: Literal["ElectricFieldGrad"]
    ) -> ElectricFieldGrad: ...

    @overload
    def get_interaction(self, name: Literal["ES2"]) -> ES2: ...

    @overload
    def get_interaction(self, name: Literal["ES3"]) -> ES3: ...

    @override  # generic implementation for typing
    def get_interaction(self, name: str) -> Interaction:
        return super().get_interaction(name)
