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
Components: Classical List
==========================

Container for classical contributions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

from tad_mctc.typing import DD, Tensor, override

from dxtb._src.timing import timer

from ..base import validate_custom_cache
from ..list import ComponentList, ComponentListCache
from .base import Classical
from .dispersion import DispersionD3, DispersionD4
from .halogen import Halogen
from .ies import IES
from .repulsion import Repulsion
from .shortrangebond import ShortRangeBond

if TYPE_CHECKING:
    from dxtb import IndexHelper

__all__ = ["ClassicalList", "ClassicalListCache"]


BUILTIN_CLASSICALS = (
    DispersionD3,
    DispersionD4,
    Halogen,
    IES,
    Repulsion,
    ShortRangeBond,
)
"""
Built-in classicals, matched by exact type: a subclass of a built-in is a
custom component.
"""


class ClassicalListCache(ComponentListCache):
    """
    Cache for classical contributions.

    The cache of a classical contribution depends only on the atomic numbers
    and is built once per :class:`~dxtb.calculators.System`.
    """


class ClassicalList(ComponentList[Classical]):
    """
    List of classical contributions.
    """

    component_type = Classical

    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper, *, dd: DD | None = None
    ) -> ClassicalListCache:
        """
        Create restart data for individual classical contributions.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        ihelp: IndexHelper
            Index mapping for the basis set.
        dd : DD | None, optional
            Device and floating-point dtype the cache of a custom classical
            must have. Defaults to ``None`` (not checked).

        Returns
        -------
        ClassicalListCache
            Restart data for the classicals.
        """
        caches: dict[str, Any] = {}
        for classical in self.components:
            timer.start(classical.label, parent_uid="Classicals")
            cache = classical.get_cache(numbers=numbers, ihelp=ihelp)
            if type(classical) not in BUILTIN_CLASSICALS:
                validate_custom_cache(classical, cache, dd)

            if cache is not None:
                caches[classical.label] = cache

            timer.stop(classical.label)

        return ClassicalListCache(caches=caches)

    def get_energy(
        self, positions: Tensor, cache: ClassicalListCache, **kwargs: Any
    ) -> dict[str, Tensor]:
        """
        Compute the energy for a list of classicals.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : ClassicalListCache
            Restart data for the classical contribution.
        **kwargs : Any
            Forwarded to each component's ``get_energy`` (e.g. ``charge``).

        Returns
        -------
        dict[str, Tensor]
            Energy vectors of all classical contributions, keyed by label in
            evaluation order (empty for an empty list).
        """
        energies: dict[str, Tensor] = {}
        for classical in self.components:
            timer.start(classical.label, parent_uid="Classicals")
            energies[classical.label] = classical.get_energy(
                positions, cache.get(classical.label), **kwargs
            )
            timer.stop(classical.label)

        return energies

    ###########################################################################

    @overload
    def get_interaction(self, name: Literal["Halogen"]) -> Halogen: ...

    @overload
    def get_interaction(self, name: Literal["Repulsion"]) -> Repulsion: ...

    @override  # generic implementation for typing
    def get_interaction(self, name: str) -> Classical:
        return super().get_interaction(name)

    ###########################################################################

    ###########################################################################
