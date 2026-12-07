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
Components: List
================

Base class for all collections (lists) of tight-binding components and for
the caches that the lists build for their components.

Lists and caches are immutable :class:`~tad_mctc.tree.Node` objects, so a
:class:`~dxtb.calculators.System` holding them is a pytree that ``vmap``,
``stack`` and ``.to`` traverse.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar, Generic, TypeVar

from tad_mctc.tree import Node, child

from .base import Component

__all__ = ["ComponentList", "ComponentListCache"]


C = TypeVar("C", bound=Component)


class ComponentListCache(Node):
    """
    Restart data of the components of a list, keyed by component label.

    A component without restart data (``None``) has no entry; :meth:`get`
    returns ``None`` for it.
    """

    caches: dict[str, Any] = child(default_factory=dict)
    """Restart data of each component, keyed by the component label."""

    def __getitem__(self, label: str) -> Any:
        return self.caches[label]

    def __contains__(self, label: object) -> bool:
        return label in self.caches

    def get(self, label: str) -> Any:
        """
        Get the restart data of a component.

        Parameters
        ----------
        label : str
            Label of the component.

        Returns
        -------
        Any
            Restart data, or ``None`` if the component has none.
        """
        return self.caches.get(label)

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}({list(self.caches)})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)


class ComponentList(Node, Generic[C]):
    """
    List of tight-binding components.

    ``None`` entries are skipped and repeated objects are kept once, in input
    order.

    Raises
    ------
    TypeError
        A component does not inherit from :attr:`component_type`.
    ValueError
        Distinct components share a label.
    """

    components: tuple[C, ...] = child(default=())
    """Tight-binding component instances in evaluation order."""

    component_type: ClassVar[type[Component]] = Component
    """Class every component of the list must inherit from."""

    def _normalize(self) -> dict[str, Any]:
        # Repeated objects are kept once; `None` entries are skipped.
        return {
            "components": tuple(
                dict.fromkeys(c for c in self.components if c is not None)
            )
        }

    def _validate(self) -> None:
        super()._validate()
        name = self.component_type.__name__
        seen: set[str] = set()
        for c in self.components:
            if not isinstance(c, self.component_type):
                raise TypeError(
                    f"{name} components must inherit from {name}; got "
                    f"{type(c).__module__}.{type(c).__qualname__}."
                )

            if c.label in seen:
                raise ValueError(
                    f"Distinct {name} components share the label '{c.label}'."
                )

            seen.add(c.label)

    @property
    def labels(self) -> list[str]:
        """Alphabetically sorted list of all component labels."""
        return sorted(c.label for c in self.components)

    def get_interaction(self, name: str) -> C:
        """
        Obtain a component from the list by its label.

        Parameters
        ----------
        name : str
            Label of the component.

        Returns
        -------
        Component
            Instance of the component as present in the list.

        Raises
        ------
        ValueError
            Unknown component name given or component is not in the list.
        """
        for component in self.components:
            if name == component.label:
                return component

        raise ValueError(f"The component named '{name}' is not in the list.")

    def __len__(self) -> int:
        return len(self.components)

    def __iter__(self) -> Iterator[C]:
        return iter(self.components)

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}({self.labels})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)
