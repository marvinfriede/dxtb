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
Components: Custom
==================

Setup data for user-defined :class:`~dxtb.components.base.Classical` and
:class:`~dxtb.components.base.Interaction` components.

Components and their caches are :class:`~tad_mctc.tree.Node` objects, so a
custom component together with its cache is a pytree: it passes through
:mod:`torch.func` transforms as it is, and its tensors are found and replaced
by flattening and unflattening the pair.
"""

from __future__ import annotations

import torch
from tad_mctc.tree import Node, child

from dxtb._src.typing import Any, Tensor

from .classicals.base import Classical
from .interactions.base import Interaction

__all__ = [
    "CustomClassicalCoreSetup",
    "validate_custom_cache",
]


def _is_valid_cache(value: Any) -> bool:
    if value is None or isinstance(value, (Tensor, Node)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_valid_cache(v) for v in value)
    if isinstance(value, dict):
        return all(_is_valid_cache(v) for v in value.values())
    return False


def validate_custom_cache(
    component: Classical | Interaction, cache: Any
) -> None:
    """
    Check that ``get_cache`` of a custom component returned a
    :class:`~tad_mctc.tree.Node`, a tensor, ``None``, or a list, tuple or dict
    of them, so that its tensors are found by transforms and conversions.

    For a custom classical, this is its setup (built once per System); for a
    custom interaction, its cache (built for each geometry).

    Parameters
    ----------
    component : Classical | Interaction
        Custom component.
    cache : Any
        Return value of ``component.get_cache``.

    Raises
    ------
    TypeError
        The cache has another type, or a container holds another type.
    """
    if not _is_valid_cache(cache):
        raise TypeError(
            f"'{component.label}.get_cache' must return a Node (such as a "
            "ComponentCache), a tensor, None, or a list, tuple or dict of "
            f"them; got {type(cache).__name__}."
        )


class CustomClassicalCoreSetup(Node):
    """
    A custom :class:`~dxtb.components.base.Classical` together with the
    setup data its ``get_cache`` returned.

    The setup data must be a :class:`~tad_mctc.tree.Node` (such as a
    :class:`~dxtb.components.base.ClassicalCache`), a tensor, a container of
    them, or ``None``.
    """

    component: Classical = child()
    """The custom classical component."""

    cache: Any = child(keep_dtype=True)
    """
    Setup data of the component for one System. Its floating-point dtype may
    differ from the component's, so it is converted explicitly.
    """

    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        """Convert floating-point tensors inside ``cache`` during ``to()``."""
        if name == "cache":
            return super()._convert_child("component", value, device, dtype)
        return super()._convert_child(name, value, device, dtype)

    def evaluate_energy(self, positions: Tensor, charge: Tensor) -> Tensor:
        """Evaluate the atom-resolved energy of the component."""
        energy: Tensor = self.component.get_energy(
            positions, self.cache, charge=charge
        )
        return energy
