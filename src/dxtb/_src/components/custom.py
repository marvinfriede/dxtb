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

Validation of the setup or cache data that user-defined
:class:`~dxtb.components.base.Classical` and
:class:`~dxtb.components.base.Interaction` components return from
``get_cache``.

Components and their caches are :class:`~tad_mctc.tree.Node` objects, so a
custom component together with its cache is a pytree: it passes through
:mod:`torch.func` transforms as it is, and its tensors are found and replaced
by flattening and unflattening the pair.
"""

from __future__ import annotations

from tad_mctc.tree import Node

from dxtb._src.typing import Any, Tensor

from .classicals.base import Classical
from .interactions.base import Interaction

__all__ = ["validate_custom_cache"]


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
