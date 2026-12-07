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
Components: Base Class
======================

Base classes for all tight-binding components and their caches.

A component is an immutable :class:`~tad_mctc.tree.Node`: a frozen dataclass
whose fields are declared with :func:`~tad_mctc.tree.child` (tensors, nodes,
containers of them, or static hashable values) and
:func:`~tad_mctc.tree.context` (static hashable values). Being a registered
pytree, a component passes directly through :mod:`torch.func` transforms and
``torch.compile``, and ``.to()``/``.type()`` convert it field by field.

A component is never changed in place. To change a parameter, create a new
component with :meth:`~tad_mctc.tree.Node.replace` and build a new
:class:`~dxtb.Calculator` (or System) from it.

Example
-------

.. code-block:: python

    import torch
    from dxtb.components.base import Classical, ClassicalCache
    from dxtb.typing import Tensor
    from tad_mctc.tree import child


    class RestraintCache(ClassicalCache):
        force_constant: Tensor = child()


    class Restraint(Classical):
        force_constant: Tensor = child()

        def get_cache(self, numbers, ihelp=None, **kwargs):
            return RestraintCache(force_constant=self.force_constant)

        def get_energy(self, positions, cache, **kwargs):
            return 0.5 * cache.force_constant * positions.square().sum(-1)


    restraint = Restraint(force_constant=torch.tensor(0.05))
    stiffer = restraint.replace(force_constant=torch.tensor(0.10))
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import Node, context
from tad_mctc.typing import DD, Tensor

__all__ = [
    "Component",
    "ComponentCache",
    "check_dd",
    "numbers_to_tensors",
    "validate_custom_cache",
]


def _is_valid_cache(value: Any, nested: bool = False) -> bool:
    # Node containers reject `None`, so it is allowed only at the top level.
    if value is None:
        return not nested

    if isinstance(value, (Tensor, Node)):
        return True

    if isinstance(value, (list, tuple)):
        return all(_is_valid_cache(v, nested=True) for v in value)

    if isinstance(value, dict):
        return all(_is_valid_cache(v, nested=True) for v in value.values())

    return False


def _float_dtypes_and_devices(
    value: Any,
) -> tuple[set[torch.dtype], set[torch.device]]:
    """Floating-point dtypes and devices of the tensors in ``value``."""
    if isinstance(value, Tensor):
        fp = {value.dtype} if value.is_floating_point() else set()
        return fp, {value.device}

    if isinstance(value, Node):
        # A Node holds one floating-point dtype and one device (checked on
        # construction); it may hold no (floating-point) tensor at all.
        dtypes, devices = set(), set()
        try:
            dtypes.add(value.dtype)
        except AttributeError:
            pass

        try:
            devices.add(value.device)
        except AttributeError:
            pass

        return dtypes, devices

    items: Any = ()
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = value.values()

    dtypes, devices = set(), set()
    for v in items:
        d, dev = _float_dtypes_and_devices(v)
        dtypes |= d
        devices |= dev

    return dtypes, devices


def check_dd(name: str, value: Any, dd: DD) -> None:
    """
    Check that the tensors of ``value`` are on ``dd["device"]`` and that its
    floating-point tensors have ``dd["dtype"]``. Values are not converted.

    Parameters
    ----------
    name : str
        Name of the value for the error message.
    value : Any
        A Node, a tensor, or a list, tuple or dict of them; anything else
        holds no tensors.
    dd : DD
        Expected device and floating-point dtype.

    Raises
    ------
    DtypeError
        A floating-point tensor has another dtype.
    DeviceError
        A tensor is on another device.
    """
    dtypes, devices = _float_dtypes_and_devices(value)
    if dtypes - {dd["dtype"]}:
        raise DtypeError(
            f"{name} has floating-point dtype "
            f"{sorted(str(d) for d in dtypes)}, but '{dd['dtype']}' is "
            "expected. Convert it with `.to(dtype=...)`."
        )

    if devices - {dd["device"]}:
        raise DeviceError(
            f"{name} is on device {sorted(str(d) for d in devices)}, but "
            f"'{dd['device']}' is expected. Move it with `.to(device=...)`."
        )


def validate_custom_cache(
    component: Component, cache: Any, dd: DD | None = None
) -> None:
    """
    Check that ``get_cache`` of a custom component returned a
    :class:`~tad_mctc.tree.Node`, a tensor, ``None``, or a list, tuple or dict
    of Nodes and tensors, so that its tensors are found by transforms and
    conversions. ``None`` is allowed only at the top level. With ``dd``, its
    tensors must also be on ``dd["device"]`` and its floating-point tensors
    must have ``dd["dtype"]``.

    For a custom classical, this is its setup (built once per System); for a
    custom interaction, its cache (built for each geometry).

    Parameters
    ----------
    component : Component
        Custom component.
    cache : Any
        Return value of ``component.get_cache``.
    dd : DD | None, optional
        Expected device and floating-point dtype. Defaults to ``None`` (not
        checked).

    Raises
    ------
    TypeError
        The cache has another type, or a container holds another type.
    DtypeError
        A floating-point tensor of the cache has another dtype than ``dd``.
    DeviceError
        A tensor of the cache is on another device than ``dd``.
    """
    if not _is_valid_cache(cache):
        raise TypeError(
            f"'{component.label}.get_cache' must return a Node (such as a "
            "ComponentCache), a tensor, None, or a list, tuple or dict of "
            f"Nodes and tensors; got {type(cache).__name__}."
        )

    if dd is not None:
        check_dd(f"The cache of '{component.label}'", cache, dd)


def numbers_to_tensors(
    node: Node, names: tuple[str, ...], like: Tensor
) -> dict[str, Tensor]:
    """
    Return the fields ``names`` of ``node`` that hold a Python number,
    converted to tensors on the device and with the dtype of ``like``. Meant
    for ``_normalize``, so that scalar parameters may be given as numbers.
    """
    return {
        name: torch.tensor(value, device=like.device, dtype=like.dtype)
        for name in names
        if isinstance(value := getattr(node, name), (int, float))
        and not isinstance(value, bool)
    }


class ComponentCache(Node):
    """
    Base class for the setup data of a component.

    Subclasses declare their fields with :func:`~tad_mctc.tree.child` and
    :func:`~tad_mctc.tree.context`, like any :class:`~tad_mctc.tree.Node`.
    """


class Component(Node):
    """
    Base class for all tight-binding terms.

    The ``label`` identifies the component in a Model and in the results; it
    defaults to the class name. Labels of the components of one Model must be
    unique.
    """

    vmap_compatible: ClassVar[bool] = True
    """Whether ``torch.func.vmap`` may batch evaluations of this component."""

    label: str = context(default="")
    """Label of the component (defaults to the class name)."""

    def _normalize(self) -> dict[str, Any]:
        return {} if self.label else {"label": type(self).__name__}

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.label})"
