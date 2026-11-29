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
Potential & Charges Containers
==============================

Immutable ``Node`` containers for density-dependent multipole charges and
potentials within the SCF.

Supports monopolar, dipolar, and quadrupolar components in increasing order of
multipole moment.
"""

from __future__ import annotations

from math import prod

import torch
from tad_mctc.batch import pack
from tad_mctc.tree import Node, child, context

from dxtb._src.constants import defaults
from dxtb._src.typing import Any, ContainerData, Self, Tensor, Type, TypeVar

__all__ = ["Container", "Charges", "Potential"]

T = TypeVar("T", bound="Container")


def _add_optional(
    tensor1: Tensor | None, tensor2: Tensor | None
) -> Tensor | None:
    """Add two optional tensors out of place."""
    if tensor1 is None:
        return tensor2
    if tensor2 is None:
        return tensor1
    return tensor1 + tensor2


class Container(Node):
    """Immutable Node container for density-dependent SCF multipoles."""

    mono: Tensor | None = child(default=None)
    dipole: Tensor | None = child(default=None)
    quad: Tensor | None = child(default=None)
    label: tuple[str, ...] = context(default=())
    batch_mode: int = context(default=0)

    def _normalize(self) -> dict[str, Any]:
        raw_label: Any = self.label
        if raw_label is None:
            norm_label: tuple[str, ...] = ()
        elif isinstance(raw_label, str):
            norm_label = (raw_label,)
        else:
            norm_label = tuple(raw_label)
        return {"label": norm_label, "batch_mode": int(self.batch_mode)}

    @property
    def quadrupole(self) -> Tensor | None:
        """Alias for ``quad``."""
        return self.quad

    @property
    def mono_shape(self) -> torch.Size | None:
        return self.mono.shape if self.mono is not None else None

    @property
    def dipole_shape(self) -> torch.Size | None:
        return self.dipole.shape if self.dipole is not None else None

    @property
    def quad_shape(self) -> torch.Size | None:
        return self.quad.shape if self.quad is not None else None

    def as_tensor(self, pad: int = defaults.PADNZ) -> Tensor:
        """Pack present multipole tensors into a stacked representation."""
        raw_tensors = [self.mono, self.dipole, self.quad]
        if not self.batch_mode:
            tensors = [t.flatten() for t in raw_tensors if t is not None]
        else:
            tensors = [
                t.flatten(start_dim=1) for t in raw_tensors if t is not None
            ]

        if len(tensors) == 0:
            raise RuntimeError(
                "Container to tensor conversion requires at least one "
                "tensor. If no tensors should be used (empty), set the "
                "monopolar property to zero."
            )

        if len(tensors) == 1:
            return tensors[0].unsqueeze(-2)

        if not self.batch_mode:
            size = max(tensor.shape[-1] for tensor in tensors)
            return torch.stack(
                [
                    torch.cat(
                        (
                            tensor,
                            tensor.new_full((size - tensor.shape[-1],), pad),
                        )
                    )
                    for tensor in tensors
                ]
            )

        axis = 1 if self.batch_mode else 0
        return pack(tensors, axis=axis, value=pad)

    @classmethod
    def from_tensor(
        cls: Type[T],
        tensor: Tensor,
        data: ContainerData,
        batch_mode: int = 0,
        pad: int = defaults.PADNZ,
    ) -> T:
        """Restore a container from its stacked tensor representation."""
        del pad
        ndim = tensor.ndim
        label = data["label"]
        axis = 1 if batch_mode else 0

        if (ndim == 1 and not batch_mode) or (ndim == 2 and batch_mode):
            return cls(mono=tensor, label=label, batch_mode=batch_mode)

        if (ndim == 2 and not batch_mode) or (ndim == 3 and batch_mode):
            assert data["mono"] is not None
            if tensor.shape[axis] == 1:
                return cls(
                    mono=tensor.reshape(*data["mono"]),
                    label=label,
                    batch_mode=batch_mode,
                )

            assert data["dipole"] is not None
            vs = torch.split(tensor, 1, dim=axis)

            if not batch_mode:
                mono = (
                    vs[0]
                    .reshape(-1)[: prod(data["mono"])]
                    .reshape(*data["mono"])
                )
                dipole = (
                    vs[1]
                    .reshape(-1)[: prod(data["dipole"])]
                    .reshape(*data["dipole"])
                )
                if tensor.shape[axis] == 2:
                    return cls(
                        mono=mono,
                        dipole=dipole,
                        label=label,
                        batch_mode=batch_mode,
                    )

                assert data["quad"] is not None
                quad = (
                    vs[2]
                    .reshape(-1)[: prod(data["quad"])]
                    .reshape(*data["quad"])
                )
                if tensor.shape[axis] == 3:
                    return cls(
                        mono=mono,
                        dipole=dipole,
                        quad=quad,
                        label=label,
                        batch_mode=batch_mode,
                    )
            else:
                nb = data["mono"][0]
                mono_len = prod(data["mono"][1:])
                dip_len = prod(data["dipole"][1:])
                mono = vs[0].squeeze(axis)[:, :mono_len].reshape(*data["mono"])
                dipole = (
                    vs[1].squeeze(axis)[:, :dip_len].reshape(*data["dipole"])
                )
                if tensor.shape[axis] == 2:
                    return cls(
                        mono=mono,
                        dipole=dipole,
                        label=label,
                        batch_mode=batch_mode,
                    )

                assert data["quad"] is not None
                assert data["quad"][0] == nb
                quad_len = prod(data["quad"][1:])
                quad = vs[2].squeeze(axis)[:, :quad_len].reshape(*data["quad"])
                if tensor.shape[axis] == 3:
                    return cls(
                        mono=mono,
                        dipole=dipole,
                        quad=quad,
                        label=label,
                        batch_mode=batch_mode,
                    )

            raise RuntimeError(
                "It appears as if more than 3 tensors are given in the "
                f"tensor representation as its shape is {tensor.shape}."
            )

        raise RuntimeError(
            f"The tensor representation has {tensor.ndim} dimension but "
            "should have 2 (non-batch_mode) or 3 (batch_mode)."
        )

    def __add__(self, other: Container) -> Self:
        if not isinstance(other, Container):
            raise TypeError("Only Container instances can be added together.")
        if other.label and any(lbl in self.label for lbl in other.label):
            raise ValueError(
                f"A property with label in {other.label!r} already exists in "
                "the Container."
            )
        return type(self)(
            mono=_add_optional(self.mono, other.mono),
            dipole=_add_optional(self.dipole, other.dipole),
            quad=_add_optional(self.quad, other.quad),
            label=self.label + other.label,
            batch_mode=self.batch_mode,
        )


class Charges(Container):
    """Immutable Node container for orbital and atomic multipole charges."""


class Potential(Container):
    """Immutable Node container for density-dependent SCF potentials."""
