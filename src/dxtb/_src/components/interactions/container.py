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
Charges & Potential Containers
==============================

Immutable ``Node`` containers and flat 1D Euclidean vector packing for
density-dependent multipole charges and potentials.

Supports orbital-resolved monopole ``(..., nao)``, atom-resolved dipole
``(..., nat, 3)``, and atom-resolved traceless lower-triangular quadrupole
``(..., nat, 6)`` components ordered as ``[xx, xy, yy, xz, yz, zz]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
from tad_mctc.tools.compile import is_compiling
from tad_mctc.tree import Node, child

from dxtb._src.typing import Self, Tensor
from dxtb._src.utils.tensors import disable_functorch

__all__ = ["Charges", "MultipoleLayout", "Potential"]

# Frobenius metric weights for lower-triangular symmetric 3x3 quadrupoles
# [xx, xy, yy, xz, yz, zz] (upstream tblite #406 / 28ce7a7):
#   ||Q||_F^2 = Q_xx^2 + Q_yy^2 + Q_zz^2 + 2 (Q_xy^2 + Q_xz^2 + Q_yz^2).
# Scaling off-diagonal charge components by sqrt(2) makes the packed L2 norm
# and Broyden/Anderson/GMRES inner products exact SO(3) invariants, while the
# reciprocal 1/sqrt(2) scaling on potentials preserves <v_packed, q_packed>.
_SQRT2 = math.sqrt(2.0)
_QUAD_WEIGHTS = (1.0, _SQRT2, 1.0, _SQRT2, _SQRT2, 1.0)
_QUAD_TENSOR_CACHE: dict[
    tuple[tuple[float, ...], torch.dtype, torch.device], Tensor
] = {}


def _scale_quadrupole(val: Tensor, *, mul: bool) -> Tensor:
    """Scale ``(..., 6)`` quadrupoles by ``_QUAD_WEIGHTS`` or its reciprocal."""
    if is_compiling():
        fac = val.new_tensor(_QUAD_WEIGHTS)
        return val * fac if mul else val / fac
    key = (_QUAD_WEIGHTS, val.dtype, val.device)
    fac = _QUAD_TENSOR_CACHE.get(key)
    if fac is None:
        with disable_functorch():
            fac = torch.tensor(
                _QUAD_WEIGHTS, dtype=val.dtype, device=val.device
            )
        _QUAD_TENSOR_CACHE[key] = fac
    return val * fac if mul else val / fac


def _add_optional(a: Tensor | None, b: Tensor | None) -> Tensor | None:
    """Add two optional tensors out of place."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


@dataclass(frozen=True)
class MultipoleLayout:
    """Contiguous 1D vector layout ``[mono, dipole, quadrupole]`` without padding."""

    nao: int
    nat: int = 0
    has_dipole: bool = False
    has_quadrupole: bool = False

    def __post_init__(self) -> None:
        if self.nao < 0 or self.nat < 0:
            raise ValueError("MultipoleLayout dimensions must be non-negative.")

    @property
    def size(self) -> int:
        """Total packed vector length ``nao [+ 3 * nat] [+ 6 * nat]``."""
        n = self.nao
        if self.has_dipole:
            n += 3 * self.nat
        if self.has_quadrupole:
            n += 6 * self.nat
        return n

    def pack_tensors(
        self,
        mono: Tensor,
        dipole: Tensor | None = None,
        quadrupole: Tensor | None = None,
        *,
        mul_quad: bool | None = True,
        fill_missing: bool = False,
    ) -> Tensor:
        """Concatenate ``(mono, dipole, quadrupole)`` along ``dim=-1``."""
        if mono.ndim < 1 or mono.shape[-1] != self.nao:
            raise ValueError(
                f"Monopole shape {tuple(mono.shape)} incompatible with nao={self.nao}."
            )
        if not self.has_dipole and not self.has_quadrupole:
            if dipole is not None:
                raise ValueError("Unexpected dipole component for this layout.")
            if quadrupole is not None:
                raise ValueError(
                    "Unexpected quadrupole component for this layout."
                )
            return mono

        lead = mono.shape[:-1]
        parts = [mono]

        if self.has_dipole:
            if dipole is None:
                if not fill_missing:
                    raise ValueError(
                        "Dipole component is required by this layout."
                    )
                parts.append(mono.new_zeros((*lead, 3 * self.nat)))
            else:
                if dipole.shape != (*lead, self.nat, 3):
                    raise ValueError(
                        f"Dipole shape {tuple(dipole.shape)} != {(*lead, self.nat, 3)}."
                    )
                parts.append(dipole.reshape(*lead, 3 * self.nat))
        elif dipole is not None:
            raise ValueError("Unexpected dipole component for this layout.")

        if self.has_quadrupole:
            if quadrupole is None:
                if not fill_missing:
                    raise ValueError(
                        "Quadrupole component is required by this layout."
                    )
                parts.append(mono.new_zeros((*lead, 6 * self.nat)))
            else:
                if quadrupole.shape != (*lead, self.nat, 6):
                    raise ValueError(
                        f"Quadrupole shape {tuple(quadrupole.shape)} != {(*lead, self.nat, 6)}."
                    )
                q = (
                    quadrupole
                    if mul_quad is None
                    else _scale_quadrupole(quadrupole, mul=mul_quad)
                )
                parts.append(q.reshape(*lead, 6 * self.nat))
        elif quadrupole is not None:
            raise ValueError("Unexpected quadrupole component for this layout.")

        return torch.cat(parts, dim=-1)

    def unpack_tensors(
        self,
        vec: Tensor,
        *,
        mul_quad: bool | None = False,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Split a packed vector ``(..., size)`` into ``(mono, dipole, quadrupole)``."""
        if vec.ndim < 1 or vec.shape[-1] != self.size:
            raise ValueError(
                f"Packed multipole shape {tuple(vec.shape)} does not match "
                f"layout size {self.size}."
            )
        if not self.has_dipole and not self.has_quadrupole:
            return vec, None, None

        lead = vec.shape[:-1]
        mono = vec[..., : self.nao]
        off = self.nao

        dip: Tensor | None = None
        if self.has_dipole:
            dip = vec[..., off : off + 3 * self.nat].reshape(*lead, self.nat, 3)
            off += 3 * self.nat

        quad: Tensor | None = None
        if self.has_quadrupole:
            q_raw = vec[..., off : off + 6 * self.nat].reshape(
                *lead, self.nat, 6
            )
            quad = (
                q_raw
                if mul_quad is None
                else _scale_quadrupole(q_raw, mul=mul_quad)
            )

        return mono, dip, quad


class _MultipoleContainer(Node):
    """Base immutable ``Node`` container for orbital/atomic multipole tensors."""

    _quad_pack_mul: ClassVar[bool] = True

    mono: Tensor | None = child(default=None)
    dipole: Tensor | None = child(default=None)
    quadrupole: Tensor | None = child(default=None)

    def layout(self, nat: int = 0) -> MultipoleLayout:
        """Infer the :class:`MultipoleLayout` of the present components."""
        if self.mono is None:
            raise ValueError(
                f"{type(self).__name__} requires a monopole component."
            )
        has_dip = self.dipole is not None
        has_quad = self.quadrupole is not None
        if has_dip:
            assert self.dipole is not None
            nat = int(self.dipole.shape[-2])
        elif has_quad:
            assert self.quadrupole is not None
            nat = int(self.quadrupole.shape[-2])
        return MultipoleLayout(
            nao=int(self.mono.shape[-1]),
            nat=nat,
            has_dipole=has_dip,
            has_quadrupole=has_quad,
        )

    def pack(
        self,
        layout: MultipoleLayout,
        *,
        weighted: bool = True,
        fill_missing: bool = False,
    ) -> Tensor:
        """Pack multipole components into a contiguous vector ``(..., size)``."""
        if self.mono is None:
            raise ValueError(
                f"{type(self).__name__} requires a monopole component to pack."
            )
        return layout.pack_tensors(
            self.mono,
            self.dipole,
            self.quadrupole,
            mul_quad=self._quad_pack_mul if weighted else None,
            fill_missing=fill_missing,
        )

    @classmethod
    def unpack(
        cls,
        vec: Tensor,
        layout: MultipoleLayout,
        *,
        weighted: bool = True,
    ) -> Self:
        """Restore a multipole container from a contiguous vector ``(..., size)``."""
        mono, dip, quad = layout.unpack_tensors(
            vec,
            mul_quad=(not cls._quad_pack_mul) if weighted else None,
        )
        return cls(mono=mono, dipole=dip, quadrupole=quad)

    def __add__(self, other: Self) -> Self:
        if type(self) is not type(other):
            raise TypeError(
                f"Cannot add {type(self).__name__} and {type(other).__name__}."
            )
        return type(self)(
            mono=_add_optional(self.mono, other.mono),
            dipole=_add_optional(self.dipole, other.dipole),
            quadrupole=_add_optional(self.quadrupole, other.quadrupole),
        )


class Charges(_MultipoleContainer):
    """Immutable ``Node`` container for orbital and atomic multipole charges.

    Parameters
    ----------
    mono : Tensor | None, optional
        Orbital-resolved monopole partial charges of shape ``(..., nao)``.
    dipole : Tensor | None, optional
        Atom-resolved dipole moments of shape ``(..., nat, 3)``.
    quadrupole : Tensor | None, optional
        Atom-resolved traceless quadrupole moments of shape ``(..., nat, 6)``.
    """

    _quad_pack_mul: ClassVar[bool] = True


class Potential(_MultipoleContainer):
    """Immutable ``Node`` container for density-dependent SCF potentials.

    Parameters
    ----------
    mono : Tensor | None, optional
        Orbital-resolved monopole potential of shape ``(..., nao)``.
    dipole : Tensor | None, optional
        Atom-resolved dipole potential of shape ``(..., nat, 3)``.
    quadrupole : Tensor | None, optional
        Atom-resolved quadrupole potential of shape ``(..., nat, 6)``.
    """

    _quad_pack_mul: ClassVar[bool] = False
