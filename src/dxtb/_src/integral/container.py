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
Integral container
==================

Immutable Node container for the integral matrices of one evaluation.
"""

from __future__ import annotations

from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import Node, child

from dxtb._src.typing import Any, Tensor

__all__ = ["IntegralMatrices"]


class IntegralMatrices(Node):
    """Matrices produced by one electronic integral evaluation.

    Notes
    -----
    In the internal evaluation pipeline (``build_integral_matrices`` and
    ``Result.integrals``), ``quadrupole`` holds the 6 ket-centered, traceless
    lower-triangular components with shape ``(..., 6, nao, nao)``. By contrast,
    the standalone wrapper :func:`dxtb.integrals.wrappers.quadint` returns the
    9 origin-centered Cartesian components with shape ``(..., 9, nao, nao)``.

    Parameters
    ----------
    hcore : Tensor
        Core Hamiltonian matrix of shape ``(..., nao, nao)``.
    overlap : Tensor
        Normalized overlap matrix of shape ``(..., nao, nao)``.
    dipole : Tensor | None, optional
        Ket-centered dipole integral tensor of shape ``(..., 3, nao, nao)``.
    quadrupole : Tensor | None, optional
        Ket-centered traceless quadrupole integral tensor of shape
        ``(..., 6, nao, nao)``.
    """

    hcore: Tensor = child()
    overlap: Tensor = child()
    dipole: Tensor | None = child(default=None)
    quadrupole: Tensor | None = child(default=None)

    def _normalize(self) -> dict[str, Any]:
        if isinstance(self.hcore, Tensor):
            dev = self.hcore.device
            dtype = self.hcore.dtype
            for name, t in (
                ("overlap", self.overlap),
                ("dipole", self.dipole),
                ("quadrupole", self.quadrupole),
            ):
                if isinstance(t, Tensor):
                    if t.device != dev:
                        raise DeviceError(
                            f"Device mismatch: hcore is on '{dev}', "
                            f"but '{name}' is on '{t.device}'."
                        )
                    if t.is_floating_point() and t.dtype != dtype:
                        raise DtypeError(
                            f"Dtype mismatch: expected '{dtype}', "
                            f"but '{name}' has dtype '{t.dtype}'."
                        )
        return {}
