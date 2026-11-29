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
"""Vibrational frequencies and normal modes from the mass-weighted Hessian."""

from __future__ import annotations

import torch
from tad_mctc import storch
from tad_mctc.data.mass import ATOMIC_MASS
from tad_mctc.math import einsum
from tad_mctc.properties.general import inertia_moment, positions_rel_com
from tad_mctc.properties.geometry import is_linear

from dxtb._src.typing import Any, Literal, NoReturn, Tensor
from dxtb._src.utils.math import qr

from .result import BaseResult

__all__ = ["VibResult", "vib_analysis"]

LINDEP_THRESHOLD = 1e-7


class VibResult(BaseResult):
    """Vibrational frequencies and unitless normal modes."""

    __slots__ = ["_modes", "_modes_unit"]

    def __init__(
        self,
        freqs: Tensor,
        modes: Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            freqs=freqs,
            device=freqs.device if device is None else device,
            dtype=freqs.dtype if dtype is None else dtype,
        )
        self._modes = modes
        self._modes_unit = None

    @property
    def modes(self) -> Tensor:
        return self._modes

    @modes.setter
    def modes(self, *_: Any) -> NoReturn:
        raise RuntimeError("Setting normal modes is not supported.")

    @property
    def modes_unit(self) -> None:
        return self._modes_unit

    @modes_unit.setter
    def modes_unit(self, *_: Any) -> None:
        raise RuntimeError("Normal modes are unitless.")

    def to_unit(self, value: Literal["freqs", "modes"], unit: str) -> Tensor:
        """Convert ``freqs`` to ``unit``."""
        if value == "freqs":
            return self._convert(self.freqs, unit, self.converter_freqs)
        raise ValueError(f"Unsupported value for conversion: {value}")

    def use_common_units(self) -> None:
        """Set frequency units to ``cm^-1``."""
        self.freqs_unit = "cm^-1"


def _get_translational_modes(mass: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    massp = storch.safe_sqrt(mass)
    dd = {"device": mass.device, "dtype": mass.dtype}
    tx = einsum("...m,x->...mx", massp, torch.tensor([1, 0, 0], **dd))
    ty = einsum("...m,y->...my", massp, torch.tensor([0, 1, 0], **dd))
    tz = einsum("...m,z->...mz", massp, torch.tensor([0, 0, 1], **dd))
    return tx.ravel(), ty.ravel(), tz.ravel()


def _get_rotational_modes(
    mass: Tensor, positions: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    mpos = positions_rel_com(mass, positions)
    _, paxes = storch.eighb(inertia_moment(mass, mpos, pos_already_com=True))
    paxes = torch.flip(paxes, [-1])
    ex, ey, ez = paxes.mT
    cx, cy, cz = (mpos @ paxes).mT
    mp = storch.safe_sqrt(mass)[..., :, None]
    cx, cy, cz = cx[..., :, None], cy[..., :, None], cz[..., :, None]
    rx = mp * (cy * ez - cz * ey)
    ry = mp * (cz * ex - cx * ez)
    rz = mp * (cx * ey - cy * ex)
    return rx.ravel(), ry.ravel(), rz.ravel()


def vib_analysis(
    numbers: Tensor,
    positions: Tensor,
    hessian: Tensor,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """Compute vibrational frequencies and normal modes from ``hessian``."""
    nat = numbers.shape[-1]
    if hessian.shape == (*numbers.shape[:-1], nat, 3, nat, 3):
        hessian = hessian.reshape(*numbers.shape[:-1], 3 * nat, 3 * nat)
    elif hessian.shape == (*numbers.shape[:-1], 3 * nat, 3 * nat):
        raise ValueError(
            f"Hessian must have shape (..., nat, 3, nat, 3), got {hessian.shape}."
        )

    mass = ATOMIC_MASS(device=hessian.device, dtype=hessian.dtype)[numbers]
    invsqrtmass = torch.repeat_interleave(
        storch.safe_reciprocal(storch.safe_sqrt(mass)), 3, dim=-1
    )
    mhess = einsum("...p,...pq,...q->...pq", invsqrtmass, hessian, invsqrtmass)
    h = 0.5 * (mhess + mhess.transpose(-2, -1))

    tr_space: list[Tensor] = []
    if project_translational and nat > 1:
        tr_space.extend(_get_translational_modes(mass))
    if project_rotational and nat > 1:
        rot = _get_rotational_modes(mass, positions)
        tr_space.extend(
            rot[:-1] if bool(is_linear(numbers, positions).all()) else rot
        )

    if tr_space:
        q, _ = qr(torch.vstack(tr_space).T)
        proj = (
            torch.eye(3 * nat, device=hessian.device, dtype=hessian.dtype)
            - q @ q.mT
        )
        w, v = storch.eighb(proj)
        bvec = v[..., :, w > LINDEP_THRESHOLD]
        if bvec.shape[-1] == 0:
            raise RuntimeError(
                f"Internal-coordinate projection matrix is empty (shape: {bvec.shape})."
            )
        force_const_au, sub_mode = storch.eighb(bvec.mT @ h @ bvec)
        mode = bvec @ sub_mode
    else:
        force_const_au, mode = storch.eighb(h)

    freqs_au = torch.sqrt(torch.abs(force_const_au)) * torch.sign(
        force_const_au
    )
    return VibResult(freqs_au, einsum("...i,...ij->...ij", invsqrtmass, mode))
