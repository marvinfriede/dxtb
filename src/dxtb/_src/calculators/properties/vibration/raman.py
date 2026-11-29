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
"""Raman activities, depolarization ratios, and result container."""

from __future__ import annotations

import torch
from tad_mctc import storch
from tad_mctc.math import einsum
from tad_mctc.units import AU2AA4AMU

from dxtb._src.typing import Any, Literal, NoReturn, Tensor

from .result import BaseResult

__all__ = ["RamanResult", "raman_ints_depol"]


class RamanResult(BaseResult):
    """Vibrational frequencies, Raman activities, and depolarization ratios."""

    converter_ints: dict[str, float] = {"a.u.": 1.0, "A^4/amu": AU2AA4AMU}
    __slots__ = ["_ints", "_ints_unit", "_depol", "_depol_unit"]

    def __init__(
        self,
        freqs: Tensor,
        ints: Tensor,
        depol: Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            freqs=freqs,
            device=freqs.device if device is None else device,
            dtype=freqs.dtype if dtype is None else dtype,
        )
        self._ints = ints
        self._ints_unit = "a.u."
        self._depol = depol
        self._depol_unit = None

    @property
    def ints(self) -> Tensor:
        return self._ints * self.converter_ints[self._ints_unit]

    @ints.setter
    def ints(self, *_: Any) -> NoReturn:
        raise RuntimeError("Setting Raman intensities is not supported.")

    @property
    def ints_unit(self) -> str:
        return self._ints_unit

    @ints_unit.setter
    def ints_unit(self, value: str) -> None:
        if value not in self.converter_ints:
            raise ValueError(f"Unsupported intensity unit: {value}")
        self._ints_unit = value

    @property
    def depol(self) -> Tensor:
        return self._depol

    @depol.setter
    def depol(self, *_: Any) -> NoReturn:
        raise RuntimeError("Setting depolarization ratios is not supported.")

    @property
    def depol_unit(self) -> None:
        return self._depol_unit

    @depol_unit.setter
    def depol_unit(self, *_: Any) -> NoReturn:
        raise RuntimeError("The depolarization ratios are unitless.")

    def to_unit(
        self, value: Literal["freqs", "ints", "depol"], unit: str
    ) -> Tensor:
        """Convert ``freqs`` or ``ints`` to ``unit``."""
        if value == "freqs":
            return self._convert(self.freqs, unit, self.converter_freqs)
        if value == "ints":
            return self._convert(self.ints, unit, self.converter_ints)
        if value == "depol":
            raise NotImplementedError("Depolarization ratio is unitless.")
        raise ValueError(f"Unsupported value for conversion: {value}")

    def use_common_units(self) -> None:
        """Set common units (``cm^-1`` and ``A^4/amu``)."""
        self.freqs_unit = "cm^-1"
        self.ints_unit = "A^4/amu"


def raman_ints_depol(da_dr: Tensor, modes: Tensor) -> tuple[Tensor, Tensor]:
    """Compute static Raman activities and depolarization ratios."""
    da_dq = da_dr.reshape(*modes.shape[:-2], 3, 3, -1) @ modes
    a = einsum("...iij->...j", da_dq)
    a2 = a * a
    g = (
        (da_dq[..., 0, 0, :] - da_dq[..., 1, 1, :]) ** 2
        + (da_dq[..., 0, 0, :] - da_dq[..., 2, 2, :]) ** 2
        + (da_dq[..., 2, 2, :] - da_dq[..., 1, 1, :]) ** 2
        + 6.0
        * (
            da_dq[..., 0, 1, :] ** 2
            + da_dq[..., 1, 2, :] ** 2
            + da_dq[..., 2, 0, :] ** 2
        )
    )
    ints = 5.0 * a2 + 3.5 * g
    depol = torch.where(
        a2 > 1e-8,
        storch.safe_divide(1.5 * g, 5.0 * a2 + 2.0 * g),
        torch.tensor(0.0, device=a.device, dtype=a.dtype),
    )
    return ints, depol
