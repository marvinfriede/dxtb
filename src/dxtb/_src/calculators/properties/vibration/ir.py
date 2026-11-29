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
"""IR intensities and result container."""

from __future__ import annotations

import torch
from tad_mctc.math import einsum
from tad_mctc.units import AU2KMMOL

from dxtb._src.typing import Any, Literal, NoReturn, Tensor

from .result import BaseResult

__all__ = ["IRResult", "ir_ints"]


class IRResult(BaseResult):
    """Vibrational frequencies and IR intensities."""

    converter_ints: dict[str, float] = {"a.u.": 1.0, "km/mol": AU2KMMOL}
    __slots__ = ["_ints", "_ints_unit"]

    def __init__(
        self,
        freqs: Tensor,
        ints: Tensor,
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

    @property
    def ints(self) -> Tensor:
        return self._ints * self.converter_ints[self._ints_unit]

    @ints.setter
    def ints(self, *_: Any) -> NoReturn:
        raise RuntimeError("Setting IR intensities is not supported.")

    @property
    def ints_unit(self) -> str:
        return self._ints_unit

    @ints_unit.setter
    def ints_unit(self, value: str) -> None:
        if value not in self.converter_ints:
            raise ValueError(f"Unsupported intensity unit: {value}")
        self._ints_unit = value

    def to_unit(self, value: Literal["freqs", "ints"], unit: str) -> Tensor:
        """Convert ``freqs`` or ``ints`` to ``unit``."""
        if value == "freqs":
            return self._convert(self.freqs, unit, self.converter_freqs)
        if value == "ints":
            return self._convert(self.ints, unit, self.converter_ints)
        raise ValueError(f"Unsupported value for conversion: {value}")

    def use_common_units(self) -> None:
        """Set common units (``cm^-1`` and ``km/mol``)."""
        self.freqs_unit = "cm^-1"
        self.ints_unit = "km/mol"


def ir_ints(dmu_dr: Tensor, modes: Tensor) -> Tensor:
    """Compute IR intensities from ``dmu_dr`` ``(..., 3, nat, 3)`` and ``modes``."""
    dmu_dq = dmu_dr.reshape(*modes.shape[:-2], 3, -1) @ modes
    return einsum("...xf,...xf->...f", dmu_dq, dmu_dq)
