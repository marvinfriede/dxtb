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
"""Base result container for vibrational analysis."""

from __future__ import annotations

import torch
from tad_mctc.units import AU2RCM

from dxtb._src.typing import Generator, NoReturn, PathLike, Tensor, TensorLike
from dxtb._src.utils.misc import get_all_slots

__all__ = ["BaseResult"]


class BaseResult(TensorLike):
    """Base class for vibrational analysis results storing frequencies in a.u."""

    converter_freqs: dict[str, float] = {"a.u.": 1.0, "cm^-1": AU2RCM}
    __slots__ = ["_freqs", "_freqs_unit"]

    def __init__(
        self,
        freqs: Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            device=freqs.device if device is None else device,
            dtype=freqs.dtype if dtype is None else dtype,
        )
        self._freqs = freqs
        self._freqs_unit = "a.u."

    @property
    def freqs(self) -> Tensor:
        return self._freqs * self.converter_freqs[self.freqs_unit]

    @freqs.setter
    def freqs(self, *_) -> NoReturn:
        raise RuntimeError("Setting frequencies is not supported.")

    @property
    def freqs_unit(self) -> str:
        return self._freqs_unit

    @freqs_unit.setter
    def freqs_unit(self, value: str) -> None:
        if value not in self.converter_freqs:
            raise ValueError(f"Unsupported frequency unit: {value}")
        self._freqs_unit = value

    def _convert(
        self, value: Tensor, unit: str, converter: dict[str, float]
    ) -> Tensor:
        if unit not in converter:
            raise ValueError(f"Unsupported unit for conversion: {unit}")
        return value * converter[unit]

    def save_prop_to_pt(
        self, prop: str, filepath: PathLike | None = None
    ) -> None:
        """Save property ``prop`` to a PyTorch ``.pt`` file."""
        slots = get_all_slots(self)
        if prop not in slots and prop not in [s[1:] for s in slots]:
            raise ValueError(f"Invalid property: {prop}")
        if filepath is None:
            name = self.__class__.__name__.casefold().replace("result", "")
            filepath = f"{name}-{prop.replace('_', '')}.pt"
        torch.save(self[prop].detach(), filepath)

    def save_all_to_pt(self, filepaths: list[PathLike] | None = None) -> None:
        """Save all tensor properties to PyTorch ``.pt`` files."""
        slots = get_all_slots(self)
        paths = [None] * len(slots) if filepaths is None else filepaths
        for prop, path in zip(slots, paths):
            if "unit" not in prop:
                self.save_prop_to_pt(prop, path)

    def __iter__(self) -> Generator[Tensor, None, None]:
        return iter(
            getattr(self, s) for s in get_all_slots(self) if "unit" not in s
        )

    def __getitem__(self, key: str) -> Tensor:
        if isinstance(getattr(self.__class__, key, None), property):
            return getattr(self, key)
        slots = get_all_slots(self)
        k = key if key in slots else f"_{key}"
        if k in slots:
            return getattr(self, k)
        raise KeyError(
            f"Invalid key: '{k}'. Possible keys: '{', '.join(slots)}'."
        )

    def __str__(self) -> str:  # pragma: no cover
        parts = []
        for s in get_all_slots(self):
            attr = getattr(self, s)
            parts.append(
                f"{s.lstrip('_')}: {attr if 'unit' in s else attr.shape}"
            )
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)
