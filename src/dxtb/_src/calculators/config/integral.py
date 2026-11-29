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
"""Immutable integral evaluation configuration."""

from __future__ import annotations

from dataclasses import dataclass

from dxtb._src.constants import defaults, labels

__all__ = ["ConfigIntegrals"]


@dataclass(frozen=True, kw_only=True)
class ConfigIntegrals:
    """Configuration for integral level, cutoff, driver, and algorithm."""

    level: int = defaults.INTLEVEL
    cutoff: float = defaults.INTCUTOFF
    driver: int = defaults.INTDRIVER
    algorithm: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.level, int):
            raise TypeError(
                f"The received integral level (`{self.level}`) is not an integer, "
                f"but {type(self.level)}."
            )
        if not isinstance(self.driver, int):
            raise TypeError(
                "The driver must be of type 'int' (use `ConfigIntegrals.create` "
                f"for strings), got '{type(self.driver)}'."
            )
        if self.driver not in (
            labels.INTDRIVER_LIBCINT,
            labels.INTDRIVER_PYTORCH,
        ):
            raise ValueError(f"Unknown integral driver '{self.driver}'.")
        if self.algorithm is not None:
            if self.algorithm not in labels.INTALGORITHM_CHOICES:
                raise ValueError(
                    f"Unknown integral algorithm '{self.algorithm}'. Choose one of: "
                    f"{', '.join(labels.INTALGORITHM_CHOICES)}."
                )
            if self.driver == labels.INTDRIVER_LIBCINT:
                raise ValueError(
                    "The integral algorithm can only be chosen for the PyTorch "
                    "integral driver, not for `libcint`."
                )

    @classmethod
    def create(
        cls,
        *,
        level: int = defaults.INTLEVEL,
        cutoff: float = defaults.INTCUTOFF,
        driver: str | int = defaults.INTDRIVER,
        algorithm: str | None = None,
    ) -> ConfigIntegrals:
        """Create ``ConfigIntegrals`` from user string or integer input."""
        if isinstance(driver, str):
            low = driver.casefold()
            if low in labels.INTDRIVER_LIBCINT_STRS:
                from dxtb._src.exlibs.available import has_libcint

                if has_libcint is False:
                    raise ValueError(
                        f"Integral driver '{driver}' requested, but the libcint interface is not installed."
                    )
                driver = labels.INTDRIVER_LIBCINT
            elif low in labels.INTDRIVER_PYTORCH_STRS:
                driver = labels.INTDRIVER_PYTORCH
            else:
                raise ValueError(f"Unknown integral driver '{driver}'.")
        elif isinstance(driver, int):
            if driver not in (
                labels.INTDRIVER_LIBCINT,
                labels.INTDRIVER_PYTORCH,
            ):
                raise ValueError(f"Unknown integral driver '{driver}'.")
            if driver == labels.INTDRIVER_LIBCINT:
                from dxtb._src.exlibs.available import has_libcint

                if has_libcint is False:
                    from dxtb import OutputHandler

                    OutputHandler.warn(
                        "The libcint interface is not installed. "
                        "Falling back to the PyTorch driver."
                    )
                    driver = labels.INTDRIVER_PYTORCH
        else:
            raise TypeError(
                f"The driver must be of type 'int' or 'str', got '{type(driver)}'."
            )

        if algorithm is not None:
            if (
                not isinstance(algorithm, str)
                or algorithm.casefold() not in labels.INTALGORITHM_CHOICES
            ):
                raise ValueError(
                    f"Unknown integral algorithm '{algorithm}'. Choose one of: "
                    f"{', '.join(labels.INTALGORITHM_CHOICES)}."
                )
            algorithm = algorithm.casefold()

        return cls(
            level=level, cutoff=cutoff, driver=driver, algorithm=algorithm
        )
