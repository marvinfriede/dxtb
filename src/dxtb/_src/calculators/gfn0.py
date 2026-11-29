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
"""Calculator for the non-self-consistent GFN0-xTB method."""

from __future__ import annotations

from dxtb._src.typing import Any, Tensor

from .base import Calculator

__all__ = ["GFN0Calculator"]


class GFN0Calculator(Calculator):
    """Calculator for the non-self-consistent GFN0-xTB method."""

    def __init__(self, numbers: Tensor, **kwargs: Any) -> None:
        from dxtb import GFN0_XTB

        super().__init__(numbers, GFN0_XTB, **kwargs)
