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
Calculators: GFN
================

Calculators for the geometry, frequency, and noncovalent interaction (GFN)
extended tight-binding models: the non-self-consistent GFN0-xTB and the
self-consistent GFN1-xTB and GFN2-xTB.

Each one is a thin wrapper around :class:`~dxtb.Calculator` with the
respective parametrization passed in as default. All keyword arguments are
forwarded; the constructor is in ``src/dxtb/_src/calculators/types/base.py``.
"""

from __future__ import annotations

from typing import Any

from tad_mctc.typing import Tensor

from .base import Calculator

__all__ = ["GFN0Calculator", "GFN1Calculator", "GFN2Calculator"]


class GFN0Calculator(Calculator):
    """
    Calculator for the non-self-consistent GFN0-xTB method.

    This is a simple wrapper around the :class:`~dxtb.Calculator` class with
    the :data:`~dxtb.GFN0_XTB` parameters passed in as defaults.
    """

    def __init__(self, numbers: Tensor, **kwargs: Any) -> None:
        # pylint: disable=import-outside-toplevel
        from dxtb import GFN0_XTB

        super().__init__(numbers, GFN0_XTB, **kwargs)


class GFN1Calculator(Calculator):
    """
    Calculator for the GFN1-xTB method.

    This is a simple wrapper around the :class:`~dxtb.Calculator` class with
    the :data:`~dxtb.GFN1_XTB` parameters passed in as defaults.
    """

    def __init__(self, numbers: Tensor, **kwargs: Any) -> None:
        # pylint: disable=import-outside-toplevel
        from dxtb import GFN1_XTB

        super().__init__(numbers, GFN1_XTB, **kwargs)


class GFN2Calculator(Calculator):
    """
    Calculator for the GFN2-xTB method.

    This is a simple wrapper around the :class:`~dxtb.Calculator` class with
    the :data:`~dxtb.GFN2_XTB` parameters passed in as defaults.
    """

    def __init__(self, numbers: Tensor, **kwargs: Any) -> None:
        # pylint: disable=import-outside-toplevel
        from dxtb import GFN2_XTB

        super().__init__(numbers, GFN2_XTB, **kwargs)
