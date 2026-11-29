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
"""
Public SCF convergers, variables, and differentiation policies.

Example
-------
>>> from dxtb.config import Config
>>> config = Config.create(mixer="broyden", differentiation="implicit")
>>> config.scf.variable.value
'potential'
"""

from __future__ import annotations

from dxtb._src.calculators.config.scf import (
    SCFConvergenceProfile,
    SCFDifferentiation,
)
from dxtb._src.scf.anderson import (
    AndersonConverger,
    AndersonConvergerSettings,
)
from dxtb._src.scf.broyden import (
    BroydenConverger,
    BroydenConvergerSettings,
)
from dxtb._src.scf.cdiis import CDIISConverger, CDIISConvergerSettings
from dxtb._src.scf.converger import LinearConverger
from dxtb._src.scf.problem import SCFVariable

SimpleConverger = LinearConverger

__all__ = [
    "AndersonConverger",
    "AndersonConvergerSettings",
    "BroydenConverger",
    "BroydenConvergerSettings",
    "CDIISConverger",
    "CDIISConvergerSettings",
    "LinearConverger",
    "SCFConvergenceProfile",
    "SCFDifferentiation",
    "SCFVariable",
    "SimpleConverger",
]
