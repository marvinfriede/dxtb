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
General tests for SCF setup.
"""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN1_XTB, Calculator, scf
from dxtb._src.calculators.singlepoint import (
    _build_entries,
    build_integral_matrices,
)
from dxtb._src.scf.iterator import solve
from dxtb.config import ConfigSCF

from ..utils import scf_options


def test_invalid_public_mixer_and_differentiation_are_rejected() -> None:
    """The public API validates named mixer and derivative policy values."""
    with pytest.raises(ValueError, match="Unknown SCF mixer"):
        ConfigSCF.create(mixer="fail")
    with pytest.raises(TypeError):
        ConfigSCF.create(strategy="fail")  # type: ignore[call-arg]
    with pytest.raises(
        ValueError, match="implicit.*unrolled|unrolled.*implicit"
    ):
        ConfigSCF.create(differentiation="single-shot")


def test_legacy_mixer_constructor_validates_mixer_type() -> None:
    """Arbitrary non-converger objects are rejected by ConfigSCF."""
    with pytest.raises(TypeError):
        ConfigSCF(mixer=object())  # type: ignore[arg-type]


def test_scf_solve_runs_single_system() -> None:
    """Direct single-System SCF solve matches the Calculator charges."""
    numbers_single = torch.tensor([8, 1, 1])
    positions_single = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]],
        dtype=torch.float64,
    )
    calc_single = Calculator(
        numbers_single,
        GFN1_XTB,
        dtype=torch.float64,
        opts={
            "verbosity": 0,
            **scf_options("anderson", "charge"),
            "maxiter": 30,
        },
    )
    charge_single = torch.zeros((1,), dtype=torch.float64)
    spin_single = torch.zeros_like(charge_single)
    integrals_single = build_integral_matrices(
        calc_single.system.integral_setup,
        calc_single.system.h0_setup,
        calc_single.system.ihelp,
        positions_single,
        charge_single,
    )
    entries = _build_entries(calc_single.system, positions_single, None, None)
    assert calc_single.system.refocc is not None
    solved = solve(
        numbers_single,
        positions_single,
        charge_single,
        spin_single,
        entries,
        calc_single.ihelp,
        calc_single.opts.scf,
        integrals_single,
        calc_single.system.refocc,
    )
    ref_result = calc_single.singlepoint(positions_single)
    assert ref_result.charges is not None
    torch.testing.assert_close(
        solved.charges.mono, ref_result.charges.mono, atol=1e-10, rtol=1e-10
    )
