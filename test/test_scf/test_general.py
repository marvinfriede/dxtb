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

from dxtb import GFN1_XTB, Calculator, IndexHelper, scf
from dxtb._src.calculators.singlepoint import build_integral_matrices
from dxtb._src.components.interactions import (
    InteractionList,
    InteractionListCache,
)
from dxtb._src.integral.container import IntegralMatrices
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


def test_scf_solve_rejects_batched_input_and_runs_single_system() -> None:
    """Direct single-System SCF solve rejects batched inputs and runs single Systems."""
    from tad_mctc.batch import pack

    numbers_batch = pack([torch.tensor([1, 1]), torch.tensor([1, 1])])
    positions_batch = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]],
        ],
        dtype=torch.float64,
    )
    calc_batch = Calculator(
        numbers_batch,
        GFN1_XTB,
        dtype=torch.float64,
        opts={
            "verbosity": 0,
            **scf_options("linear"),
            "maxiter": 5,
        },
        batch_mode=2,
    )
    charge_batch = torch.zeros((2, 1), dtype=torch.float64)
    spin_batch = torch.zeros_like(charge_batch)
    ihelp_batch = IndexHelper.from_numbers(
        numbers_batch, GFN1_XTB, batch_mode=2
    )
    nao_b = ihelp_batch.nao
    nus_b = int(ihelp_batch.unique_angular.shape[-1])
    integrals_batch = IntegralMatrices(
        hcore=torch.zeros((2, nao_b, nao_b), dtype=torch.float64),
        overlap=torch.eye(nao_b, dtype=torch.float64).expand(2, nao_b, nao_b),
    )
    refocc_batch = torch.ones((2, nus_b), dtype=torch.float64)
    with pytest.raises(
        NotImplementedError,
        match="single-System SCF only",
    ):
        solve(
            numbers_batch,
            positions_batch,
            charge_batch,
            spin_batch,
            InteractionList(),
            InteractionListCache(),
            ihelp_batch,
            calc_batch.opts.scf,
            integrals_batch,
            refocc_batch,
        )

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
    integrals_single, refocc_single = build_integral_matrices(
        calc_single.system.integral_setup,
        calc_single.system.h0_setup,
        calc_single.system.ihelp,
        positions_single,
        charge_single,
    )
    cache_single = calc_single.interactions.get_cache(
        numbers=numbers_single,
        positions=positions_single,
        ihelp=calc_single.ihelp,
    )
    solved = solve(
        numbers_single,
        positions_single,
        charge_single,
        spin_single,
        calc_single.interactions,
        cache_single,
        calc_single.ihelp,
        calc_single.opts.scf,
        integrals_single,
        refocc_single,
    )
    ref_result = calc_single.singlepoint(positions_single)
    assert ref_result.charges is not None
    torch.testing.assert_close(
        solved.charges.mono, ref_result.charges.mono, atol=1e-10, rtol=1e-10
    )
