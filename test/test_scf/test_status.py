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
"""Test the SCF failure status bitmask."""

from __future__ import annotations

import pytest
import torch
from torch.utils import _pytree

from dxtb import GFN0_XTB, GFN1_XTB, Calculator, labels
from dxtb._src.calculators.result import Result
from dxtb._src.scf import solver
from dxtb._src.scf.status import SCFStatus, scf_status, spin_status

from ..conftest import DEVICE

_T = torch.tensor(True, device=DEVICE)
_F = torch.tensor(False, device=DEVICE)


def _code(c: int) -> torch.Tensor:
    return torch.tensor(c, dtype=torch.int64, device=DEVICE)


def _positions() -> torch.Tensor:
    return torch.tensor(
        [[0.0, 0.0, -0.74], [-1.43, 0.0, 0.37], [1.43, 0.0, 0.37]],
        dtype=torch.double,
        device=DEVICE,
    )


def _calc(**opts) -> Calculator:
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    return Calculator(
        numbers,
        GFN1_XTB,
        opts={"verbosity": 0, **opts},
        dtype=torch.double,
        device=DEVICE,
    )


@pytest.mark.parametrize(
    "code, bit",
    [
        (
            solver.FERMI_FAILURE_INVALID_TEMPERATURE,
            SCFStatus.INVALID_TEMPERATURE,
        ),
        (solver.FERMI_FAILURE_TOO_MANY_ELECTRONS, SCFStatus.TOO_MANY_ELECTRONS),
        (solver.FERMI_FAILURE_NONCONVERGENCE, SCFStatus.FERMI_NOT_CONVERGED),
        (solver.FERMI_FAILURE_ELECTRON_COUNT, SCFStatus.FERMI_ELECTRON_COUNT),
    ],
)
def test_fermi_code_maps_to_its_bit(code: int, bit: SCFStatus) -> None:
    status = scf_status(converged=_T, fermi_code=_code(code))
    assert int(status) == bit


def test_bits() -> None:
    assert int(scf_status(converged=_T, fermi_code=_code(0))) == SCFStatus.OK
    assert (
        int(scf_status(converged=_F, fermi_code=_code(0)))
        == SCFStatus.NOT_CONVERGED
    )
    status = scf_status(
        converged=_T, fermi_code=_code(0), electron_count_ok=_F, finite=_F
    )
    assert int(status) == SCFStatus.ELECTRON_COUNT | SCFStatus.NON_FINITE


@pytest.mark.parametrize(
    "code, non_finite",
    [
        # no Fermi failure: the lane stopped on a non-finite candidate
        (0, True),
        # a recoverable Fermi failure earlier does not hide the termination
        (solver.FERMI_FAILURE_NONCONVERGENCE, True),
        (solver.FERMI_FAILURE_ELECTRON_COUNT, True),
        # a terminal Fermi code is the reason for the termination
        (solver.FERMI_FAILURE_INVALID_TEMPERATURE, False),
        (solver.FERMI_FAILURE_TOO_MANY_ELECTRONS, False),
    ],
)
def test_terminal_failure(code: int, non_finite: bool) -> None:
    status = scf_status(
        converged=_F, fermi_code=_code(code), terminal_failed=_T
    )
    assert bool(int(status) & SCFStatus.NON_FINITE) is non_finite
    assert int(status) & SCFStatus.NOT_CONVERGED


@pytest.mark.parametrize(
    "nel, uhf, bad",
    [
        (10.0, 0.0, False),
        (10.0, 1.0, True),
        (9.0, 1.0, False),
        (3.0, 5.0, True),
    ],
)
def test_spin_status(nel: float, uhf: float, bad: bool) -> None:
    dd = {"dtype": torch.double, "device": DEVICE}
    bit = spin_status(torch.tensor([nel], **dd), torch.tensor([uhf], **dd))
    assert int(bit) == (SCFStatus.SPIN_MISMATCH if bad else SCFStatus.OK)


@pytest.mark.parametrize("differentiation", ["implicit", "unrolled"])
def test_converged_system(differentiation: str) -> None:
    res = _calc(differentiation=differentiation).system.singlepoint(
        _positions()
    )
    assert res.status is not None
    assert res.status.dtype == torch.int64 and res.status.shape == ()
    assert int(res.status) == SCFStatus.OK
    assert bool(res.converged)


def test_not_converged_and_spin_mismatch() -> None:
    calc = _calc(differentiation="unrolled", maxiter=1, x_atol=0.0)
    res = calc.system.singlepoint(_positions(), spin=1)
    assert res.status is not None
    assert int(res.status) == SCFStatus.NOT_CONVERGED | SCFStatus.SPIN_MISMATCH


def test_one_shot() -> None:
    res = _calc(differentiation="unrolled", maxiter=0).system.singlepoint(
        _positions()
    )
    assert res.status is not None
    assert int(res.status) & SCFStatus.NOT_CONVERGED


@pytest.mark.parametrize(
    "par, maxiter, expected",
    [
        # the terminal Fermi code stops the lane without setting NON_FINITE
        (
            GFN1_XTB,
            0,
            SCFStatus.NOT_CONVERGED
            | SCFStatus.TOO_MANY_ELECTRONS
            | SCFStatus.ELECTRON_COUNT,
        ),
        (
            GFN1_XTB,
            5,
            SCFStatus.NOT_CONVERGED
            | SCFStatus.TOO_MANY_ELECTRONS
            | SCFStatus.ELECTRON_COUNT,
        ),
        # non-iterative route: no outer convergence to establish
        (GFN0_XTB, 5, SCFStatus.TOO_MANY_ELECTRONS),
    ],
)
def test_too_many_electrons(par, maxiter: int, expected: SCFStatus) -> None:
    numbers = torch.tensor([1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.double, device=DEVICE
    )
    calc = Calculator(
        numbers,
        par,
        opts={
            "verbosity": 0,
            "differentiation": "unrolled",
            "maxiter": maxiter,
        },
        dtype=torch.double,
        device=DEVICE,
    )
    res = calc.system.singlepoint(positions, chrg=-7.0)
    assert res.status is not None
    assert int(res.status) == expected


def test_excluded_scf_has_no_status() -> None:
    res = _calc(exclude="scf").singlepoint(_positions())
    assert res.status is None


def test_pack_and_pytree() -> None:
    numbers = torch.tensor([[8, 1, 1], [1, 1, 0]], device=DEVICE)
    pos = _positions()
    h2 = torch.cat([pos[1:], pos.new_zeros((1, 3))])
    calc = Calculator(
        numbers,
        GFN1_XTB,
        opts={"verbosity": 0, "int_level": labels.INTLEVEL_HCORE},
        dtype=torch.double,
        device=DEVICE,
    )
    res = calc.singlepoint(torch.stack([pos, h2]))
    assert res.status is not None
    assert res.status.shape == (2,) and res.status.dtype == torch.int64
    assert (res.status == SCFStatus.OK).all()

    leaves, spec = _pytree.tree_flatten(res)
    back = _pytree.tree_unflatten(leaves, spec)
    assert isinstance(back, Result)
    assert back.status is not None
    assert torch.equal(back.status, res.status)
