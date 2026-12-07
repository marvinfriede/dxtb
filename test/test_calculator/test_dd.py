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
Test Calculator dtype and device consistency.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.typing import MockTensor, Tensor

from dxtb import GFN0_XTB, GFN1_XTB, Calculator, labels


def test_fail_dtype() -> None:
    dd = {"dtype": torch.float64}
    numbers = torch.tensor([3, 1])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], **dd)
    charge = torch.tensor(0.0, **dd)
    spin = torch.tensor(0.0, **dd)

    # The parametrization, and hence the Calculator, defaults to float64.
    calc = Calculator(numbers, GFN1_XTB, opts={"verbosity": 0})

    # same dtype works
    e = calc.get_energy(positions, charge, spin)
    assert isinstance(e, Tensor)

    with pytest.raises(DtypeError):
        calc.get_energy(positions.type(torch.float), charge, spin)

    with pytest.raises(DtypeError):
        calc.get_energy(positions, charge.type(torch.float), spin)

    with pytest.raises(DtypeError):
        calc.get_energy(positions, charge, spin.type(torch.float))


def test_fail_device() -> None:
    numbers = torch.tensor([3, 1])

    _positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    _charge = torch.tensor(0.0)
    _spin = torch.tensor(0.0)

    calc = Calculator(
        numbers, GFN1_XTB, opts={"verbosity": 0}, dtype=torch.float
    )

    # same device works
    e = calc.get_energy(_positions, _charge, _spin)
    assert isinstance(e, Tensor)

    with pytest.raises(DeviceError):
        positions = MockTensor(_positions)
        positions.device = torch.device("cuda")
        calc.get_energy(positions, _charge, _spin)

    with pytest.raises(DeviceError):
        charge = MockTensor(_charge)
        charge.device = torch.device("cuda")
        calc.get_energy(_positions, charge, _spin)

    with pytest.raises(DeviceError):
        spin = MockTensor(_spin)
        spin.device = torch.device("cuda")
        calc.get_energy(_positions, _charge, spin)


@pytest.mark.parametrize("batched", [False, True], ids=["1d", "2d"])
@pytest.mark.parametrize(
    ("bad_dtype", "expected_exc"),
    [
        (torch.float32, DtypeError),
        (torch.int64, DtypeError),
        (torch.bool, TypeError),
        (torch.complex128, TypeError),
    ],
    ids=["float32", "int64", "bool", "complex128"],
)
def test_autograd_rejects_invalid_field_and_field_grad(
    batched: bool, bad_dtype: torch.dtype, expected_exc: type[Exception]
) -> None:
    """AutogradCalculator rejects invalid field and field_grad dtypes."""
    pos1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64)
    if batched:
        numbers = torch.tensor([[1, 1], [1, 1]])
        positions = torch.stack([pos1, pos1 * 1.05])
        f_shape, fg_shape = (2, 3), (2, 3, 3)
    else:
        numbers = torch.tensor([1, 1])
        positions = pos1
        f_shape, fg_shape = (3,), (3, 3)

    calc = Calculator(
        numbers,
        GFN1_XTB,
        dtype=torch.float64,
        opts={
            "verbosity": 0,
            "int_driver": "pytorch",
            "int_level": labels.INTLEVEL_QUADRUPOLE,
        },
    )

    with pytest.raises(expected_exc):
        calc.dipole(positions, field=torch.zeros(f_shape, dtype=bad_dtype))

    with pytest.raises(expected_exc):
        calc.quadrupole(
            positions, field_grad=torch.zeros(fg_shape, dtype=bad_dtype)
        )


def test_autograd_rejects_invalid_field_type_and_device() -> None:
    """AutogradCalculator and System reject non-Tensor and wrong-device fields."""
    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    calc = Calculator(
        numbers,
        GFN1_XTB,
        dtype=torch.float64,
        opts={
            "verbosity": 0,
            "int_driver": "pytorch",
            "int_level": labels.INTLEVEL_QUADRUPOLE,
        },
    )

    with pytest.raises(TypeError):
        calc.dipole(positions, field=[0.0, 0.0, 0.0])  # type: ignore[arg-type]

    with pytest.raises(DeviceError):
        calc.dipole(
            positions, field=torch.empty(3, device="meta", dtype=torch.float64)
        )

    with pytest.raises(DtypeError):
        calc.system.dipole(positions, field=torch.zeros(3, dtype=torch.float32))

    with pytest.raises(DtypeError):
        calc.system.quadrupole(
            positions, field_grad=torch.zeros((3, 3), dtype=torch.float32)
        )


@pytest.mark.parametrize(
    ("par", "opts"),
    [
        (
            GFN1_XTB,
            {
                "verbosity": 0,
                "int_driver": "pytorch",
                "differentiation": "unrolled",
            },
        ),
        (GFN0_XTB, {"verbosity": 0, "int_driver": "pytorch"}),
    ],
    ids=["unrolled", "gfn0"],
)
@pytest.mark.parametrize("batched", [False, True], ids=["1d", "2d"])
def test_autograd_rejects_invalid_positions_before_ad(
    par, opts: dict[str, object], batched: bool
) -> None:
    """Non-fast AD paths reject non-floating/list positions with DtypeError/TypeError."""
    pos1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64)
    if batched:
        numbers = torch.tensor([[1, 1], [1, 1]])
        positions = torch.stack([pos1, pos1 * 1.05])
    else:
        numbers = torch.tensor([1, 1])
        positions = pos1

    calc = Calculator(numbers, par, dtype=torch.float64, opts=opts)

    with pytest.raises(DtypeError):
        calc.forces(positions.to(torch.int64))

    with pytest.raises(TypeError):
        calc.forces(positions.to(torch.bool))

    with pytest.raises(TypeError):
        calc.forces(positions.to(torch.complex128))

    with pytest.raises(DeviceError):
        calc.forces(positions.to("meta"))

    if not batched:
        with pytest.raises(TypeError):
            calc.forces([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])  # type: ignore[arg-type]
