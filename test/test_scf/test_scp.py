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
Test for SCF.
Reference values obtained with tblite 0.2.1 disabling repulsion and dispersion.
"""

from __future__ import annotations

from math import sqrt

import pytest
import torch
from tad_mctc.batch import pack
from tad_mctc.typing import DD

from dxtb import Calculator

from ..conftest import DEVICE
from ..utils import get_param_module, scf_options
from .samples import samples

opts = {
    "verbosity": 0,
    "maxiter": 300,
    "differentiation": "unrolled",
    **scf_options("anderson", "potential"),
}


def single(
    dtype: torch.dtype,
    name: str,
    converger: str,
    tol: float,
    variable: str,
    differentiation: str,
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = sample["egfn1"].to(**dd)
    charges = torch.tensor(0.0, **dd)

    options = dict(
        opts,
        **{
            "damp": 0.05 if converger == "linear" else 0.4,
            **scf_options(converger, variable),
            "differentiation": differentiation,
            "x_atol": tol,
            "int_driver": "pytorch",
        },
    )
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(positions, charges)
    res = result.scf.sum(-1)
    torch.testing.assert_close(res.cpu(), ref.cpu(), atol=tol, rtol=tol)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["LiH"])
@pytest.mark.parametrize("converger", ["anderson", "linear"])
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize("differentiation", ["unrolled"])
def test_single(
    dtype: torch.dtype,
    name: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 50
    single(dtype, name, converger, tol, variable, differentiation)


# Every SCF variable with both convergers on a medium-sized system (the small
# systems and float32 are covered by `test_single`).
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name", ["LYS_xao"])
@pytest.mark.parametrize("converger", ["anderson", "linear"])
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize("differentiation", ["unrolled"])
def test_single_medium(
    dtype: torch.dtype,
    name: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    """Test a few larger system."""
    tol = sqrt(torch.finfo(dtype).eps) * 50
    single(dtype, name, converger, tol, variable, differentiation)


# All SCF variables on a large system in single precision.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float])
@pytest.mark.parametrize("name", ["C60"])
@pytest.mark.parametrize("converger", ["anderson"])
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize("differentiation", ["unrolled"])
def test_single_large(
    dtype: torch.dtype,
    name: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 50
    single(dtype, name, converger, tol, variable, differentiation)


def batched(
    dtype: torch.dtype,
    name1: str,
    name2: str,
    converger: str,
    variable: str,
    differentiation: str,
    tol: float,
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    sample = samples[name1], samples[name2]
    numbers = pack(
        (
            sample[0]["numbers"].to(DEVICE),
            sample[1]["numbers"].to(DEVICE),
        )
    )
    positions = pack(
        (
            sample[0]["positions"].to(**dd),
            sample[1]["positions"].to(**dd),
        )
    )
    ref = pack(
        (
            sample[0]["egfn1"].to(**dd),
            sample[1]["egfn1"].to(**dd),
        )
    )
    charges = torch.tensor([0.0, 0.0], **dd)

    options = dict(
        opts,
        **{
            "damp": 0.05 if converger == "linear" else 0.4,
            **scf_options(converger, variable),
            "differentiation": differentiation,
            "x_atol": tol,
        },
    )
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(positions, charges)
    res = result.scf.sum(-1)
    torch.testing.assert_close(res.cpu(), ref.cpu(), atol=tol, rtol=tol)


# Unrolled (full gradient tracking) runs are not combined with Broyden. The
# linear converger runs in `test_batch_no_padding`.
converger_differentiations = [
    (converger, differentiation)
    for differentiation in ["unrolled", "implicit"]
    for converger in ["anderson", "broyden"]
    if not (differentiation == "unrolled" and converger == "broyden")
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", ["LiH"])
@pytest.mark.parametrize("name2", ["SiH4"])  # padding
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize(
    "converger, differentiation", converger_differentiations
)
def test_batch(
    dtype: torch.dtype,
    name1: str,
    name2: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 50
    batched(dtype, name1, name2, converger, variable, differentiation, tol)


# A batch of identical molecules (no padding) only needs every converger and
# SCF variable once; the full grid runs with padding in `test_batch`.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name1", ["LiH"])
@pytest.mark.parametrize("name2", ["LiH"])
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize("converger", ["anderson", "broyden", "linear"])
@pytest.mark.parametrize("differentiation", ["implicit"])
def test_batch_no_padding(
    dtype: torch.dtype,
    name1: str,
    name2: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 50
    batched(dtype, name1, name2, converger, variable, differentiation, tol)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", ["H2"])
@pytest.mark.parametrize("name2", ["LiH"])
@pytest.mark.parametrize("name3", ["SiH4"])
@pytest.mark.parametrize("converger", ["anderson"])
@pytest.mark.parametrize("variable", ["charge", "potential", "fock"])
@pytest.mark.parametrize("differentiation", ["unrolled"])
def test_batch_three(
    dtype: torch.dtype,
    name1: str,
    name2: str,
    name3: str,
    converger: str,
    variable: str,
    differentiation: str,
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 50
    dd: DD = {"device": DEVICE, "dtype": dtype}

    sample = samples[name1], samples[name2], samples[name3]
    numbers = pack(
        (
            sample[0]["numbers"].to(DEVICE),
            sample[1]["numbers"].to(DEVICE),
            sample[2]["numbers"].to(DEVICE),
        )
    )
    positions = pack(
        (
            sample[0]["positions"].to(**dd),
            sample[1]["positions"].to(**dd),
            sample[2]["positions"].to(**dd),
        )
    )
    ref = pack(
        (
            sample[0]["egfn1"].to(**dd),
            sample[1]["egfn1"].to(**dd),
            sample[2]["egfn1"].to(**dd),
        )
    )
    charges = torch.tensor([0.0, 0.0, 0.0], **dd)

    options = dict(
        opts,
        **{
            "damp": 0.1 if converger == "linear" else 0.4,
            **scf_options(converger, variable),
            "differentiation": differentiation,
            "x_atol": tol,
        },
    )
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(positions, charges)
    torch.testing.assert_close(
        result.scf.sum(-1).cpu(), ref.cpu(), atol=tol, rtol=0.0
    )
