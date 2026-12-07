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
Test for SCF with charged samples.
Reference values obtained with tblite 0.2.1 disabling repulsion and dispersion.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import pytest
import torch
from tad_mctc.typing import DD

from dxtb import Calculator
from dxtb._src.integral.driver.libcint.available import has_libcint

from ..conftest import DEVICE
from ..utils import get_param_module, load_from_npz, scf_options
from .samples_charged import samples

opts = {
    "verbosity": 0,
    "differentiation": "implicit",
    **scf_options("anderson", "potential"),
}

ref_grad = np.load("test/test_scf/grad.npz")


def single(dtype: torch.dtype, name: str, gfn: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = sqrt(torch.finfo(dtype).eps) * 10

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = sample[f"e{gfn}"]
    chrg = sample["charge"].to(**dd)

    par = get_param_module(gfn, **dd)

    calc = Calculator(numbers, par, opts=opts, **dd)
    results = calc.singlepoint(positions, chrg)
    res = results.scf.sum(-1)

    torch.testing.assert_close(
        res.cpu(), ref.cpu(), atol=tol, rtol=tol, check_dtype=False
    )


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize(
    "name", ["Ag2Cl22-", "Al3+Ar6", "AD7en+", "C2H4F+", "ZnOOH-"]
)
def test_single_gfn1(dtype: torch.dtype, name: str) -> None:
    single(dtype, name, "gfn1")


@pytest.mark.skipif(not has_libcint, reason="libcint not available")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize(
    "name", ["Ag2Cl22-", "Al3+Ar6", "AD7en+", "C2H4F+", "ZnOOH-"]
)
def test_single_gfn2(dtype: torch.dtype, name: str) -> None:
    single(dtype, name, "gfn2")


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize(
    "name", ["Ag2Cl22-", "Al3+Ar6", "AD7en+", "C2H4F+", "ZnOOH-"]
)
def test_single_gfn0(dtype: torch.dtype, name: str) -> None:
    single(dtype, name, "gfn0")


@pytest.mark.grad
@pytest.mark.parametrize("dtype", [torch.float])
@pytest.mark.parametrize("name", ["Ag2Cl22-", "Al3+Ar6", "C2H4F+", "ZnOOH-"])
def test_grad(dtype: torch.dtype, name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    tol = sqrt(torch.finfo(dtype).eps) * 10

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd).detach()
    pos = positions.clone().requires_grad_(True)
    chrg = sample["charge"].to(**dd)

    # Values obtain with tblite 0.2.1 disabling repulsion and dispersion
    ref = load_from_npz(ref_grad, name, dtype)

    options = dict(
        opts,
        **{
            "exclude": ["rep", "disp", "hal"],
            "maxiter": 50,
            "x_atol": 1.0e-5,
        },
    )
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )
    result = calc.singlepoint(pos, chrg)
    energy = result.scf.sum(-1)

    (gradient,) = torch.autograd.grad(energy, pos)
    torch.testing.assert_close(ref.cpu(), gradient.cpu(), atol=tol, rtol=1e-5)
