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
Gradient tests for SCF.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import pytest
import torch
from tad_mctc.typing import DD

from dxtb import Calculator
from dxtb._src.calculators.singlepoint import singlepoint

from ..conftest import DEVICE
from ..utils import get_param_module, load_from_npz, scf_options
from .samples import samples

opts = {
    "verbosity": 0,
    "maxiter": 50,
    "exclude": ["rep", "disp", "hal"],
    "differentiation": "implicit",
    **scf_options("anderson", "potential"),
}

ref_grad = np.load("test/test_scf/grad.npz")
ref_grad_param = np.load("test/test_scf/grad_param.npz")


@pytest.mark.grad
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["LiH"])
@pytest.mark.parametrize("variable", ["potential", "fock"])
@pytest.mark.parametrize("differentiation", ["implicit", "unrolled"])
def test_grad_backwards(
    name: str, dtype: torch.dtype, differentiation: str, variable: str
) -> None:
    run_grad_backwards(name, dtype, differentiation, variable)


@pytest.mark.grad
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name", ["SiH4"])
@pytest.mark.parametrize("variable", ["potential", "fock"])
@pytest.mark.parametrize("differentiation", ["implicit", "unrolled"])
def test_grad_backwards_large(
    name: str, dtype: torch.dtype, differentiation: str, variable: str
) -> None:
    run_grad_backwards(name, dtype, differentiation, variable)


def run_grad_backwards(
    name: str, dtype: torch.dtype, differentiation: str, variable: str
) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name]["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd)
    pos = positions.clone().requires_grad_(True)
    charges = torch.tensor(0.0, **dd)

    # Values obtained with tblite 0.2.1 disabling repulsion and dispersion
    ref = load_from_npz(ref_grad, name, dtype)

    options = dict(
        opts,
        **{
            "differentiation": differentiation,
            **scf_options(
                "anderson" if differentiation == "unrolled" else "broyden",
                variable,
            ),
            "x_atol": tol * 0.1,
        },
    )
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(pos, charges)
    energy = result.scf.sum(-1)

    energy.backward()
    assert pos.grad is not None

    gradient = pos.grad.clone()

    # also zero out gradients when using `.backward()`
    pos.detach_()
    pos.grad.data.zero_()

    torch.testing.assert_close(gradient.cpu(), ref.cpu(), atol=tol, rtol=tol)


@pytest.mark.grad
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["LiH"])
def test_grad_autograd(name: str, dtype: torch.dtype):
    run_grad_autograd(name, dtype)


@pytest.mark.grad
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["H2", "H2O", "CH4", "SiH4"])
def test_grad_autograd_more(name: str, dtype: torch.dtype):
    run_grad_autograd(name, dtype)


def run_grad_autograd(name: str, dtype: torch.dtype):
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name]["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd)
    pos = positions.clone().requires_grad_(True)
    charges = torch.tensor(0.0, **dd)

    # Values obtained with tblite 0.2.1 disabling repulsion and dispersion
    ref = load_from_npz(ref_grad, name, dtype)

    # Values obtained with dxtb using full gradient tracking
    ref_full = load_from_npz(ref_grad, f"{name}_full", dtype)

    torch.testing.assert_close(ref, ref_full, atol=tol, rtol=1e-5)

    options = dict(opts, **{"x_atol": tol})
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(pos, charges)
    energy = result.scf.sum(-1)

    (gradient,) = torch.autograd.grad(energy, pos)

    torch.testing.assert_close(ref.cpu(), gradient.cpu(), atol=tol, rtol=1e-5)
    torch.testing.assert_close(
        ref_full.cpu(), gradient.cpu(), atol=tol, rtol=1e-5
    )


# FIXME: fails for LYS_xao_dist
@pytest.mark.grad
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize(
    "name",
    ["LYS_xao", "C60", pytest.param("vancoh2", marks=pytest.mark.large)],
)
def test_grad_large(name: str, dtype: torch.dtype):
    # The references are only float32 accurate. A float32 SCF cannot reach
    # this x_atol (an L2 norm) for large systems because of round-off.
    tol = sqrt(torch.finfo(torch.float).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name]["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd)
    charges = torch.tensor(0.0, **dd)

    # Values obtain with tblite 0.2.1 disabling repulsion and dispersion
    ref = load_from_npz(ref_grad, name, dtype)

    # Values obtained with dxtb using full gradient tracking
    ref_full = load_from_npz(ref_grad, f"{name}_full", dtype)

    torch.testing.assert_close(ref.cpu(), ref_full.cpu(), atol=tol, rtol=1e-5)

    # variable to be differentiated
    pos = positions.clone().requires_grad_(True)

    options = dict(opts, **{"x_atol": tol**2})
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    result = calc.singlepoint(pos, charges)
    energy = result.scf.sum(-1)

    (gradient,) = torch.autograd.grad(energy, pos)

    torch.testing.assert_close(ref.cpu(), gradient.cpu(), atol=tol, rtol=1e-5)
    torch.testing.assert_close(
        ref_full.cpu(), gradient.cpu(), atol=tol, rtol=1e-5
    )


@pytest.mark.grad
@pytest.mark.parametrize("name", ["LiH", "H2O", "SiH4", "LYS_xao"])
def test_param_grad_energy(name: str, dtype: torch.dtype = torch.float):
    """
    Test autograd of SCF without gradient tracking vs. SCF with full gradient
    tracking. References obtained with full tracking and `torch.float`.
    """
    run_param_grad_energy(name, dtype)


def run_param_grad_energy(name: str, dtype: torch.dtype = torch.float):
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name]["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd)
    pos = positions.clone().requires_grad_(True)
    charges = torch.tensor(0.0, **dd)

    options = dict(opts, **{"x_atol": tol**2})
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    assert calc.system.h0_setup is not None
    h = calc.system.h0_setup
    h.selfenergy.requires_grad_(True)
    h.kcn.requires_grad_(True)
    h.shpoly.requires_grad_(True)

    result = singlepoint(calc.system, pos, charges)
    energy = result.scf.sum(-1)

    pgrad = torch.autograd.grad(
        energy,
        (h.selfenergy, h.kcn, h.shpoly),
    )

    ref_se = load_from_npz(ref_grad_param, f"{name}_egrad_selfenergy", dtype)
    torch.testing.assert_close(ref_se.cpu(), pgrad[0].cpu(), atol=tol, rtol=0.0)
    ref_kcn = load_from_npz(ref_grad_param, f"{name}_egrad_kcn", dtype)
    torch.testing.assert_close(
        ref_kcn.cpu(), pgrad[1].cpu(), atol=tol, rtol=0.0
    )
    ref_shpoly = load_from_npz(ref_grad_param, f"{name}_egrad_shpoly", dtype)
    torch.testing.assert_close(
        ref_shpoly.cpu(), pgrad[2].cpu(), atol=tol, rtol=0.0
    )


# FIXME!
@pytest.mark.grad
@pytest.mark.parametrize("name", ["LiH", "H2O", "SiH4", "LYS_xao"])
def skip_test_param_grad_force(name: str, dtype: torch.dtype = torch.float):
    """
    Test autograd of SCF without gradient tracking vs. SCF with full gradient
    tracking. References obtained with full tracking and `torch.float`.
    """
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name]["numbers"].to(DEVICE)
    positions = samples[name]["positions"].to(**dd)
    pos = positions.clone().requires_grad_(True)
    charges = torch.tensor(0.0, **dd)

    options = dict(opts, **{"x_atol": tol**2})
    calc = Calculator(
        numbers, get_param_module("gfn1", **dd), opts=options, **dd
    )

    assert calc.system.h0_setup is not None
    h = calc.system.h0_setup

    h.selfenergy.requires_grad_(True)
    h.kcn.requires_grad_(True)
    h.shpoly.requires_grad_(True)

    result = singlepoint(calc.system, pos, charges)
    energy = result.scf.sum(-1)

    (gradient,) = torch.autograd.grad(
        energy,
        pos,
        create_graph=True,
    )

    pgrad = torch.autograd.grad(
        gradient[0, :].sum(),
        (h.selfenergy, h.kcn, h.shpoly),
    )

    ref_se = load_from_npz(ref_grad_param, f"{name}_ggrad_selfenergy", dtype)
    torch.testing.assert_close(ref_se.cpu(), pgrad[0].cpu(), atol=tol, rtol=0.0)
    ref_kcn = load_from_npz(ref_grad_param, f"{name}_ggrad_kcn", dtype)
    torch.testing.assert_close(
        ref_kcn.cpu(), pgrad[1].cpu(), atol=tol, rtol=0.0
    )
    ref_shpoly = load_from_npz(ref_grad_param, f"{name}_ggrad_shpoly", dtype)
    torch.testing.assert_close(
        ref_shpoly.cpu(), pgrad[2].cpu(), atol=tol, rtol=0.0
    )
