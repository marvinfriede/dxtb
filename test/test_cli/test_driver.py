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
Test command line driver.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc.typing import DD

from dxtb._src.cli import Driver, parser
from dxtb._src.timing import timer

from ..conftest import DEVICE
from ..utils import coordfile


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_driver(dtype: torch.dtype) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    device = "cuda" if dd["device"] == torch.device("cuda") else "cpu"

    ref = torch.tensor(-1.0362714373390, **dd)

    dtype_str = "float32" if dtype == torch.float else "double"
    opts = f"--verbosity 0 --grad --chrg 0 --dtype {dtype_str} --device {device} {coordfile}"
    args = parser().parse_args(opts.split())
    d = Driver(args)
    result = d.singlepoint()
    assert result is not None

    energy = result.energy.sum(-1).detach()
    torch.testing.assert_close(energy.cpu(), ref.cpu(), atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_empty(dtype: torch.dtype) -> None:
    dtype_str = "float32" if dtype == torch.float else "double"
    opts = f"--verbosity 0 --exclude all --dtype {dtype_str} {coordfile}"
    args = parser().parse_args(opts.split())
    d = Driver(args)
    result = d.singlepoint()
    assert result is not None

    energy = result.energy.sum(-1).detach()
    torch.testing.assert_close(energy.item(), 0.0, atol=1e-12, rtol=1e-6)


# TODO: "Exclude all" and "grad" do not work together! Fix this!
@pytest.mark.xfail
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_empty_grad(dtype: torch.dtype) -> None:
    timer.disable()

    dtype_str = "float32" if dtype == torch.float else "double"
    opts = f"--verbosity 0 --grad --exclude all --dtype {dtype_str} {coordfile}"
    args = parser().parse_args(opts.split())
    d = Driver(args)
    result = d.singlepoint()
    assert result is not None

    energy = result.energy.sum(-1).detach()

    timer.enable()
    torch.testing.assert_close(energy.item(), 0.0, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_empty_interactions(dtype: torch.dtype) -> None:
    dtype_str = "float32" if dtype == torch.float else "double"
    opts = f"--verbosity 0 --grad --exclude es2 es3 --dtype {dtype_str} {coordfile}"
    args = parser().parse_args(opts.split())
    d = Driver(args)
    result = d.singlepoint()
    assert result is not None

    energy = result.energy.sum(-1).detach()
    torch.testing.assert_close(
        energy.item(), -1.036271443341644, atol=1e-12, rtol=1e-6
    )


def test_fail() -> None:
    status = timer._enabled
    if status is True:
        timer.disable()

    args = parser().parse_args([str(coordfile), "--verbosity", "0"])

    with pytest.raises(ValueError):
        setattr(args, "method", "xtb")
        Driver(args).singlepoint()

    with pytest.raises(ValueError):
        setattr(args, "method", "gfn1")
        setattr(args, "guess", "random")
        Driver(args).singlepoint()

    if status is True:
        timer.enable()
