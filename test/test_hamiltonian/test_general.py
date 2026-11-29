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
"""General validation, conversion, and module-layout tests for xTB H0 setups."""

from __future__ import annotations

import importlib.util
from dataclasses import FrozenInstanceError

import pytest
import torch
from tad_mctc.convert import str_to_device
from tad_mctc.typing import MockTensor

from dxtb import GFN0_XTB, GFN1_XTB, GFN2_XTB, IndexHelper, Param, ParamModule
from dxtb._src.xtb import (
    H0Setup,
    assemble_xtb_components,
    gather_gfn0_hscale,
    gather_gfn1_hscale,
    gather_gfn2_hscale,
    get_occupation,
    gfn0_components,
    gfn1_components,
    gfn2_components,
    new_gfn0_model,
    new_gfn1_model,
    new_gfn2_model,
    setup_gfn0_h0,
    setup_gfn1_h0,
    setup_gfn2_h0,
    setup_h0,
)


@pytest.mark.parametrize("par", [GFN0_XTB, GFN1_XTB, GFN2_XTB])
def test_no_h0_fail(par: Param) -> None:
    """Reject parametrizations whose hamiltonian block is missing."""
    numbers = torch.tensor([1])
    _par = par.model_copy(deep=True)
    ihelp = IndexHelper.from_numbers(numbers, _par)
    _par.hamiltonian = None
    pm = ParamModule(_par)

    with pytest.raises(RuntimeError, match="Hamiltonian"):
        setup_h0(numbers, pm, ihelp)


def test_no_h0_fail_hscale() -> None:
    """Reject missing hamiltonian block in per-method gather_hscale helpers."""
    numbers = torch.tensor([1])
    for par_raw, setup_fn, hscale_fn in (
        (GFN0_XTB, setup_gfn0_h0, gather_gfn0_hscale),
        (GFN1_XTB, setup_gfn1_h0, gather_gfn1_hscale),
        (GFN2_XTB, setup_gfn2_h0, gather_gfn2_hscale),
    ):
        par = par_raw.model_copy(deep=True)
        ihelp = IndexHelper.from_numbers(numbers, par)
        h0 = setup_fn(numbers, ParamModule(par), ihelp)
        par.hamiltonian = None
        dd = {"device": h0.device, "dtype": h0.dtype}
        with pytest.raises(RuntimeError, match="Hamiltonian"):
            hscale_fn(h0.unique, ihelp, h0.valence, ParamModule(par), dd)


def test_missing_shell_parameters_fail() -> None:
    """Reject missing shell-pair parameters in GFN0 and GFN2 H0 setup."""
    numbers = torch.tensor([1])
    for par_raw, setup_fn in (
        (GFN0_XTB, setup_gfn0_h0),
        (GFN2_XTB, setup_gfn2_h0),
    ):
        par = par_raw.model_copy(deep=True)
        ihelp = IndexHelper.from_numbers(numbers, par)
        assert par.hamiltonian is not None
        par.hamiltonian.xtb.shell = {}
        with pytest.raises(KeyError):
            setup_fn(numbers, ParamModule(par), ihelp)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_change_type(dtype: torch.dtype) -> None:
    """Convert H0Setup floating leaves to requested dtype while keeping index dtypes."""
    numbers = torch.tensor([1])
    pm = ParamModule(GFN1_XTB)
    ihelp = IndexHelper.from_numbers_angular(numbers, {1: [0]})
    h0 = setup_h0(numbers, pm, ihelp)
    converted = h0.to(dtype=dtype)
    assert isinstance(converted, H0Setup)
    assert converted.dtype == dtype
    assert converted.numbers.dtype == numbers.dtype
    assert converted.valence.dtype == torch.bool


def test_immutability_and_wrong_device_fail() -> None:
    """Enforce frozen H0Setup attributes and device uniformity on setup_h0."""
    numbers = torch.tensor([1])
    pm = ParamModule(GFN1_XTB)
    ihelp = IndexHelper.from_numbers_angular(numbers, {1: [0]})
    h0 = setup_h0(numbers, pm, ihelp)

    with pytest.raises((AttributeError, FrozenInstanceError)):
        h0.hscale = torch.ones_like(h0.hscale)  # type: ignore[misc]

    mock_numbers = MockTensor(torch.tensor([1], dtype=torch.int64))
    mock_numbers.device = torch.device("cuda")
    with pytest.raises(ValueError, match="same device"):
        setup_h0(mock_numbers, pm, ihelp, device=torch.device("cpu"))


@pytest.mark.cuda
@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
def test_change_device(device_str: str) -> None:
    """Move H0Setup across devices cleanly."""
    device = str_to_device(device_str)
    numbers = torch.tensor([1], device=device)
    pm = ParamModule(GFN1_XTB, device=device)
    ihelp = IndexHelper.from_numbers_angular(numbers, {1: [0]})
    h0 = setup_h0(numbers, pm, ihelp, device=device)

    dev = torch.device("cpu") if device_str == "cpu" else torch.device("cuda:0")
    moved = h0.to(device=dev)
    assert moved.device == dev


def test_occupation_per_method_models_and_removed_legacy_classes() -> None:
    """Verify get_occupation, per-method model/component builders, and legacy removal."""
    assert importlib.util.find_spec("dxtb._src.xtb.abc") is None
    assert importlib.util.find_spec("dxtb._src.xtb.base") is None

    numbers = torch.tensor([8, 1, 1])
    dd = {"device": torch.device("cpu"), "dtype": torch.float64}

    for method, par_raw, comp_fn, model_fn in (
        ("gfn0", GFN0_XTB, gfn0_components, new_gfn0_model),
        ("gfn1", GFN1_XTB, gfn1_components, new_gfn1_model),
        ("gfn2", GFN2_XTB, gfn2_components, new_gfn2_model),
    ):
        model = model_fn(dtype=torch.float64)
        sys = model.setup(numbers)
        assert isinstance(sys.h0_setup, H0Setup)
        assert sys.h0_setup.method == method

        occ = get_occupation(sys.h0_setup)
        torch.testing.assert_close(
            occ.sum(), torch.tensor(8.0, dtype=torch.float64)
        )

        pm = ParamModule(par_raw, **dd)
        direct_cls, direct_int = comp_fn(numbers, pm, dd=dd)
        via_dispatch_cls, via_dispatch_int = assemble_xtb_components(
            numbers, pm, dd=dd
        )
        assert [type(c) for c in direct_cls] == [
            type(c) for c in via_dispatch_cls
        ]
        assert [type(i) for i in direct_int] == [
            type(i) for i in via_dispatch_int
        ]

    # Verify custom cross-method ParamModule block assembly still works cleanly
    hybrid = GFN1_XTB.model_copy(deep=True)
    hybrid.multipole = GFN2_XTB.model_copy(deep=True).multipole
    hybrid_sys = new_gfn1_model(par=hybrid, dtype=torch.float64).setup(numbers)
    assert hybrid_sys.aes2_setup is not None
    assert hybrid_sys.halogen_setup is not None
