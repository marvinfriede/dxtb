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
from dxtb._src.calculators.model import Model
from dxtb._src.components.classicals import Halogen
from dxtb._src.components.interactions.coulomb import AES2
from dxtb._src.scf.iterator import get_orbital_refocc
from dxtb._src.xtb import (
    GFN0H0Setup,
    H0Setup,
    assemble_xtb_components,
    get_method,
    setup_gfn0_h0,
    setup_gfn1_h0,
    setup_gfn2_h0,
    setup_h0,
    setup_refocc,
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


@pytest.mark.parametrize(
    ("name", "expected"),
    [("GFN0-xTB", "gfn0"), ("gfn1-xtb", "gfn1"), ("GFN2-xTB", "gfn2")],
)
def test_get_method(name: str, expected: str) -> None:
    """Read the xTB method from the name of the parametrization."""
    par = GFN1_XTB.model_copy(deep=True)
    assert par.meta is not None
    par.meta.name = name
    assert get_method(ParamModule(par)) == expected


def test_get_method_fail() -> None:
    """Reject non-ParamModule inputs and missing or unknown method names."""
    with pytest.raises(TypeError, match="ParamModule"):
        get_method(GFN1_XTB)  # type: ignore[arg-type]

    par = GFN1_XTB.model_copy(deep=True)
    assert par.meta is not None
    par.meta.name = None
    with pytest.raises(ValueError, match="method name"):
        get_method(ParamModule(par))

    par.meta.name = "GFN3-xTB"
    pm = ParamModule(par)
    with pytest.raises(ValueError, match="Unsupported Hamiltonian type"):
        get_method(pm)
    numbers = torch.tensor([1])
    ihelp = IndexHelper.from_numbers(numbers, pm)
    with pytest.raises(ValueError, match="Unsupported Hamiltonian type"):
        setup_h0(numbers, pm, ihelp)


def test_setup_refocc_fail() -> None:
    """Reject non-ParamModule inputs and numbers on another device."""
    numbers = torch.tensor([1, 8])
    with pytest.raises(TypeError, match="ParamModule"):
        setup_refocc(numbers, GFN1_XTB)  # type: ignore[arg-type]

    pm = ParamModule(GFN1_XTB)
    with pytest.raises(ValueError, match="same device"):
        setup_refocc(numbers, pm, device=torch.device("meta"))


def test_setup_with_wrong_method_fail() -> None:
    """Reject a parametrization of another method in a per-method setup."""
    numbers = torch.tensor([1])
    pm = ParamModule(GFN2_XTB)
    ihelp = IndexHelper.from_numbers(numbers, pm)
    with pytest.raises(ValueError, match="Expected GFN1-xTB"):
        setup_gfn1_h0(numbers, pm, ihelp)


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
    """Verify orbital refocc, per-method models and components, and legacy removal."""
    assert importlib.util.find_spec("dxtb._src.xtb.abc") is None
    assert importlib.util.find_spec("dxtb._src.xtb.base") is None

    numbers = torch.tensor([8, 1, 1])
    dd = {"device": torch.device("cpu"), "dtype": torch.float64}

    expected = {
        "gfn0": (["IES", "DispersionD4", "Repulsion", "ShortRangeBond"], []),
        "gfn1": (["Halogen", "DispersionD3", "Repulsion"], ["ES2", "ES3"]),
        "gfn2": (
            ["DispersionD4", "Repulsion"],
            ["ES2", "AES2", "ES3", "DispersionD4SC"],
        ),
    }
    for method, par_raw in (
        ("gfn0", GFN0_XTB),
        ("gfn1", GFN1_XTB),
        ("gfn2", GFN2_XTB),
    ):
        model = Model(par=ParamModule(par_raw, dtype=torch.float64))
        sys = model.setup(numbers)
        assert isinstance(sys.h0_setup, H0Setup)
        assert isinstance(sys.h0_setup, GFN0H0Setup) == (method == "gfn0")
        assert sys.refocc is not None

        occ = get_orbital_refocc(sys.refocc, sys.ihelp)
        torch.testing.assert_close(
            occ.sum(), torch.tensor(8.0, dtype=torch.float64)
        )

        # the parametrization alone selects the components
        pm = ParamModule(par_raw, **dd)
        classicals, interactions = assemble_xtb_components(numbers, pm, dd=dd)
        assert [c.label for c in classicals] == expected[method][0]
        assert [i.label for i in interactions] == expected[method][1]

    # Verify custom cross-method ParamModule block assembly still works cleanly
    hybrid = GFN1_XTB.model_copy(deep=True)
    hybrid.multipole = GFN2_XTB.model_copy(deep=True).multipole
    hybrid_par = ParamModule(hybrid, dtype=torch.float64)
    hybrid_sys = Model(par=hybrid_par).setup(numbers)
    assert hybrid_sys.term(AES2).setup is not None
    assert hybrid_sys.term(Halogen) is not None
