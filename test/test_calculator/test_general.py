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
Test Calculator setup.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc.exceptions import DtypeError

from dxtb import GFN1_XTB, Calculator, labels
from dxtb._src.timing import timer
from dxtb.typing import DD

from ..conftest import DEVICE


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_fail(dtype: torch.dtype) -> None:
    """Test failure of calculator setup with wrong dtype for numbers."""
    dd: DD = {"dtype": dtype, "device": DEVICE}

    numbers = torch.tensor([6, 1, 1, 1, 1], **dd)

    with pytest.raises(DtypeError):
        Calculator(numbers, GFN1_XTB, opts={"verbosity": 0})

    # because of the exception, the timer for the setup is never stopped
    timer.reset()


def run_asserts(c: Calculator, dtype: torch.dtype) -> None:
    """Helper function to run asserts on the calculator."""
    assert c.dtype == dtype
    assert all(comp.dtype == dtype for comp in c.classicals.components)
    assert all(comp.dtype == dtype for comp in c.interactions.components)
    assert not hasattr(c, "integrals")
    assert c.system.integral_setup is not None
    assert c.system.h0_setup is not None
    assert c.system.h0_setup.hscale.dtype == dtype


@pytest.mark.parametrize(
    "int_driver", [labels.INTDRIVER_LIBCINT, labels.INTDRIVER_PYTORCH]
)
def test_change_type(int_driver: str) -> None:
    """Test changing the `dtype` of the calculator class."""
    numbers = torch.tensor([6, 1, 1, 1, 1])
    calc = Calculator(
        numbers, GFN1_XTB, opts={"int_driver": int_driver}, dtype=torch.double
    )

    calc = calc.type(torch.float32)
    run_asserts(calc, torch.float32)

    timer.reset()


@pytest.mark.parametrize(
    "int_driver", [labels.INTDRIVER_LIBCINT, labels.INTDRIVER_PYTORCH]
)
def test_change_type_after_energy(int_driver: str) -> None:
    """Test changing the `dtype` of calculator after energy calculation."""
    dtype = torch.float64

    numbers = torch.tensor([1, 1])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)

    calc_64 = Calculator(
        numbers,
        GFN1_XTB,
        dtype=dtype,
        opts={"int_driver": int_driver, "verbosity": 0},
    )
    calc_64.energy(pos)

    run_asserts(calc_64, dtype)

    ############################################################################

    calc_32 = calc_64.type(torch.float32)
    run_asserts(calc_32, torch.float32)
    setup = calc_32.system.integral_setup
    assert setup is not None and setup.backend is not None
    assert setup.backend.alphas[0].dtype == torch.float32

    timer.reset()


@pytest.mark.parametrize(
    "numbers",
    [torch.tensor([1, 1]), torch.tensor([[1, 1], [1, 1]])],
    ids=["1d", "2d"],
)
def test_to_meta_and_cross_device_rebuild(numbers: torch.Tensor) -> None:
    """Converting to meta and cross-device runner.rebuild succeed."""
    calc = Calculator(
        numbers,
        GFN1_XTB,
        dtype=torch.float64,
        opts={"int_driver": labels.INTDRIVER_PYTORCH, "verbosity": 0},
    )

    moved = calc.to(device=torch.device("meta"))
    assert moved.device.type == "meta"
    assert moved.dtype == torch.float64
    assert moved.numbers.device.type == "meta"
    assert all(s.device.type == "meta" for s in moved.systems)

    moved32 = calc.to(device=torch.device("meta"), dtype=torch.float32)
    assert moved32.device.type == "meta"
    assert moved32.dtype == torch.float32
    assert all(s.dtype == torch.float32 for s in moved32.systems)

    rebuilt = calc._runner.rebuild(
        calc.model, {"device": torch.device("meta"), "dtype": torch.float32}
    )
    assert len(rebuilt.systems) == len(calc.systems)
    assert all(s.device.type == "meta" for s in rebuilt.systems)
    assert all(s.dtype == torch.float32 for s in rebuilt.systems)

    if numbers.ndim == 1:
        direct = calc.model.setup(
            numbers, dd={"device": torch.device("meta"), "dtype": torch.float32}
        )
        assert direct.device.type == "meta"
        assert direct.dtype == torch.float32
        with pytest.raises(ValueError, match="concrete"):
            calc.model.setup(numbers.to(device="meta"))


def test_type_exception_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing Calculator.type keeps dtype and systems intact so retries run."""
    from dxtb._src.calculators.batch import SingleSystem

    calc = Calculator(
        torch.tensor([1, 1]),
        GFN1_XTB,
        dtype=torch.float64,
        opts={"int_driver": labels.INTDRIVER_PYTORCH, "verbosity": 0},
    )
    orig_rebuild = SingleSystem.rebuild
    calls = 0

    def flaky_rebuild(self: SingleSystem, model, dd):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected rebuild failure")
        return orig_rebuild(self, model, dd)

    monkeypatch.setattr(SingleSystem, "rebuild", flaky_rebuild)

    with pytest.raises(RuntimeError, match="injected rebuild failure"):
        calc.type(torch.float32)

    assert calc.dtype == torch.float64
    assert calc.system.dtype == torch.float64

    calc.type(torch.float32)
    assert calls == 2
    assert calc.dtype == torch.float32
    assert calc.system.dtype == torch.float32


def test_missing_libcint_dependency_is_not_replaced_by_pytorch() -> None:
    """An unavailable explicit libcint request propagates its import error."""
    import subprocess
    import sys
    from os import environ
    from pathlib import Path

    script = r"""
import builtins
original_import = builtins.__import__
def without_tad_libcint(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "tad_libcint" or name.startswith("tad_libcint."):
        raise ModuleNotFoundError("No module named 'tad_libcint'", name="tad_libcint")
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = without_tad_libcint
import torch
from dxtb import Calculator, GFN1_XTB, OutputHandler, labels
from dxtb.config import Config
try:
    Calculator(
        torch.tensor([1, 1], dtype=torch.int64),
        GFN1_XTB,
        opts={
            "method": labels.GFN1_XTB,
            "int_driver": "libcint",
            "int_level": labels.INTLEVEL_QUADRUPOLE,
            "mixer": "linear",
            "maxiter": 2,
            "verbosity": 0,
        },
        dtype=torch.float64,
    )
except ValueError as exc:
    assert "interface is not installed" in str(exc)
else:
    raise AssertionError("explicit libcint request was not rejected")
OutputHandler.clear_warnings()
default_config = Config.create(
    method=labels.GFN1_XTB,
    int_driver=labels.INTDRIVER_LIBCINT,
)
assert default_config.ints.driver == labels.INTDRIVER_PYTORCH
assert any("Falling back to the PyTorch driver" in message for message, _ in OutputHandler.warnings)
print("EXPLICIT_REJECT_AND_DEFAULT_WARNED_FALLBACK")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={
            **environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        },
    )
    assert completed.returncode == 0, completed.stderr
    assert "EXPLICIT_REJECT_AND_DEFAULT_WARNED_FALLBACK" in completed.stdout
