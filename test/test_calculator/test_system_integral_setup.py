# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2026 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Integral setup of a System: backend type, logical device and absence."""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN1_XTB, ParamModule, labels
from dxtb._src.calculators.config.main import Config
from dxtb._src.calculators.model import Model
from dxtb._src.integral.driver.libcint.available import has_libcint
from dxtb._src.integral.driver.libcint.driver import LibcintIntegralSetup
from dxtb._src.integral.driver.pytorch.setup import PytorchIntegralSetup


@pytest.mark.parametrize(
    ("driver", "expected_type"),
    [
        (labels.INTDRIVER_PYTORCH, PytorchIntegralSetup),
        (labels.INTDRIVER_LIBCINT, LibcintIntegralSetup),
    ],
)
def test_integral_backend_node_matches_driver(
    driver: int, expected_type: type
) -> None:
    """Backend metadata and concrete setup Node types stay coherent."""
    if driver == labels.INTDRIVER_LIBCINT and not has_libcint:
        pytest.skip("tad-libcint is unavailable")

    config = Config.create(method=labels.GFN1_XTB, int_driver=driver)
    model = Model(par=ParamModule(GFN1_XTB, dtype=torch.float64), config=config)
    system = model.setup(torch.tensor([1, 1], dtype=torch.int64))
    assert system.integral_setup is not None
    backend = system.integral_setup.backend
    assert isinstance(backend, expected_type)
    assert system.integral_setup.logical_device == system.numbers.device
    assert not hasattr(system.integral_setup, "index")
    assert not hasattr(backend, "index")


def test_integral_backend_node_rejects_crossed_backend_type() -> None:
    """A selected backend cannot be relabeled as the other driver."""
    if not has_libcint:
        pytest.skip("cross-backend proof requires tad-libcint")

    numbers = torch.tensor([1, 1], dtype=torch.int64)
    config = Config.create(
        method=labels.GFN1_XTB, int_driver=labels.INTDRIVER_PYTORCH
    )
    pytorch_system = Model(
        par=ParamModule(GFN1_XTB, dtype=torch.float64),
        config=config,
    ).setup(numbers)
    libcint_config = Config.create(
        method=labels.GFN1_XTB, int_driver=labels.INTDRIVER_LIBCINT
    )
    libcint_system = Model(
        par=ParamModule(GFN1_XTB, dtype=torch.float64),
        config=libcint_config,
    ).setup(numbers)
    assert pytorch_system.integral_setup is not None
    assert libcint_system.integral_setup is not None
    with pytest.raises(TypeError, match="does not match driver"):
        pytorch_system.integral_setup.replace(
            backend=libcint_system.integral_setup.backend
        )

    with pytest.raises(TypeError, match="does not match driver"):
        libcint_system.integral_setup.replace(
            backend=pytorch_system.integral_setup.backend
        )


def test_system_rejects_inconsistent_logical_device() -> None:
    """System Node construction prevents a logical System-device mismatch."""
    system = Model(par=ParamModule(GFN1_XTB)).setup(
        torch.tensor([1, 1], dtype=torch.int64)
    )
    assert system.integral_setup is not None
    with pytest.raises(RuntimeError, match="different devices"):
        system.replace(
            integral_setup=system.integral_setup.replace(
                logical_device=torch.device("meta")
            )
        )


def test_no_integral_setup_keeps_backend_child_absent() -> None:
    """An intentionally integral-free Model has no backend wrapper child."""
    config = Config.create(
        method=labels.GFN1_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=0,
    )
    model = Model(
        par=ParamModule(GFN1_XTB, dtype=torch.float64),
        config=config,
        auto_int_level=False,
    )
    system = model.setup(torch.tensor([1, 1], dtype=torch.int64))
    assert system.integral_setup is None
