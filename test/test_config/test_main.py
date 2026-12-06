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
Test integral configuration.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tad_mctc.typing import get_default_dtype

from dxtb._src.constants import defaults, labels
from dxtb._src.integral.driver.libcint.available import has_libcint
from dxtb.config import Config as Cfg
from dxtb.scf import (
    BroydenConverger,
    SCFConvergenceProfile,
    SCFDifferentiation,
    SCFVariable,
)

from ..conftest import DEVICE


def test_default() -> None:
    cfg = Cfg.create()
    assert not hasattr(cfg, "strict")
    assert cfg.exclude == tuple(defaults.EXCLUDE)
    assert cfg.method == defaults.METHOD
    assert cfg.grad == False

    assert not hasattr(cfg.ints, "cutoff")
    assert cfg.ints.level == defaults.INTLEVEL

    assert not hasattr(cfg, "anomaly")

    assert cfg.scf.maxiter == defaults.MAXITER
    assert cfg.scf.mixer == "broyden"
    assert isinstance(cfg.scf.converger, BroydenConverger)
    assert cfg.scf.variable is SCFVariable.POTENTIAL
    assert cfg.scf.damp == defaults.DAMP
    assert cfg.scf.guess == defaults.GUESS
    assert cfg.scf.differentiation is SCFDifferentiation.IMPLICIT
    assert cfg.scf.convergence is SCFConvergenceProfile.STANDARD
    assert cfg.scf.x_atol == defaults.X_ATOL
    assert cfg.scf.force_convergence == False

    assert cfg.scf.fermi.etemp == defaults.FERMI_ETEMP
    assert cfg.scf.fermi.maxiter == defaults.FERMI_MAXITER
    assert cfg.scf.fermi.thresh == defaults.FERMI_THRESH
    assert cfg.scf.fermi.diff_order == 4
    assert cfg.scf.fermi.diff_order == defaults.FERMI_DIFF_ORDER
    assert cfg.scf.fermi.partition == defaults.FERMI_PARTITION

    assert cfg.max_element == defaults.MAX_ELEMENT

    if has_libcint is True:
        assert cfg.ints.driver == defaults.INTDRIVER
    else:
        assert cfg.ints.driver == labels.INTDRIVER_PYTORCH


def test_result_cache_configuration_is_removed() -> None:
    """Calculator configuration has no result-cache options."""
    cfg = Cfg.create()
    assert not hasattr(cfg, "cache")
    with pytest.raises(TypeError, match="cache_enabled"):
        Cfg.create(cache_enabled=True)


@pytest.mark.parametrize(
    "name",
    [
        "strategy",
        "cpscf",
        "scp_mode",
        "scf_mode",
        "damp_init",
        "damp_soft_start",
        "damp_generations",
        "damp_diagonal_offset",
        "f_atol",
    ],
)
def test_removed_scf_options_raise(name: str) -> None:
    """Removed SCF options are rejected instead of silently accepted."""
    cfg = Cfg.create()
    assert not hasattr(cfg.scf, name)
    with pytest.raises(TypeError, match=name):
        Cfg.create(**{name: None})


@pytest.mark.parametrize("name", ["int_cutoff", "anomaly"])
def test_removed_dead_config_options_raise(name: str) -> None:
    """Removed dead Config options are rejected instead of silently accepted."""
    with pytest.raises(TypeError, match=name):
        Cfg.create(**{name: None})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"maxiter": -1}, "maxiter >= 0"),
        ({"maxiter": np.int64(-1)}, "maxiter >= 0"),
        ({"fermi_etemp": -1.0}, "Electronic Temperature must be non-negative"),
        (
            {"fermi_etemp": float("nan")},
            "Electronic Temperature must be non-negative",
        ),
        (
            {"fermi_etemp": float("inf")},
            "Electronic Temperature must be non-negative",
        ),
        (
            {"fermi_etemp": np.float32(-1.0)},
            "Electronic Temperature must be non-negative",
        ),
        (
            {"fermi_etemp": torch.tensor(-1.0)},
            "Electronic Temperature must be non-negative",
        ),
        (
            {"fermi_etemp": torch.tensor(float("nan"))},
            "Electronic Temperature must be non-negative",
        ),
        ({"fermi_maxiter": -1}, "Fermi maxiter must be non-negative"),
        ({"response_maxiter": 0}, "positive integer"),
        ({"response_rtol": np.float32(0.0)}, "response_rtol must be finite"),
    ],
)
def test_scf_and_fermi_budget_validation_at_init(
    kwargs: dict[str, object], match: str
) -> None:
    """Invalid SCF and Fermi iteration/temperature budgets fail at config init."""
    with pytest.raises(ValueError, match=match):
        Cfg.create(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"maxiter": True}, "maxiter must be an integer, got 'bool'"),
        ({"maxiter": 5.0}, "maxiter must be an integer, got 'float'"),
        ({"fermi_maxiter": False}, "Fermi maxiter must be an integer"),
        ({"response_maxiter": "5"}, "response_maxiter must be an integer"),
        ({"fermi_etemp": True}, "real number or a real scalar tensor"),
        ({"fermi_etemp": "300"}, "real number or a real scalar tensor"),
        (
            {"fermi_etemp": torch.tensor([300.0, 400.0])},
            "real number or a real scalar tensor",
        ),
        (
            {"fermi_etemp": torch.tensor(True)},
            "real number or a real scalar tensor",
        ),
    ],
)
def test_scf_and_fermi_budget_type_validation(
    kwargs: dict[str, object], match: str
) -> None:
    """SCF and Fermi budgets of a wrong type fail with a type message."""
    with pytest.raises(TypeError, match=match):
        Cfg.create(**kwargs)


def test_scf_and_fermi_budget_numpy_scalars() -> None:
    """NumPy scalars are valid SCF and Fermi budgets; counts are stored as int."""
    cfg = Cfg.create(
        maxiter=np.int64(5),
        response_maxiter=np.int32(7),
        response_rtol=np.float32(1e-6),
        fermi_maxiter=np.int64(6),
        fermi_etemp=np.float32(300.0),
    )
    assert cfg.scf.maxiter == 5 and type(cfg.scf.maxiter) is int
    assert cfg.scf.response_maxiter == 7
    assert type(cfg.scf.response_maxiter) is int
    assert cfg.scf.fermi.maxiter == 6 and type(cfg.scf.fermi.maxiter) is int
    assert cfg.scf.fermi.etemp == 300.0


def test_fermi_etemp_scalar_tensor_accepted() -> None:
    """Finite non-negative scalar tensor electronic temperature is accepted."""
    etemp = torch.tensor(300.0, dtype=torch.float64, requires_grad=True)
    cfg = Cfg.create(fermi_etemp=etemp)  # type: ignore[arg-type]
    assert cfg.scf.fermi.etemp is etemp


def test_method() -> None:
    cfg = Cfg.create(method=labels.GFN1_XTB_STRS[0])
    assert cfg.method == labels.GFN1_XTB

    cfg = Cfg.create(method=labels.GFN1_XTB)
    assert cfg.method == labels.GFN1_XTB

    # GFN2 needs multipoles, which libcint and the PyTorch drivers provide
    cfg = Cfg.create(method=labels.GFN2_XTB)
    assert cfg.method == labels.GFN2_XTB

    cfg = Cfg.create(method=labels.GFN2_XTB_STRS[0])
    assert cfg.method == labels.GFN2_XTB


def test_method_fail() -> None:
    with pytest.raises(ValueError):
        Cfg.create(method="invalid")


def test_fermi_diff_order() -> None:
    """The derivative order of the Fermi occupations is passed through."""
    cfg = Cfg.create(fermi_diff_order=np.int64(1))
    assert cfg.scf.fermi.diff_order == 1
    assert isinstance(cfg.scf.fermi.diff_order, int)
    assert cfg.scf.fermi.info()["Fermi Smearing"]["Derivative order"] == 1


@pytest.mark.parametrize("order", [True, 1.5, "2"])
def test_fermi_diff_order_type_fail(order) -> None:
    """The derivative order must be an integer."""
    with pytest.raises(TypeError):
        Cfg.create(fermi_diff_order=order)


def test_fermi_diff_order_value_fail() -> None:
    """The derivative order must not be negative."""
    with pytest.raises(ValueError):
        Cfg.create(fermi_diff_order=-1)

    with pytest.raises(ValueError):
        Cfg.create(method=-999)

    with pytest.raises(TypeError):
        Cfg.create(method=1.0)  # type: ignore


def test_gfn2_with_pytorch_drivers() -> None:
    cfg = Cfg.create(
        method=labels.GFN2_XTB, int_driver=labels.INTDRIVER_PYTORCH
    )
    assert cfg.ints.driver == labels.INTDRIVER_PYTORCH


def test_int_algorithm() -> None:
    cfg = Cfg.create(int_driver=labels.INTDRIVER_PYTORCH, int_algorithm="OS")
    assert cfg.ints.algorithm == "os"
    assert Cfg.create().ints.algorithm is None

    with pytest.raises(ValueError):
        Cfg.create(int_driver=labels.INTDRIVER_PYTORCH, int_algorithm="nope")


@pytest.mark.skipif(not has_libcint, reason="libcint not available")
def test_int_algorithm_fail_libcint() -> None:
    # the algorithm only exists for the PyTorch drivers
    with pytest.raises(ValueError):
        Cfg.create(int_driver=labels.INTDRIVER_LIBCINT, int_algorithm="os")
