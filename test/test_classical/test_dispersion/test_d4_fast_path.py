# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2026 Grimme Group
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
Testing when the sparse three-body D4 derivatives are used, and that every
setup gives the derivatives of the general evaluation.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import pytest
import torch
from tad_mctc.data.radii import COV_D3
from tad_mctc.ncoord import exp_count

from dxtb import GFN2_XTB, ParamModule
from dxtb._src.components.classicals.dispersion import (
    DispersionD4Setup,
    dispersion_d4_energy,
    dispersion_d4_hessian,
    new_dispersion,
)
from dxtb._src.components.classicals.dispersion.d4 import (
    _eval_d4_general,
    _is_standard_atm_only,
)
from dxtb._src.typing import Tensor
from tad_dftd import Cutoff, D4Model, damping_from_name

from ...conftest import DEVICE
from .samples import samples

DD = {"device": DEVICE, "dtype": torch.double}


def _with_param(setup: DispersionD4Setup, **values: float) -> DispersionD4Setup:
    param = {**setup.param}
    for key, value in values.items():
        param[key] = torch.tensor(value, **DD)
    return setup.replace(param=param)


def _without_s9(setup: DispersionD4Setup) -> DispersionD4Setup:
    param = {k: v for k, v in setup.param.items() if k != "s9"}
    return setup.replace(param=param)


def _trainable_s9(setup: DispersionD4Setup) -> DispersionD4Setup:
    s9 = setup.param["s9"].detach().clone().requires_grad_(True)
    return setup.replace(param={**setup.param, "s9": s9})


def _model(setup: DispersionD4Setup, **fields: object) -> DispersionD4Setup:
    return setup.replace(model=D4Model(qmodel="gfn2", **fields))


class _SubclassedD4Model(D4Model):
    pass


CASES: dict[
    str, tuple[Callable[[DispersionD4Setup], DispersionD4Setup], bool]
] = {
    "default": (lambda s: s, True),
    "wf": (partial(_model, wf=5.0), True),
    "subclass": (
        lambda s: s.replace(model=_SubclassedD4Model(qmodel="gfn2")),
        False,
    ),
    "cutoff": (
        partial(_model, cutoff=Cutoff.from_model("d4", disp3=20.0)),
        False,
    ),
    "rcov_table": (partial(_model, rcov_table=1.1 * COV_D3(**DD)), False),
    "counting": (partial(_model, counting_function=exp_count), False),
    "damping": (
        lambda s: s.replace(damping=damping_from_name("rational", model="d4")),
        False,
    ),
    "rs9": (partial(_with_param, rs9=1.3), False),
    "alp3": (partial(_with_param, alp3=10.0), False),
    "no_s9": (_without_s9, False),
    "trainable_s9": (_trainable_s9, False),
    "trainable_wf": (
        partial(_model, wf=torch.tensor(6.0, **DD, requires_grad=True)),
        False,
    ),
}


def _general_energy(pos: Tensor, setup: DispersionD4Setup) -> Tensor:
    return _eval_d4_general(setup, pos, pos.new_tensor(0.0), None).sum()


def _energy(pos: Tensor, setup: DispersionD4Setup) -> Tensor:
    return dispersion_d4_energy(setup, pos, 0.0).sum()


@pytest.mark.parametrize("case", CASES)
def test_fast_path_gate_and_derivatives(case: str) -> None:
    """The gate selects the fast path only for modelled setups, all exact."""
    transform, expected = CASES[case]
    numbers = samples["SiH4"]["numbers"].to(DEVICE)
    positions = samples["SiH4"]["positions"].to(**DD)

    disp = new_dispersion(numbers, ParamModule(GFN2_XTB, **DD), **DD)
    assert disp is not None
    setup = transform(disp.get_cache(numbers))

    assert _is_standard_atm_only(setup, positions, None) is expected

    general = partial(_general_energy, setup=setup)
    ref_grad = torch.func.grad(general)(positions)
    ref_hess = torch.func.jacrev(torch.func.grad(general))(positions)

    grad = torch.func.grad(partial(_energy, setup=setup))(positions)
    tol = {"rtol": 1e-10, "atol": 1e-18}
    torch.testing.assert_close(grad, ref_grad, **tol)
    torch.testing.assert_close(
        dispersion_d4_hessian(setup, positions), ref_hess, **tol
    )


def test_batched_input_uses_general_path() -> None:
    """Padded batches never take the fast path."""
    numbers = samples["SiH4"]["numbers"].to(DEVICE)
    positions = samples["SiH4"]["positions"].to(**DD)
    disp = new_dispersion(numbers, ParamModule(GFN2_XTB, **DD), **DD)
    assert disp is not None
    setup = disp.get_cache(numbers.unsqueeze(0))
    assert not _is_standard_atm_only(setup, positions.unsqueeze(0), None)


def test_hessian_stays_differentiable_for_differentiable_positions() -> None:
    """Positions that require a gradient use the differentiable general path."""
    numbers = samples["SiH4"]["numbers"].to(DEVICE)
    positions = samples["SiH4"]["positions"].to(**DD)
    disp = new_dispersion(numbers, ParamModule(GFN2_XTB, **DD), **DD)
    assert disp is not None
    setup = disp.get_cache(numbers)

    sparse = dispersion_d4_hessian(setup, positions)
    differentiable = positions.clone().requires_grad_(True)
    assert not _is_standard_atm_only(setup, differentiable, None)

    hessian = dispersion_d4_hessian(setup, differentiable)
    assert hessian.requires_grad
    torch.testing.assert_close(hessian, sparse, rtol=1e-10, atol=1e-18)
    (grad,) = torch.autograd.grad(hessian.sum(), differentiable)
    assert torch.isfinite(grad).all()
