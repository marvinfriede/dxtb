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
Test caches.
"""

from __future__ import annotations

from typing import Protocol

import pytest
import torch
from tad_mctc.typing import Tensor

from dxtb import GFN1_XTB, GFN2_XTB, IndexHelper, Param
from dxtb.components.base import Interaction, InteractionCache
from dxtb.components.coulomb import new_es2, new_es3
from dxtb.components.dispersion import new_d4sc
from dxtb.components.field import new_efield, new_efield_grad
from dxtb.components.solvation import new_solvation

from ..conftest import DEVICE


class CompFactoryProtocol(Protocol):
    def __call__(
        self,
        numbers: Tensor,
        param: Param,
        device: torch.device | None = ...,
    ) -> Interaction: ...


@pytest.mark.parametrize(
    "comp_factory_par",
    [
        (new_d4sc, GFN2_XTB),
        (new_es2, GFN1_XTB),
        (new_es3, GFN1_XTB),
    ],
)
def test_fail_overwritten_cache(
    comp_factory_par: tuple[CompFactoryProtocol, Param],
) -> None:
    numbers = torch.tensor([3, 1], device=DEVICE)
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=DEVICE)
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)

    comp_factory, par = comp_factory_par
    comp = comp_factory(numbers, par, device=DEVICE)
    assert comp is not None
    assert not hasattr(comp, "cache")
    assert not hasattr(comp, "_cachevars")
    assert not hasattr(comp, "_cachegrad")

    first = comp.get_cache(numbers=numbers, positions=positions, ihelp=ihelp)
    fresh = comp.get_cache(numbers=numbers, positions=positions, ihelp=ihelp)
    assert fresh is not first
    assert isinstance(fresh, InteractionCache)
    if comp.label == "ES2":
        torch.testing.assert_close(fresh.mat, first.mat)
    elif comp.label == "ES3":
        torch.testing.assert_close(fresh.hd, first.hd)


def test_field_cache_is_fresh_and_nonpersistent_ef() -> None:
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=DEVICE)

    ef = new_efield(torch.tensor([0.0, 0.0, 0.0]), device=DEVICE)
    assert ef is not None

    first = ef.get_cache(positions=positions)
    second = ef.get_cache(positions=positions)

    assert first is not second
    assert not hasattr(ef, "cache")
    assert not hasattr(ef, "_cachevars")
    assert not hasattr(ef, "_cachegrad")


def test_field_cache_is_fresh_and_nonpersistent_efg() -> None:
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=DEVICE)

    efg = new_efield_grad(torch.zeros((3, 3)), device=DEVICE)
    assert efg is not None

    first = efg.get_cache(positions=positions)
    second = efg.get_cache(positions=positions)

    assert first is not second
    assert not hasattr(efg, "cache")
    assert not hasattr(efg, "_cachevars")
    assert not hasattr(efg, "_cachegrad")


def test_fail_overwritten_cache_solvation() -> None:
    numbers = torch.tensor([3, 1], device=DEVICE)
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=DEVICE)
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)

    # manually create solvation
    from dxtb._src.param.solvation import PSolvation, PSolvationALPB

    par = GFN1_XTB.model_copy(deep=True)
    par.solvation = PSolvation(
        alpb=PSolvationALPB(
            alpb=True, kernel="p16", born_scale=1.0, born_offset=0.0
        )
    )

    solv = new_solvation(numbers, par, device=DEVICE)
    assert solv is not None
    assert not hasattr(solv, "cache")

    first = solv.get_cache(numbers=numbers, positions=positions, ihelp=ihelp)
    fresh = solv.get_cache(numbers=numbers, positions=positions, ihelp=ihelp)
    assert fresh is not first
    assert isinstance(fresh, InteractionCache)
