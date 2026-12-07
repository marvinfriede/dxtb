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
Run tests for Hessian of halogen bond correction.
"""

from __future__ import annotations

from math import sqrt

import pytest
import torch
from tad_mctc.batch import pack
from tad_mctc.convert import reshape_fortran
from tad_mctc.typing import DD, Tensor
from torch.func import jacrev

from dxtb import GFN1_XTB, IndexHelper
from dxtb._src.components.classicals import new_halogen

from ...conftest import DEVICE
from .samples import samples

sample_list = ["br2nh3", "br2och2", "finch", "LiH", "SiH4", "MB16_43_01"]


@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name", sample_list)
def test_single(dtype: torch.dtype, name: str) -> None:
    """Test single Hessian calculation."""
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = sqrt(torch.finfo(dtype).eps) * 100

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = reshape_fortran(
        sample["hessian"].to(**dd),
        torch.Size(2 * (numbers.shape[-1], 3)),
    )

    # variable to be differentiated
    pos = positions.clone().requires_grad_(True)

    xb = new_halogen(torch.unique(numbers), GFN1_XTB, **dd)
    assert xb is not None

    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    cache = xb.get_cache(numbers, ihelp)

    def energy(pos: Tensor) -> Tensor:
        return xb.get_energy(pos, cache).sum()

    hess = jacrev(jacrev(energy))(pos)
    assert isinstance(hess, Tensor)

    pos.detach_()
    hess = hess.detach().reshape_as(ref)

    assert ref.shape == hess.shape
    torch.testing.assert_close(hess.cpu(), ref.cpu(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name1", ["finch"])
@pytest.mark.parametrize("name2", sample_list)
def skip_test_batch(dtype: torch.dtype, name1: str, name2) -> None:
    """Test Hessian calculation for multiple samples."""
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = sqrt(torch.finfo(dtype).eps) * 100

    sample1, sample2 = samples[name1], samples[name2]
    numbers = pack(
        [
            sample1["numbers"].to(DEVICE),
            sample2["numbers"].to(DEVICE),
        ]
    )
    positions = pack(
        [
            sample1["positions"].to(**dd),
            sample2["positions"].to(**dd),
        ]
    )

    ref = pack(
        [
            reshape_fortran(
                sample1["hessian"].to(**dd),
                torch.Size(2 * (sample1["numbers"].to(DEVICE).shape[0], 3)),
            ),
            reshape_fortran(
                sample2["hessian"].to(**dd),
                torch.Size(2 * (sample2["numbers"].to(DEVICE).shape[0], 3)),
            ),
        ]
    )

    # variable to be differentiated
    pos = positions.clone().requires_grad_(True)

    xb = new_halogen(torch.unique(numbers), GFN1_XTB, **dd)
    assert xb is not None

    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    cache = xb.get_cache(numbers, ihelp)

    def energy(pos: Tensor) -> Tensor:
        return xb.get_energy(pos, cache).sum()

    hess = jacrev(jacrev(energy))(pos)
    assert isinstance(hess, Tensor)

    pos.detach_()
    torch.testing.assert_close(
        hess.detach().cpu(), ref.cpu(), atol=tol, rtol=tol
    )


def test_zero_halogen_fast_path_preserves_ad_and_vmap() -> None:
    """Zero-halogen molecules skip evaluation while preserving AD and vmap."""
    from torch.func import grad, jacfwd, vmap

    dd: DD = {"dtype": torch.double, "device": DEVICE}
    numbers = samples["SiH4"]["numbers"].to(DEVICE)
    positions = samples["SiH4"]["positions"].to(**dd)

    xb = new_halogen(torch.unique(numbers), GFN1_XTB, **dd)
    assert xb is not None
    xb = xb.replace(
        damp=xb.damp.detach().clone().requires_grad_(True),
        rscale=xb.rscale.detach().clone().requires_grad_(True),
        bond_strength=xb.bond_strength.detach().clone().requires_grad_(True),
    )
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    cache = xb.get_cache(numbers, ihelp)

    pos_leaf = positions.clone().requires_grad_(True)
    energy = xb.get_energy(pos_leaf, cache)
    assert energy.shape == numbers.shape
    grads = torch.autograd.grad(
        energy.sum(),
        (pos_leaf, xb.damp, xb.rscale, xb.bond_strength),
    )
    for g in grads:
        assert torch.isfinite(g).all()
        assert torch.count_nonzero(g) == 0

    def total_energy(pos: Tensor) -> Tensor:
        """Total halogen energy for a zero-halogen molecule."""
        return xb.get_energy(pos, cache).sum()

    hess_fwd = jacfwd(grad(total_energy))(positions)
    assert hess_fwd.shape == (*positions.shape, *positions.shape)
    assert torch.count_nonzero(hess_fwd) == 0

    batch_pos = torch.stack((positions, positions + 0.05))
    mapped = vmap(total_energy)(batch_pos)
    assert mapped.shape == (2,) and torch.count_nonzero(mapped) == 0
