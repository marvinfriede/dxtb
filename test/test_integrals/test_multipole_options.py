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
"""Batching and precision tests for the PyTorch multipole driver."""

from __future__ import annotations

import torch
from tad_mctc.batch import deflate, pack
from tad_mctc.typing import DD, Tensor

from dxtb import GFN1_XTB as par
from dxtb import IndexHelper
from dxtb._src.integral.driver.pytorch import (
    PytorchIntegralSetup,
    build_quadrupole,
)

from ..conftest import DEVICE
from ..utils import make_basis, pytorch_setup
from .samples import samples


def _setup(numbers: Tensor, dd: DD) -> PytorchIntegralSetup:
    ihelp = IndexHelper.from_numbers(numbers, par)
    return pytorch_setup(make_basis(numbers, par, ihelp, **dd))


def _batch_quadrupole(numbers: Tensor, positions: Tensor) -> Tensor:
    """Quadrupole of a zero-padded batch, built per Structure and packed."""
    dd: DD = {"dtype": positions.dtype, "device": positions.device}
    matrices = []
    for nums, pos in zip(numbers, positions):
        nums = deflate(nums)
        setup = _setup(nums, dd)
        matrices.append(build_quadrupole(setup, pos[: nums.shape[-1]]))

    return pack(matrices)


def test_batch() -> None:
    """
    A padded batch equals the single molecules, padding is exactly zero and
    gets no gradient. The planar molecule guards against removing padding
    based on coordinates (a zero z column).
    """
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    nums = [samples[n]["numbers"].to(DEVICE) for n in ("SiH4", "LiH")]
    pos = [samples[n]["positions"].to(**dd) for n in ("SiH4", "LiH")]
    nums.append(torch.tensor([8, 1, 1], device=DEVICE))
    pos.append(
        torch.tensor(
            [[0.0, 0.0, 0.0], [1.43, 1.11, 0.0], [-1.43, 1.11, 0.0]], **dd
        )
    )

    numbers = pack(nums)
    positions = pack(pos).requires_grad_(True)
    out = _batch_quadrupole(numbers, positions)

    for i, (n, p) in enumerate(zip(nums, pos)):
        ref = _batch_quadrupole(n.unsqueeze(0), p.unsqueeze(0))[0]
        nao = ref.shape[-1]
        assert torch.allclose(out[i, :, :nao, :nao], ref, atol=1e-14)
        assert (out[i, :, nao:, :] == 0).all()
        assert (out[i, :, :, nao:] == 0).all()

    (grad,) = torch.autograd.grad(out.sum(), positions)
    assert torch.isfinite(grad).all()
    assert (grad[numbers == 0] == 0).all()


def test_float32() -> None:
    """Float32 quadrupole matches float64 within single-precision tolerance."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    numbers = samples["SiH4"]["numbers"].to(DEVICE)
    positions = samples["SiH4"]["positions"].to(**dd)

    ref = build_quadrupole(_setup(numbers, dd), positions)

    dd = {"dtype": torch.float, "device": DEVICE}
    out = build_quadrupole(_setup(numbers, dd), positions.to(**dd))

    assert out.dtype == torch.float
    assert (out.double() - ref).abs().max() <= 1e-5 * ref.abs().max()
