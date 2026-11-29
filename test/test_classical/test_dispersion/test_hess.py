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
Testing dispersion Hessian (autodiff).
"""

from __future__ import annotations

from math import sqrt

import pytest
import torch
from tad_mctc.batch import pack
from tad_mctc.convert import reshape_fortran
from torch.func import jacrev

from dxtb import GFN1_XTB, GFN2_XTB, ParamModule
from dxtb._src.components.classicals.dispersion import (
    dispersion_d4_energy,
    dispersion_d4_hessian,
    new_dispersion,
)
from dxtb._src.typing import DD, Tensor

from ...conftest import DEVICE
from .samples import samples

sample_list = ["LiH", "SiH4", "MB16_43_01", "PbH4-BiH3"]


@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name", sample_list)
def test_single(dtype: torch.dtype, name: str) -> None:
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = sqrt(torch.finfo(dtype).eps)

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = reshape_fortran(
        sample["hessian"].to(**dd),
        torch.Size(2 * (numbers.shape[-1], 3)),
    )
    numref = _numhess(numbers, positions)

    # variable to be differentiated
    pos = positions.clone().requires_grad_(True)

    disp = new_dispersion(numbers, GFN1_XTB, **dd)
    assert disp is not None

    cache = disp.get_cache(numbers)

    def energy(pos: Tensor) -> Tensor:
        return disp.get_energy(pos, cache).sum()

    hess = jacrev(jacrev(energy))(pos)
    assert isinstance(hess, Tensor)

    pos.detach_()

    hess = hess.reshape_as(ref)
    assert ref.shape == numref.shape == hess.shape
    assert pytest.approx(ref.cpu(), abs=tol, rel=tol) == numref.cpu()
    assert pytest.approx(ref.cpu(), abs=tol, rel=tol) == hess.detach().cpu()


@pytest.mark.parametrize("dtype", [torch.double])
@pytest.mark.parametrize("name1", ["PbH4-BiH3"])
@pytest.mark.parametrize("name2", sample_list)
def skip_test_batch(dtype: torch.dtype, name1: str, name2) -> None:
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
                torch.Size(2 * (sample1["numbers"].to(DEVICE).shape[-1], 3)),
            ),
            reshape_fortran(
                sample2["hessian"].to(**dd),
                torch.Size(2 * (sample2["numbers"].shape[0], 3)),
            ),
        ]
    )

    # variable to be differentiated
    pos = positions.clone().requires_grad_(True)

    disp = new_dispersion(numbers, GFN1_XTB, **dd)
    assert disp is not None

    cache = disp.get_cache(numbers)

    def energy(pos: Tensor) -> Tensor:
        return disp.get_energy(pos, cache).sum()

    hess = jacrev(jacrev(energy))(pos)
    assert isinstance(hess, Tensor)

    assert pytest.approx(ref.cpu(), abs=tol, rel=tol) == hess.detach().cpu()

    pos.detach_()


def _numhess(numbers: Tensor, positions: Tensor) -> Tensor:
    """Calculate numerical Hessian for reference."""
    dd = {"device": positions.device, "dtype": positions.dtype}

    disp = new_dispersion(numbers, GFN1_XTB, **dd)
    assert disp is not None
    cache = disp.get_cache(numbers)

    hess = torch.zeros(*(*positions.shape, *positions.shape), **dd)
    step = 1.0e-4

    def _gradfcn(pos: Tensor) -> Tensor:
        pos.requires_grad_(True)
        energy = disp.get_energy(pos, cache)
        gradient = disp.get_gradient(energy, pos)
        pos.detach_()
        return gradient.detach()

    for i in range(numbers.shape[0]):
        for j in range(3):
            positions[i, j] += step
            gr = _gradfcn(positions)

            positions[i, j] -= 2 * step
            gl = _gradfcn(positions)

            positions[i, j] += step
            hess[:, :, i, j] = 0.5 * (gr - gl) / step

    return hess


def test_gfn2_d4_fast_hessian_transforms_and_vpt2() -> None:
    """Verify fast GFN2 D4 ATM Hessian, jacrev/jacfwd parity, VPT2, and param AD."""
    from torch.func import grad, jacfwd, jvp

    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["C4H5NCS"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    disp = new_dispersion(numbers, GFN2_XTB, **dd)
    assert disp is not None
    setup = disp.get_cache(numbers)

    def total_energy(pos: Tensor) -> Tensor:
        """Total GFN2 ATM dispersion energy as a function of positions."""
        return dispersion_d4_energy(setup, pos, 0.0).sum()

    grad_fn = grad(total_energy)
    h_direct = dispersion_d4_hessian(setup, positions)
    h_rev = jacrev(grad_fn)(positions)
    h_fwd = jacfwd(grad_fn)(positions)
    torch.testing.assert_close(h_direct, h_rev, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(h_direct, h_fwd, atol=1e-13, rtol=1e-13)

    # 3rd-order VPT2 directional derivative matches FD of analytical Hessian
    direction = torch.linspace(-0.2, 0.25, positions.numel(), **dd).reshape_as(
        positions
    )

    def hvp_fn(pos: Tensor) -> Tensor:
        """Directional Hessian-vector product along ``direction``."""
        return jvp(grad_fn, (pos,), (direction,))[1]

    _, d3_ad = jvp(hvp_fn, (positions,), (direction,))
    eps = 1.0e-5
    h_plus = dispersion_d4_hessian(setup, positions + eps * direction)
    h_minus = dispersion_d4_hessian(setup, positions - eps * direction)
    dh_dir = (h_plus - h_minus) / (2.0 * eps)
    d3_fd = torch.einsum("iajb,jb->ia", dh_dir, direction)
    torch.testing.assert_close(d3_ad, d3_fd, atol=1e-8, rtol=1e-7)

    # Trainable s6 == 0.0 retains active two-body parameter gradient
    par_mod = ParamModule(GFN2_XTB.model_copy(deep=True), **dd)
    disp_s6 = new_dispersion(numbers, par_mod, **dd)
    assert disp_s6 is not None
    s6_leaf = torch.tensor(0.0, **dd, requires_grad=True)
    disp_s6 = disp_s6.replace(param={**disp_s6.param, "s6": s6_leaf})
    setup_s6 = disp_s6.get_cache(numbers)
    e_s6 = dispersion_d4_energy(setup_s6, positions, 0.0).sum()
    (grad_s6,) = torch.autograd.grad(e_s6, s6_leaf)
    assert torch.isfinite(grad_s6) and torch.count_nonzero(grad_s6) > 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize(
    "nums_list,pos_list",
    [
        pytest.param([8], [[0.1, -0.2, 0.3]], id="nat1"),
        pytest.param([3, 1], [[0.0, 0.0, 0.0], [0.2, -0.1, 3.0]], id="nat2"),
        pytest.param(
            [6, 1, 1, 1, 1],
            [
                [0.0, 0.0, 0.0],
                [1.18, 1.18, 1.18],
                [-1.18, -1.18, 1.18],
                [1.18, -1.18, -1.18],
                [-1.18, 1.18, -1.18],
            ],
            id="nat5",
        ),
    ],
)
def test_gfn2_d4_nested_jacrev_jacfwd_and_small_nat(
    dtype: torch.dtype,
    nums_list: list[int],
    pos_list: list[list[float]],
) -> None:
    """Verify jacrev(jacrev), jacrev(jacfwd), jacfwd(jacfwd), and nat = 1, 2."""
    from torch.func import grad, jacfwd

    from dxtb._src.components.classicals.dispersion.d4 import _eval_d4_general

    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = 1e-12 if dtype is torch.float64 else 1e-4
    numbers = torch.tensor(nums_list, device=DEVICE)
    positions = torch.tensor(pos_list, **dd)

    disp = new_dispersion(numbers, GFN2_XTB, **dd)
    assert disp is not None
    setup = disp.get_cache(numbers)

    def e_sum(pos: Tensor) -> Tensor:
        """Scalar ATM dispersion energy."""
        return dispersion_d4_energy(setup, pos, 0.0).sum()

    def e_vec(pos: Tensor) -> Tensor:
        """Atom-resolved ATM dispersion energy vector."""
        return dispersion_d4_energy(setup, pos, 0.0)

    def e_sum_ref(pos: Tensor) -> Tensor:
        """Pure-ATen scalar ATM dispersion reference."""
        return _eval_d4_general(setup, pos, pos.new_tensor(0.0), None).sum()

    def e_vec_ref(pos: Tensor) -> Tensor:
        """Pure-ATen atom-resolved ATM dispersion reference."""
        return _eval_d4_general(setup, pos, pos.new_tensor(0.0), None)

    h_ref = jacrev(grad(e_sum_ref))(positions)
    hv_ref = jacrev(jacrev(e_vec_ref))(positions)

    torch.testing.assert_close(
        dispersion_d4_hessian(setup, positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacrev(jacrev(e_sum))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacfwd(jacrev(e_sum))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacrev(jacfwd(e_sum))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacfwd(jacfwd(e_sum))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacrev(jacrev(e_vec))(positions), hv_ref, atol=tol, rtol=tol
    )
