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
"""Tests for fused angular-group integrals and pure-AD integral derivatives."""

from __future__ import annotations

import pytest
import torch
from torch.func import grad, jacfwd, jacrev, jvp

from dxtb import GFN2_XTB, IndexHelper, ParamModule, labels
from dxtb._src.exlibs.available import has_libcint
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    evaluate_integrals,
    setup_integral_evaluation,
)
from dxtb._src.typing import DD, Tensor

from ..conftest import DEVICE
from .samples import samples


def _make_setup(
    numbers: Tensor,
    driver: int,
    intlevel: int,
    dd: DD,
    algorithm: str | None = None,
) -> IntegralSetup:
    """Create a fresh GFN2 integral setup for ``numbers``."""
    par = ParamModule(GFN2_XTB, **dd)
    ihelp = IndexHelper.from_numbers(numbers, par)
    setup = setup_integral_evaluation(
        numbers,
        par,
        ihelp,
        driver_type=driver,
        intlevel=intlevel,
        algorithm=algorithm,
        **dd,
    )
    assert setup is not None
    return setup


@pytest.mark.parametrize("algorithm", ["os", "md"])
def test_canonical_angular_groups_bound_and_parity(algorithm: str) -> None:
    """Canonical lb >= lk grouping stays <= 6 groups and matches libcint."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["SiH4"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    pt_setup = _make_setup(
        numbers,
        labels.INTDRIVER_PYTORCH,
        labels.INTLEVEL_QUADRUPOLE,
        dd,
        algorithm=algorithm,
    )
    assert pt_setup.pytorch is not None
    groups = pt_setup.pytorch.pair_plan.groups
    assert 1 <= len(groups) <= 6
    assert all(grp.lb >= grp.lk for grp in groups)

    if not has_libcint:
        return

    lc_setup = _make_setup(
        numbers, labels.INTDRIVER_LIBCINT, labels.INTLEVEL_QUADRUPOLE, dd
    )
    s_pt, d_pt, q_pt = evaluate_integrals(pt_setup, positions)
    s_lc, d_lc, q_lc = evaluate_integrals(lc_setup, positions)
    assert d_pt is not None and q_pt is not None
    assert d_lc is not None and q_lc is not None
    torch.testing.assert_close(s_pt, s_lc, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(d_pt, d_lc, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(q_pt, q_lc, atol=1e-12, rtol=1e-12)


def test_pytorch_third_order_vpt2_through_evaluate_integrals() -> None:
    """3rd-order VPT2 jvp(jvp(grad)) routes cleanly through PyTorch integrals."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )
    s0, d0, q0 = evaluate_integrals(setup, positions)
    assert d0 is not None and q0 is not None
    ws = torch.eye(s0.shape[0], **dd) * 0.5
    wd = torch.full_like(d0, 0.2)
    wq = torch.full_like(q0, -0.1)

    def objective(pos: Tensor) -> Tensor:
        """Linear multipole objective for 3rd-order VPT2 check."""
        ovlp, dip, quad = evaluate_integrals(setup, pos)
        assert dip is not None and quad is not None
        return (ws * ovlp).sum() + (wd * dip).sum() + (wq * quad).sum()

    direction = torch.linspace(-0.15, 0.2, positions.numel(), **dd).reshape_as(
        positions
    )
    grad_fn = grad(objective)
    hess_fn = jacrev(grad_fn)

    def hvp_fn(pos: Tensor) -> Tensor:
        """Directional Hessian-vector product along ``direction``."""
        return jvp(grad_fn, (pos,), (direction,))[1]

    _, d3_ad = jvp(hvp_fn, (positions,), (direction,))
    eps = 1.0e-5
    h_plus = hess_fn(positions + eps * direction)
    h_minus = hess_fn(positions - eps * direction)
    dh = (h_plus - h_minus) / (2.0 * eps)
    d3_fd = torch.einsum("iajb,jb->ia", dh, direction)
    torch.testing.assert_close(d3_ad, d3_fd, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize(
    "nums_list,pos_list",
    [
        pytest.param([8], [[0.1, -0.2, 0.3]], id="nat1"),
        pytest.param([3, 1], [[0.0, 0.0, 0.0], [0.2, -0.1, 3.0]], id="nat2"),
        pytest.param(
            [8, 1, 1],
            [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
            id="nat3",
        ),
    ],
)
def test_nested_jacrev_jacfwd_and_small_nat(
    dtype: torch.dtype,
    nums_list: list[int],
    pos_list: list[list[float]],
) -> None:
    """Verify nested jacrev/jacfwd parity on PyTorch integrals for nat = 1, 2, 3."""
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = 1e-12 if dtype is torch.float64 else 5e-4
    numbers = torch.tensor(nums_list, device=DEVICE)
    positions = torch.tensor(pos_list, **dd)
    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )

    def f_scalar(pos: Tensor) -> Tensor:
        """Nonlinear scalar multipole objective."""
        ovlp, dip, quad = evaluate_integrals(setup, pos)
        assert dip is not None and quad is not None
        return (
            (0.7 * ovlp * ovlp).sum()
            + (0.3 * dip * dip).sum()
            + (0.2 * quad * quad).sum()
        )

    def ovlp_only(pos: Tensor) -> Tensor:
        """Matrix-valued overlap output."""
        return evaluate_integrals(setup, pos)[0]

    h_ref = jacrev(grad(f_scalar))(positions)
    ho_rev = jacrev(jacrev(ovlp_only))(positions)
    ho_fwd = jacfwd(jacrev(ovlp_only))(positions)

    torch.testing.assert_close(
        jacrev(jacrev(f_scalar))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacfwd(jacrev(f_scalar))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacrev(jacfwd(f_scalar))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        jacfwd(jacfwd(f_scalar))(positions), h_ref, atol=tol, rtol=tol
    )
    torch.testing.assert_close(ho_rev, ho_fwd, atol=tol, rtol=tol)
