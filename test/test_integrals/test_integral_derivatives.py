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
"""Tests for fused angular-group integrals and driver-agnostic derivatives."""

from __future__ import annotations

import pytest
import torch
from torch.func import grad, jacfwd, jacrev, jvp

from dxtb import GFN2_XTB, IndexHelper, ParamModule, labels
from dxtb._src.exlibs.available import has_libcint
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    _evaluate_integrals_primal,
    contract_integral_gradients,
    contract_integral_hessian,
    evaluate_integrals,
    evaluate_integrals_with_derivatives,
    setup_integral_evaluation,
)
from dxtb._src.typing import DD, Tensor

from ..conftest import DEVICE
from .samples import samples

_DRIVERS = [
    pytest.param(labels.INTDRIVER_PYTORCH, id="pytorch"),
    pytest.param(
        labels.INTDRIVER_LIBCINT,
        id="libcint",
        marks=pytest.mark.skipif(
            not has_libcint, reason="libcint not available"
        ),
    ),
]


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


@pytest.mark.parametrize("driver", _DRIVERS)
@pytest.mark.parametrize(
    "intlevel",
    [
        pytest.param(labels.INTLEVEL_OVERLAP, id="ovlp"),
        pytest.param(labels.INTLEVEL_DIPOLE, id="dip"),
        pytest.param(labels.INTLEVEL_QUADRUPOLE, id="quad"),
    ],
)
def test_driver_agnostic_derivative_contractions_and_hessian(
    driver: int, intlevel: int
) -> None:
    """Verify 1st/2nd contractions and jacrev/jacfwd parity on both drivers."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    setup = _make_setup(numbers, driver, intlevel, dd)

    s0, d0, q0 = _evaluate_integrals_primal(setup, positions)
    gen = torch.Generator(device="cpu").manual_seed(42)
    ws = torch.randn(s0.shape, generator=gen, dtype=torch.double).to(DEVICE)
    ws = 0.5 * (ws + ws.mT)
    wd = (
        None
        if d0 is None
        else torch.randn(d0.shape, generator=gen, dtype=torch.double).to(DEVICE)
    )
    wq = (
        None
        if q0 is None
        else torch.randn(q0.shape, generator=gen, dtype=torch.double).to(DEVICE)
    )

    def linear_primal(pos: Tensor) -> Tensor:
        """Linear integral objective via raw primal evaluation."""
        ovlp, dip, quad = _evaluate_integrals_primal(setup, pos)
        val = (ws * ovlp).sum()
        if dip is not None and wd is not None:
            val = val + (wd * dip).sum()
        if quad is not None and wq is not None:
            val = val + (wq * quad).sum()
        return val

    def linear_fast(pos: Tensor) -> Tensor:
        """Linear integral objective via evaluate_integrals."""
        ovlp, dip, quad = evaluate_integrals(setup, pos)
        val = (ws * ovlp).sum()
        if dip is not None and wd is not None:
            val = val + (wd * dip).sum()
        if quad is not None and wq is not None:
            val = val + (wq * quad).sum()
        return val

    def nonlinear_primal(pos: Tensor) -> Tensor:
        """Quadratic integral objective exercising weight-position coupling."""
        ovlp, dip, quad = _evaluate_integrals_primal(setup, pos)
        val = 0.7 * (ovlp * ovlp).sum()
        if dip is not None:
            val = val + 0.3 * (dip * dip).sum()
        if quad is not None:
            val = val + 0.2 * (quad * quad).sum()
        return val

    def nonlinear_fast(pos: Tensor) -> Tensor:
        """Quadratic integral objective via evaluate_integrals."""
        ovlp, dip, quad = evaluate_integrals(setup, pos)
        val = 0.7 * (ovlp * ovlp).sum()
        if dip is not None:
            val = val + 0.3 * (dip * dip).sum()
        if quad is not None:
            val = val + 0.2 * (quad * quad).sum()
        return val

    grad_ref = grad(linear_primal)(positions)
    hess_ref = jacrev(grad(linear_primal))(positions)
    hess_nl_ref = jacrev(grad(nonlinear_primal))(positions)

    grad_c = contract_integral_gradients(setup, positions, ws, wd, wq)
    hess_c = contract_integral_hessian(setup, positions, ws, wd, wq)
    torch.testing.assert_close(grad_c, grad_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(hess_c, hess_ref, atol=1e-12, rtol=1e-12)

    s1, d1, q1, ds, dd, dq = evaluate_integrals_with_derivatives(
        setup, positions
    )
    torch.testing.assert_close(s1, s0, atol=1e-13, rtol=1e-13)
    dof = positions.numel()
    grad_from_d = ws.reshape(-1) @ ds.reshape(-1, dof)
    if d1 is not None and dd is not None and wd is not None:
        assert d0 is not None
        torch.testing.assert_close(d1, d0, atol=1e-13, rtol=1e-13)
        grad_from_d = grad_from_d + wd.reshape(-1) @ dd.reshape(-1, dof)
    else:
        assert d1 is None and dd is None
    if q1 is not None and dq is not None and wq is not None:
        assert q0 is not None
        torch.testing.assert_close(q1, q0, atol=1e-13, rtol=1e-13)
        grad_from_d = grad_from_d + wq.reshape(-1) @ dq.reshape(-1, dof)
    else:
        assert q1 is None and dq is None
    torch.testing.assert_close(
        grad_from_d.reshape_as(positions), grad_ref, atol=1e-12, rtol=1e-12
    )

    hess_rev = jacrev(grad(linear_fast))(positions)
    hess_fwd = jacfwd(grad(linear_fast))(positions)
    hess_nl_rev = jacrev(grad(nonlinear_fast))(positions)
    hess_nl_fwd = jacfwd(grad(nonlinear_fast))(positions)
    torch.testing.assert_close(hess_rev, hess_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(hess_fwd, hess_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(hess_nl_rev, hess_nl_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(hess_nl_fwd, hess_nl_ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("driver", _DRIVERS)
def test_padded_atoms_derivative_parity(driver: int) -> None:
    """Zero-padded dummy atoms receive zero derivatives and preserve parity."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    nums_raw = sample["numbers"].to(DEVICE)
    pos_raw = sample["positions"].to(**dd)

    numbers = torch.tensor(
        [int(nums_raw[0]), 0, int(nums_raw[1]), int(nums_raw[2]), 0],
        device=DEVICE,
    )
    positions = torch.zeros((5, 3), **dd)
    active = torch.tensor([0, 2, 3], device=DEVICE)
    positions[active] = pos_raw

    setup_pad = _make_setup(numbers, driver, labels.INTLEVEL_QUADRUPOLE, dd)
    setup_ref = _make_setup(nums_raw, driver, labels.INTLEVEL_QUADRUPOLE, dd)

    s0, d0, q0 = evaluate_integrals(setup_ref, pos_raw)
    assert d0 is not None and q0 is not None
    ws = torch.ones_like(s0) * 0.4
    wd = torch.ones_like(d0) * -0.2
    wq = torch.ones_like(q0) * 0.15

    g_pad = contract_integral_gradients(setup_pad, positions, ws, wd, wq)
    g_ref = contract_integral_gradients(setup_ref, pos_raw, ws, wd, wq)
    torch.testing.assert_close(g_pad[active], g_ref, atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(g_pad[[1, 4]]) == 0

    h_pad = contract_integral_hessian(setup_pad, positions, ws, wd, wq)
    h_ref = contract_integral_hessian(setup_ref, pos_raw, ws, wd, wq)
    torch.testing.assert_close(
        h_pad[active][:, :, active, :], h_ref, atol=1e-12, rtol=1e-12
    )
    assert torch.count_nonzero(h_pad[[1, 4]]) == 0
    assert torch.count_nonzero(h_pad[:, :, [1, 4], :]) == 0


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

    def hvp_fn(pos: Tensor) -> Tensor:
        """Directional Hessian-vector product along ``direction``."""
        return jvp(grad_fn, (pos,), (direction,))[1]

    _, d3_ad = jvp(hvp_fn, (positions,), (direction,))
    eps = 1.0e-5
    h_plus = contract_integral_hessian(
        setup, positions + eps * direction, ws, wd, wq
    )
    h_minus = contract_integral_hessian(
        setup, positions - eps * direction, ws, wd, wq
    )
    dh = (h_plus - h_minus) / (2.0 * eps)
    d3_fd = torch.einsum("iajb,jb->ia", dh, direction)
    torch.testing.assert_close(d3_ad, d3_fd, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("driver", _DRIVERS)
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
    driver: int,
    dtype: torch.dtype,
    nums_list: list[int],
    pos_list: list[list[float]],
) -> None:
    """Verify jacrev(jacrev(f_scalar/ovlp)), jacrev(jacfwd), jacfwd(jacfwd), and nat = 1, 2."""
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = 1e-12 if dtype is torch.float64 else 5e-4
    numbers = torch.tensor(nums_list, device=DEVICE)
    positions = torch.tensor(pos_list, **dd)
    setup = _make_setup(numbers, driver, labels.INTLEVEL_QUADRUPOLE, dd)

    def f_scalar(pos: Tensor) -> Tensor:
        """Nonlinear scalar multipole objective."""
        ovlp, dip, quad = evaluate_integrals(setup, pos)
        assert dip is not None and quad is not None
        return (
            (0.7 * ovlp * ovlp).sum()
            + (0.3 * dip * dip).sum()
            + (0.2 * quad * quad).sum()
        )

    def f_scalar_ref(pos: Tensor) -> Tensor:
        """Primal reference nonlinear scalar multipole objective."""
        ovlp, dip, quad = _evaluate_integrals_primal(setup, pos)
        assert dip is not None and quad is not None
        return (
            (0.7 * ovlp * ovlp).sum()
            + (0.3 * dip * dip).sum()
            + (0.2 * quad * quad).sum()
        )

    def ovlp_only(pos: Tensor) -> Tensor:
        """Matrix-valued overlap output."""
        return evaluate_integrals(setup, pos)[0]

    def ovlp_only_ref(pos: Tensor) -> Tensor:
        """Primal reference matrix-valued overlap output."""
        return _evaluate_integrals_primal(setup, pos)[0]

    h_ref = jacrev(grad(f_scalar_ref))(positions)
    ho_ref = jacrev(jacrev(ovlp_only_ref))(positions)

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
    torch.testing.assert_close(
        jacrev(jacrev(ovlp_only))(positions), ho_ref, atol=tol, rtol=tol
    )
