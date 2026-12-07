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
"""Tests for the pure-AD dense LU multi-RHS linear solve in ``implicit_root``."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import dxtb._src.scf.implicit as scf_implicit
from dxtb._src.scf.implicit import (
    LinearSolver,
    _dense_lu_or_gmres,
    implicit_root,
)


def _coupled_map(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Nonlinear fixed-point map with nonsymmetric Jacobian."""
    return 0.25 * torch.tanh(weight @ x + bias)


def _solve_coupled_root(
    weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Iterate ``_coupled_map`` under ``no_grad`` to machine precision."""
    with torch.no_grad():
        x = torch.zeros_like(bias)
        for _ in range(120):
            x = _coupled_map(x, weight, bias)

    return x


def _make_problem(
    n: int = 10, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic nonsymmetric contraction problem of dimension ``n``."""
    gen = torch.Generator(device="cpu").manual_seed(42 + n)
    weight = 0.2 * torch.randn((n, n), generator=gen, dtype=dtype)
    bias = 0.3 * torch.randn((n,), generator=gen, dtype=dtype)
    return weight, bias


def _attached_root(
    bias: torch.Tensor,
    weight: torch.Tensor,
    linear_solver: LinearSolver,
) -> torch.Tensor:
    """Return the converged fixed point with implicit derivatives attached."""
    root = _solve_coupled_root(weight, bias)
    return implicit_root(
        root,
        weight,
        bias,
        raw_map=_coupled_map,
        linear_solver=linear_solver,
    )


def _attached_energy(
    bias: torch.Tensor,
    weight: torch.Tensor,
    linear_solver: LinearSolver,
) -> torch.Tensor:
    """Scalar quadratic objective of the implicitly differentiated fixed point."""
    sol = _attached_root(bias, weight, linear_solver)
    return 0.5 * sol.square().sum()


def _singular_map(x: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Fixed-point map with identically zero Jacobian ``I - G_x = 0``."""
    return x + param


def _partially_singular_map(
    x: torch.Tensor, param: torch.Tensor
) -> torch.Tensor:
    """Fixed-point map with rank-deficient Jacobian ``I - G_x = diag(1, 0, ...)``."""
    return torch.cat((param[:1], x[1:] + param[1:]), dim=0)


def _nan_jacobian_map(x: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Fixed-point map whose Jacobian contains ``NaN`` entries."""
    return torch.full_like(x, torch.nan) * x + param


def _inf_jacobian_map(x: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Fixed-point map whose Jacobian contains ``Inf`` entries."""
    return torch.full_like(x, torch.inf) * x + param


def _attached_singular(
    param: torch.Tensor,
    root: torch.Tensor,
    raw_map: scf_implicit.RawMap,
    linear_solver: LinearSolver,
) -> torch.Tensor:
    """Attach implicit derivatives for a degenerate fixed-point map."""
    return implicit_root(
        root,
        param,
        raw_map=raw_map,
        linear_solver=linear_solver,
    )


def _batched_map(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Batched nonlinear fixed-point map over trailing vector dimension."""
    return 0.25 * torch.tanh(torch.einsum("bij,bj->bi", weight, x) + bias)


def _attached_batched_root(
    bias: torch.Tensor,
    weight: torch.Tensor,
    linear_solver: LinearSolver,
) -> torch.Tensor:
    """Attach implicit derivatives to a 2D batched root (``vdims=2``)."""
    with torch.no_grad():
        x = torch.zeros_like(bias)
        for _ in range(120):
            x = _batched_map(x, weight, bias)

    return implicit_root(
        x,
        weight,
        bias,
        raw_map=_batched_map,
        linear_solver=linear_solver,
    )


@pytest.mark.parametrize("linear_solver", ["auto", "dense_lu"])
def test_jacfwd_and_jacrev_parity_with_gmres(
    linear_solver: LinearSolver,
) -> None:
    """Verify ``jacfwd`` and ``jacrev`` parity across ``auto``, ``dense_lu``, and ``gmres``."""
    weight, bias = _make_problem(n=10, dtype=torch.float64)
    fn_ref = partial(_attached_root, weight=weight, linear_solver="gmres")
    fn_sol = partial(_attached_root, weight=weight, linear_solver=linear_solver)

    jf_ref = torch.func.jacfwd(fn_ref)(bias)
    jf_sol = torch.func.jacfwd(fn_sol)(bias)
    jr_ref = torch.func.jacrev(fn_ref)(bias)
    jr_sol = torch.func.jacrev(fn_sol)(bias)

    torch.testing.assert_close(jf_sol, jf_ref, atol=1.0e-10, rtol=1.0e-9)
    torch.testing.assert_close(jr_sol, jr_ref, atol=1.0e-10, rtol=1.0e-9)
    torch.testing.assert_close(jf_sol, jr_sol, atol=1.0e-12, rtol=1.0e-12)


@pytest.mark.parametrize("linear_solver", ["auto", "dense_lu"])
def test_second_order_jacfwd_grad_and_jacfwd_jacfwd_parity(
    linear_solver: LinearSolver,
) -> None:
    """Verify ``jacfwd(grad)`` and ``jacfwd(jacfwd)`` parity with GMRES."""
    weight, bias = _make_problem(n=8, dtype=torch.float64)

    energy_ref = partial(_attached_energy, weight=weight, linear_solver="gmres")
    energy_sol = partial(
        _attached_energy, weight=weight, linear_solver=linear_solver
    )
    hess_ref = torch.func.jacfwd(torch.func.grad(energy_ref))(bias)
    hess_sol = torch.func.jacfwd(torch.func.grad(energy_sol))(bias)
    torch.testing.assert_close(hess_sol, hess_ref, atol=1.0e-9, rtol=1.0e-8)

    root_ref = partial(_attached_root, weight=weight, linear_solver="gmres")
    root_sol = partial(
        _attached_root, weight=weight, linear_solver=linear_solver
    )
    j2_ref = torch.func.jacfwd(torch.func.jacfwd(root_ref))(bias)
    j2_sol = torch.func.jacfwd(torch.func.jacfwd(root_sol))(bias)
    torch.testing.assert_close(j2_sol, j2_ref, atol=1.0e-9, rtol=1.0e-8)


@pytest.mark.parametrize("linear_solver", ["auto", "dense_lu"])
def test_vmap_jacfwd_parity_with_gmres(linear_solver: LinearSolver) -> None:
    """Verify outer ``vmap(jacfwd)`` falls back cleanly and matches GMRES."""
    weight, bias = _make_problem(n=8, dtype=torch.float64)
    batch_bias = torch.stack((bias, bias + 0.15, bias - 0.10))

    fn_ref = partial(_attached_root, weight=weight, linear_solver="gmres")
    fn_sol = partial(_attached_root, weight=weight, linear_solver=linear_solver)

    vj_ref = torch.func.vmap(torch.func.jacfwd(fn_ref))(batch_bias)
    vj_sol = torch.func.vmap(torch.func.jacfwd(fn_sol))(batch_bias)
    torch.testing.assert_close(vj_sol, vj_ref, atol=1.0e-10, rtol=1.0e-9)


@pytest.mark.parametrize("linear_solver", ["auto", "dense_lu"])
def test_create_graph_and_jvp_single_rhs_parity(
    linear_solver: LinearSolver,
) -> None:
    """Verify 1-RHS ``autograd.grad(..., create_graph=True)`` and ``jvp`` parity."""
    weight, bias = _make_problem(n=10, dtype=torch.float64)
    b_ref = bias.clone().requires_grad_(True)
    b_sol = bias.clone().requires_grad_(True)

    g_ref = torch.autograd.grad(
        _attached_energy(b_ref, weight, "gmres"), b_ref, create_graph=True
    )[0]
    g_sol = torch.autograd.grad(
        _attached_energy(b_sol, weight, linear_solver),
        b_sol,
        create_graph=True,
    )[0]
    torch.testing.assert_close(g_sol, g_ref, atol=1.0e-10, rtol=1.0e-9)

    h_ref = torch.autograd.grad(g_ref.sum(), b_ref)[0]
    h_sol = torch.autograd.grad(g_sol.sum(), b_sol)[0]
    torch.testing.assert_close(h_sol, h_ref, atol=1.0e-9, rtol=1.0e-8)

    tangent = torch.linspace(-0.5, 0.5, bias.numel(), dtype=bias.dtype)
    fn_ref = partial(_attached_root, weight=weight, linear_solver="gmres")
    fn_sol = partial(_attached_root, weight=weight, linear_solver=linear_solver)
    _, jvp_ref = torch.func.jvp(fn_ref, (bias,), (tangent,))
    _, jvp_sol = torch.func.jvp(fn_sol, (bias,), (tangent,))
    torch.testing.assert_close(jvp_sol, jvp_ref, atol=1.0e-10, rtol=1.0e-9)


def test_float32_dtype_propagation_and_parity() -> None:
    """Verify ``dense_lu`` preserves ``float32`` dtype and matches GMRES."""
    weight, bias = _make_problem(n=10, dtype=torch.float32)
    fn_ref = partial(_attached_root, weight=weight, linear_solver="gmres")
    fn_sol = partial(_attached_root, weight=weight, linear_solver="dense_lu")

    jf_ref = torch.func.jacfwd(fn_ref)(bias)
    jf_sol = torch.func.jacfwd(fn_sol)(bias)
    jr_sol = torch.func.jacrev(fn_sol)(bias)

    assert jf_sol.dtype == torch.float32
    assert jr_sol.dtype == torch.float32
    torch.testing.assert_close(jf_sol, jf_ref, atol=1.0e-5, rtol=1.0e-4)
    torch.testing.assert_close(jr_sol, jf_sol, atol=1.0e-5, rtol=1.0e-4)


@pytest.mark.parametrize(
    "raw_map",
    [
        _singular_map,
        _partially_singular_map,
        _nan_jacobian_map,
        _inf_jacobian_map,
    ],
)
@pytest.mark.parametrize("linear_solver", ["auto", "dense_lu"])
def test_singular_and_nonfinite_jacobian_fail_closed_nan(
    raw_map: scf_implicit.RawMap,
    linear_solver: LinearSolver,
) -> None:
    """Verify singular and non-finite Jacobians fail closed with ``NaN``."""
    n = 8
    root = torch.zeros(n, dtype=torch.float64)
    param = torch.zeros(n, dtype=torch.float64)
    fn = partial(
        _attached_singular,
        root=root,
        raw_map=raw_map,
        linear_solver=linear_solver,
    )

    jf = torch.func.jacfwd(fn)(param)
    jr = torch.func.jacrev(fn)(param)
    assert torch.isnan(jf).all()
    assert torch.isnan(jr).all()

    p_grad = param.clone().requires_grad_(True)
    g = torch.autograd.grad(fn(p_grad).sum(), p_grad)[0]
    assert torch.isnan(g).all()


def test_auto_dispatch_routing_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``auto`` routes multi-RHS to dense LU and falls back to GMRES."""
    gmres_calls = 0
    real_gmres = scf_implicit.gmres

    def counting_gmres(*args, **kwargs):
        nonlocal gmres_calls
        gmres_calls += 1
        return real_gmres(*args, **kwargs)

    monkeypatch.setattr(scf_implicit, "gmres", counting_gmres)

    # Multi-RHS (k=10 >= 8, n=10 <= 2048): auto uses dense LU (0 GMRES calls).
    weight, bias = _make_problem(n=10, dtype=torch.float64)
    fn_auto = partial(_attached_root, weight=weight, linear_solver="auto")
    _ = torch.func.jacfwd(fn_auto)(bias)
    _ = torch.func.jacrev(fn_auto)(bias)
    assert gmres_calls == 0

    # Single-RHS (k=1): auto falls back to GMRES; dense_lu forces dense LU.
    b_grad = bias.clone().requires_grad_(True)
    _ = torch.autograd.grad(_attached_energy(b_grad, weight, "auto"), b_grad)[0]
    assert gmres_calls == 1

    _ = torch.autograd.grad(
        _attached_energy(b_grad, weight, "dense_lu"), b_grad
    )[0]
    assert gmres_calls == 1

    # Small RHS on larger n (k=3 < 8 and 12*3 < 48): auto falls back to GMRES.
    weight_big, bias_big = _make_problem(n=48, dtype=torch.float64)
    z_big = _solve_coupled_root(weight_big, bias_big)
    rhs_small = torch.ones((3, 48), dtype=torch.float64)

    def linear_op(x: torch.Tensor, *_params: object) -> torch.Tensor:
        return x

    res_auto = _dense_lu_or_gmres(
        linear_op, rhs_small, z_big, force_dense=False
    )
    assert gmres_calls == 2
    assert bool(res_auto.converged.all())

    res_forced = _dense_lu_or_gmres(
        linear_op, rhs_small, z_big, force_dense=True
    )
    assert gmres_calls == 2
    torch.testing.assert_close(
        res_forced.solution, rhs_small, atol=1.0e-12, rtol=1.0e-12
    )

    # Batched 2D root (vdims=2): falls back to GMRES cleanly.
    w_batched = torch.stack((weight, weight))
    b_batched = torch.stack((bias, bias + 0.05))
    fn_batched = partial(
        _attached_batched_root, weight=w_batched, linear_solver="dense_lu"
    )
    _ = torch.func.jacfwd(fn_batched)(b_batched)
    assert gmres_calls == 3


def test_invalid_linear_solver_raises_value_error() -> None:
    """Reject unknown ``linear_solver`` names with ``ValueError``."""
    weight, bias = _make_problem(n=4, dtype=torch.float64)
    root = _solve_coupled_root(weight, bias)
    with pytest.raises(ValueError, match="Unknown linear_solver"):
        implicit_root(
            root,
            weight,
            bias,
            raw_map=_coupled_map,
            linear_solver="invalid",  # type: ignore[arg-type]
        )
