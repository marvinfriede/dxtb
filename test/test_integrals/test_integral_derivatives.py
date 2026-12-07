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

import copy
import functools
import unittest.mock
from typing import Any

import pytest
import torch
from tad_mctc.typing import DD, Callable, Tensor
from torch.func import grad, jacfwd, jacrev, jvp, vmap

from dxtb import GFN2_XTB, IndexHelper, ParamModule, labels
from dxtb._src.basis.bas import Basis
from dxtb._src.integral.driver.libcint.available import has_libcint
from dxtb._src.integral.driver.pytorch import (
    PytorchIntegralSetup,
    evaluate_moments,
    multipole,
    setup_integrals,
)
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    evaluate_integrals,
    setup_integral_evaluation,
)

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


def _passthrough(
    vec: Tensor,
    fn: Callable[[Tensor], Tensor],
    *_args: Any,
    **_kwargs: Any,
) -> Tensor:
    """Bypass ``_PairLocal`` by calling ``fn(vec)`` directly."""
    return fn(vec)


def _evaluate_moments_unwrapped(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Reference ket-centered moments with ``_PairLocal`` bypassed."""
    with unittest.mock.patch.object(
        multipole, "_eval_pair_local", _passthrough
    ):
        return evaluate_moments(setup, positions, intlevel)


def _make_moments_weights(
    pt_setup: PytorchIntegralSetup,
    positions: Tensor,
    dd: DD,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build deterministic weight tensors matching ``evaluate_moments`` shapes."""
    s0, d0, q0 = evaluate_moments(
        pt_setup, positions, labels.INTLEVEL_QUADRUPOLE
    )
    assert d0 is not None and q0 is not None
    ws = torch.linspace(-0.3, 0.5, s0.numel(), **dd).reshape_as(s0)
    wd = torch.linspace(0.2, -0.4, d0.numel(), **dd).reshape_as(d0)
    wq = torch.linspace(-0.15, 0.25, q0.numel(), **dd).reshape_as(q0)
    return ws, wd, wq


def _moments_objective(
    positions: Tensor,
    pt_setup: PytorchIntegralSetup,
    weights: tuple[Tensor, Tensor, Tensor],
    *,
    unwrapped: bool = False,
) -> Tensor:
    """Nonlinear scalar objective coupling overlap, dipole, and quadrupole."""
    ws, wd, wq = weights
    eval_fn = _evaluate_moments_unwrapped if unwrapped else evaluate_moments
    ovlp, dip, quad = eval_fn(pt_setup, positions, labels.INTLEVEL_QUADRUPOLE)
    assert dip is not None and quad is not None
    return (
        (ws * ovlp).sum()
        + 0.4 * (ovlp * ovlp).sum()
        + (wd * dip).sum()
        + 0.25 * (dip * dip).sum()
        + (wq * quad).sum()
        + 0.15 * (quad * quad).sum()
    )


@pytest.mark.parametrize(
    "intlevel",
    [
        labels.INTLEVEL_OVERLAP,
        labels.INTLEVEL_DIPOLE,
        labels.INTLEVEL_QUADRUPOLE,
    ],
)
def test_ket_centered_moments_parity_and_translation_invariance(
    intlevel: int,
) -> None:
    """Ket-centered single-vec moments reject empty groups and are shift-invariant."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["SiH4"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    setup = _make_setup(numbers, labels.INTDRIVER_PYTORCH, intlevel, dd)
    assert setup.pytorch is not None
    pt_setup = setup.pytorch

    with pytest.raises(ValueError, match="requires at least one"):
        pt_setup.pair_plan.replace(groups=())

    s_new, d_new, q_new = evaluate_moments(pt_setup, positions, intlevel)

    shift = torch.tensor([120.0, -75.0, 210.0], **dd)
    s_sh, d_sh, q_sh = evaluate_moments(pt_setup, positions + shift, intlevel)
    torch.testing.assert_close(s_sh, s_new, atol=1e-13, rtol=1e-13)
    if intlevel >= labels.INTLEVEL_DIPOLE:
        assert d_sh is not None and d_new is not None
        torch.testing.assert_close(d_sh, d_new, atol=1e-13, rtol=1e-13)
    else:
        assert d_new is None and d_sh is None

    if intlevel >= labels.INTLEVEL_QUADRUPOLE:
        assert q_sh is not None and q_new is not None
        torch.testing.assert_close(q_sh, q_new, atol=1e-13, rtol=1e-13)
    else:
        assert q_new is None and q_sh is None


def test_pair_local_activation_gating() -> None:
    """_PairLocal activates under jacfwd/jacfwd(grad) and bypasses under grad/jvp."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )
    assert setup.pytorch is not None
    pt_setup = setup.pytorch
    weights = _make_moments_weights(pt_setup, positions, dd)
    obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights
    )
    direction = torch.linspace(-0.2, 0.3, positions.numel(), **dd).reshape_as(
        positions
    )

    calls = 0
    orig_apply = multipole._PairLocal.apply

    def counting_apply(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_apply(*args, **kwargs)

    with unittest.mock.patch.object(
        multipole._PairLocal, "apply", side_effect=counting_apply
    ):
        # Plain forward, reverse AD, and single-tangent JVP bypass _PairLocal
        obj(positions)
        grad(obj)(positions)
        jacrev(grad(obj))(positions)
        jvp(obj, (positions,), (direction,))
        assert calls == 0

        # Batched forward-mode jacfwd and jacfwd(grad) activate _PairLocal
        jacfwd(obj)(positions)
        assert calls > 0
        calls = 0
        jacfwd(grad(obj))(positions)
        assert calls > 0


def test_pair_local_bypassed_for_setup_wrapped_by_grad() -> None:
    """
    ``grad`` wraps every tensor of every argument, so a setup passed as an
    argument must bypass ``_PairLocal``: its forward runs below all transform
    levels, where a wrapper captured in ``fn`` is invalid.
    """
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )
    assert setup.pytorch is not None
    pt_setup = setup.pytorch
    weights = _make_moments_weights(pt_setup, positions, dd)

    def grad_setup_arg(pos: Tensor) -> Tensor:
        return grad(_moments_objective)(pos, pt_setup, weights)

    obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights
    )
    torch.testing.assert_close(
        jacfwd(grad_setup_arg)(positions),
        jacfwd(grad(obj))(positions),
        atol=1e-12,
        rtol=1e-12,
    )


def test_pair_local_all_ad_modes_parity_against_unwrapped() -> None:
    """Pair-local pure-AD wrapper matches unwrapped fn(vec) across all AD modes."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )
    assert setup.pytorch is not None
    pt_setup = setup.pytorch
    weights = _make_moments_weights(pt_setup, positions, dd)
    wrapped_obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights
    )
    unwrapped_obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights, unwrapped=True
    )

    tol = 1e-12
    grad_w = grad(wrapped_obj)
    grad_u = grad(unwrapped_obj)

    # 1. First-order grad
    g_w = grad_w(positions)
    g_u = grad_u(positions)
    torch.testing.assert_close(g_w, g_u, atol=tol, rtol=tol)

    # 2. Second-order jacfwd(grad)
    h_fwd_w = jacfwd(grad_w)(positions)
    h_fwd_u = jacfwd(grad_u)(positions)
    torch.testing.assert_close(h_fwd_w, h_fwd_u, atol=tol, rtol=tol)

    # 3. Second-order jacrev(grad)
    h_rev_w = jacrev(grad_w)(positions)
    torch.testing.assert_close(h_rev_w, h_fwd_u, atol=tol, rtol=tol)

    # 4. Second-order jacfwd(jacfwd)
    h_ff_w = jacfwd(jacfwd(wrapped_obj))(positions)
    torch.testing.assert_close(h_ff_w, h_fwd_u, atol=tol, rtol=tol)

    # 5. Third-order directional jvp(jvp(grad))
    direction = torch.linspace(-0.2, 0.3, positions.numel(), **dd).reshape_as(
        positions
    )

    def hvp_w(pos: Tensor) -> Tensor:
        return jvp(grad_w, (pos,), (direction,))[1]

    def hvp_u(pos: Tensor) -> Tensor:
        return jvp(grad_u, (pos,), (direction,))[1]

    _, d3_jvp_w = jvp(hvp_w, (positions,), (direction,))
    _, d3_jvp_u = jvp(hvp_u, (positions,), (direction,))
    torch.testing.assert_close(d3_jvp_w, d3_jvp_u, atol=tol, rtol=tol)

    # 6. Third-order jacfwd(jacfwd(grad))
    t3_w = jacfwd(jacfwd(grad_w))(positions)
    t3_u = jacfwd(jacfwd(grad_u))(positions)
    torch.testing.assert_close(t3_w, t3_u, atol=tol, rtol=tol)

    # 7. Batched vmap(jacfwd(grad))
    hess_w = jacfwd(grad_w)
    hess_u = jacfwd(grad_u)
    pos_batch = torch.stack((positions, positions + 0.05 * direction))
    hb_w = vmap(hess_w)(pos_batch)
    hb_u = vmap(hess_u)(pos_batch)
    torch.testing.assert_close(hb_w, hb_u, atol=tol, rtol=tol)

    # 8. Eager autograd.grad(..., create_graph=True) (1st and 2nd order)
    p_w = positions.clone().requires_grad_(True)
    p_u = positions.clone().requires_grad_(True)
    (ge_w,) = torch.autograd.grad(wrapped_obj(p_w), p_w, create_graph=True)
    (ge_u,) = torch.autograd.grad(unwrapped_obj(p_u), p_u, create_graph=True)
    torch.testing.assert_close(ge_w, ge_u, atol=tol, rtol=tol)

    (he_w,) = torch.autograd.grad((ge_w * direction).sum(), p_w)
    (he_u,) = torch.autograd.grad((ge_u * direction).sum(), p_u)
    torch.testing.assert_close(he_w, he_u, atol=tol, rtol=tol)

    # 9. Eager forward_ad.dual_level()
    with torch.autograd.forward_ad.dual_level():
        dual_p = torch.autograd.forward_ad.make_dual(positions, direction)
        dual_w = wrapped_obj(dual_p)
        dual_u = unwrapped_obj(dual_p)
        _, tang_w = torch.autograd.forward_ad.unpack_dual(dual_w)
        _, tang_u = torch.autograd.forward_ad.unpack_dual(dual_u)

    assert tang_w is not None and tang_u is not None
    torch.testing.assert_close(tang_w, tang_u, atol=tol, rtol=tol)


def test_pair_local_d_shell_hessian_parity() -> None:
    """Pair-local wrapper matches unwrapped fn(vec) for d-shell molecules (SiH4)."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["SiH4"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    setup = _make_setup(
        numbers, labels.INTDRIVER_PYTORCH, labels.INTLEVEL_QUADRUPOLE, dd
    )
    assert setup.pytorch is not None
    pt_setup = setup.pytorch
    weights = _make_moments_weights(pt_setup, positions, dd)
    wrapped_obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights
    )
    unwrapped_obj = functools.partial(
        _moments_objective, pt_setup=pt_setup, weights=weights, unwrapped=True
    )

    h_w = jacfwd(grad(wrapped_obj))(positions)
    h_u = jacfwd(grad(unwrapped_obj))(positions)
    torch.testing.assert_close(h_w, h_u, atol=1e-12, rtol=1e-12)


def test_pair_local_basis_slater_grad_and_hessian_parity() -> None:
    """Basis-parameter AD (slater grad, Hessian, and mixed pos/slater) matches unwrapped."""
    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)

    base_par = ParamModule(GFN2_XTB, **dd)
    ihelp = IndexHelper.from_numbers(numbers, base_par)
    skey = "parameter_tree.element.H.slater.param"
    slater0 = dict(base_par.named_parameters())[skey].detach().clone()

    def build_pt_setup(slater_val: Tensor) -> PytorchIntegralSetup:
        par = copy.deepcopy(base_par)
        mod = par.get_submodule(skey.rsplit(".", 1)[0])
        del mod._parameters["param"]  # pylint: disable=protected-access
        mod.param = slater_val
        bas = Basis(numbers, par, ihelp, dtype=dd["dtype"])
        return setup_integrals(bas.expand(), ihelp)

    weights = _make_moments_weights(build_pt_setup(slater0), positions, dd)

    def wrapped_obj(slater_val: Tensor, pos: Tensor) -> Tensor:
        return _moments_objective(pos, build_pt_setup(slater_val), weights)

    def unwrapped_obj(slater_val: Tensor, pos: Tensor) -> Tensor:
        return _moments_objective(
            pos, build_pt_setup(slater_val), weights, unwrapped=True
        )

    tol = 1e-12

    # d(obj)/d(slater)
    grad_s_w = grad(wrapped_obj, argnums=0)
    grad_s_u = grad(unwrapped_obj, argnums=0)
    torch.testing.assert_close(
        grad_s_w(slater0, positions),
        grad_s_u(slater0, positions),
        atol=tol,
        rtol=tol,
    )

    # d^2(obj)/d(slater)^2
    hess_ss_w = jacfwd(grad_s_w, argnums=0)(slater0, positions)
    hess_ss_u = jacfwd(grad_s_u, argnums=0)(slater0, positions)
    torch.testing.assert_close(hess_ss_w, hess_ss_u, atol=tol, rtol=tol)

    # Mixed d(grad_pos)/d(slater) (analog of d(forces)/d(slater))
    grad_p_w = grad(wrapped_obj, argnums=1)
    grad_p_u = grad(unwrapped_obj, argnums=1)
    mixed_w = jacfwd(grad_p_w, argnums=0)(slater0, positions)
    mixed_u = jacfwd(grad_p_u, argnums=0)(slater0, positions)
    torch.testing.assert_close(mixed_w, mixed_u, atol=tol, rtol=tol)
