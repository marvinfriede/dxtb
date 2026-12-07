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
"""Tests for fixed-``P_tilde`` Cholesky and Wigner ``exact_grad`` properties."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any, Literal

import pytest
import torch
from tad_mctc.typing import Tensor

from dxtb import GFN0_XTB, GFN1_XTB, GFN2_XTB, Calculator, ParamModule, labels
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.properties import functional as fn
from dxtb._src.calculators.properties.vibration import (
    ir_ints,
    raman_ints_depol,
    vib_analysis,
)
from dxtb._src.exceptions import SCFConvergenceError
from dxtb.components.base import Interaction
from dxtb.config import Config

from ..utils import get_param_module
from .test_custom_components import OnsiteShift

DD64: dict[str, Any] = {
    "device": torch.device("cpu"),
    "dtype": torch.float64,
}
DD32: dict[str, Any] = {
    "device": torch.device("cpu"),
    "dtype": torch.float32,
}

H2O_NUMS = torch.tensor([8, 1, 1], dtype=torch.int64)
H2O_POS = torch.tensor(
    [[0.0, 0.0, -0.72], [-1.43, 0.0, 0.36], [1.43, 0.0, 0.36]], **DD64
)
# Symmetric: the SCF guess is the converged solution at zero field.
H2_NUMS = torch.tensor([1, 1], dtype=torch.int64)
H2_POS = torch.tensor([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], **DD64)
CH4_NUMS = torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64)
_A = 1.19
CH4_POS = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [_A, _A, _A],
        [_A, -_A, -_A],
        [-_A, _A, -_A],
        [-_A, -_A, _A],
    ],
    **DD64,
)

# Stock system_energy AD reference transforms (no lambdas).
_REF_GRAD_POS = torch.func.grad(fn.system_energy, argnums=1)
_REF_HESS_POS = torch.func.jacfwd(_REF_GRAD_POS, argnums=1)
_REF_JAC_FIELD = torch.func.jacrev(fn.system_energy, argnums=4)
_REF_JAC_FGRAD = torch.func.jacrev(fn.system_energy, argnums=5)


def _ref_dipole_fn(
    sys: System,
    pos: Tensor,
    chrg: fn.Scalar,
    spin: fn.Scalar | None,
    field: Tensor,
    fgrad: Tensor | None,
) -> Tensor:
    return -_REF_JAC_FIELD(sys, pos, chrg, spin, field, fgrad)


_REF_POL_FN = torch.func.jacfwd(_ref_dipole_fn, argnums=4)
_REF_DMU_DR_FN = torch.func.jacrev(_ref_dipole_fn, argnums=1)
_REF_POL_FIELD_FN = torch.func.jacfwd(_REF_POL_FN, argnums=4)
_REF_POL_POS_FN = torch.func.jacrev(_REF_POL_FN, argnums=1)


def _ref_grad_pos_only(pos: Tensor, *, sys: System) -> Tensor:
    return _REF_GRAD_POS(sys, pos, 0, None, None, None)


def _ref_third_directional(
    sys: System, pos: Tensor, direction: Tensor
) -> Tensor:
    grad_fn = partial(_ref_grad_pos_only, sys=sys)
    hvp_fn = partial(
        fn._hvp_contraction, grad_fn=grad_fn, d2=direction, d3=direction
    )
    _, third = torch.func.jvp(hvp_fn, (pos,), (direction,))
    return third


def _method_spec(method: Any) -> tuple[Literal["gfn0", "gfn1", "gfn2"], int]:
    if method is GFN0_XTB:
        return "gfn0", labels.GFN0_XTB

    if method is GFN2_XTB:
        return "gfn2", labels.GFN2_XTB

    return "gfn1", labels.GFN1_XTB


def _make_system(
    method: Any,
    numbers: Tensor,
    *,
    dd: dict[str, Any] = DD64,
    interaction: tuple[Interaction, ...] = (),
    int_level: int = labels.INTLEVEL_QUADRUPOLE,
    **cfg_kw: Any,
) -> System:
    name, method_label = _method_spec(method)
    cfg = Config.create(method=method_label, int_level=int_level, **cfg_kw)
    par = get_param_module(name, **dd)
    return (
        Model(par=par, config=cfg, interaction=interaction)
        .setup(numbers)
        .to(**dd)
    )


def _assert_forces_and_hessian(
    sys: System,
    pos: Tensor,
    *,
    chrg: fn.Scalar = 0,
    spin: fn.Scalar | None = None,
    atol: float = 1.0e-11,
    rtol: float = 1.0e-11,
) -> None:
    """Assert forces and Hessian parity against stock ``system_energy`` AD."""
    torch.testing.assert_close(
        fn.system_forces(sys, pos, chrg=chrg, spin=spin),
        -_REF_GRAD_POS(sys, pos, chrg, spin, None, None),
        atol=atol,
        rtol=rtol,
    )
    torch.testing.assert_close(
        fn.system_hessian(sys, pos, chrg=chrg, spin=spin),
        _REF_HESS_POS(sys, pos, chrg, spin, None, None),
        atol=atol,
        rtol=rtol,
    )


def test_unrolled_higher_order_properties_use_converged_root() -> None:
    """
    Second- and third-order properties of an unrolled System are taken at the
    converged root. For H2 at zero field the guess is already the solution, so
    the unrolled SCF stops after two iterations and derivatives through it are
    truncated.
    """
    # Tight SCF tolerance for the finite differences below.
    unrolled = _make_system(
        GFN1_XTB, H2_NUMS, differentiation="unrolled", x_atol=1e-10
    )
    implicit = _make_system(GFN1_XTB, H2_NUMS, x_atol=1e-10)
    for prop in (
        fn.system_hessian,
        fn.system_polarizability,
        fn.system_dipole_deriv,
        fn.system_pol_deriv,
        fn.system_hyperpolarizability,
    ):
        torch.testing.assert_close(
            prop(unrolled, H2_POS), prop(implicit, H2_POS), atol=1e-12, rtol=0.0
        )

    # Central finite differences of the dipole (a first derivative, exact
    # through the unrolled SCF) give the physical polarizability.
    step = 1.0e-4
    fd = torch.stack(
        [
            (
                fn.system_dipole(unrolled, H2_POS, field=step * e)
                - fn.system_dipole(unrolled, H2_POS, field=-step * e)
            )
            / (2 * step)
            for e in torch.eye(3, **DD64)
        ],
        dim=-1,
    )
    alpha = fn.system_polarizability(unrolled, H2_POS)
    torch.testing.assert_close(alpha, fd, atol=1e-6, rtol=0.0)

    # AD directly through the unrolled SCF is truncated here.
    zero = torch.zeros(3, **DD64)
    truncated = _REF_POL_FN(unrolled, H2_POS, 0, None, zero, None)
    assert (truncated - fd).abs().max() > 1e-2


def test_unrolled_higher_order_properties_raise_without_convergence() -> None:
    """
    Second-order properties of an unrolled System need the converged root and
    raise if the SCF stops at ``maxiter``. Forces follow the unrolled
    iterations and do not.
    """
    sys = _make_system(
        GFN1_XTB, H2O_NUMS, differentiation="unrolled", maxiter=2
    )
    assert torch.isfinite(fn.system_forces(sys, H2O_POS)).all()

    with pytest.raises(SCFConvergenceError):
        fn.system_hessian(sys, H2O_POS)

    with pytest.raises(SCFConvergenceError):
        fn.system_polarizability(sys, H2O_POS)


def test_eligibility_predicate_and_fallbacks() -> None:
    """Eligibility predicate routes edge configs cleanly to system_energy fallback."""
    sys_gfn1 = _make_system(GFN1_XTB, H2O_NUMS)
    sys_gfn2 = _make_system(GFN2_XTB, H2O_NUMS)
    assert fn._can_use_fixed_ptilde(sys_gfn1, 0, None)
    assert fn._can_use_fixed_ptilde(sys_gfn2, 0, None)

    # GFN0, unrolled, maxiter=0, excluded scf, atomic Fermi partition
    assert not fn._can_use_fixed_ptilde(
        _make_system(GFN0_XTB, H2O_NUMS), 0, None
    )
    sys_unrolled = _make_system(GFN1_XTB, H2O_NUMS, differentiation="unrolled")
    assert not fn._can_use_fixed_ptilde(sys_unrolled, 0, None)
    assert fn._fixed_ptilde_available(sys_unrolled, 0, None)
    assert not fn._can_use_fixed_ptilde(
        _make_system(GFN1_XTB, H2O_NUMS, maxiter=0), 0, None
    )
    assert not fn._can_use_fixed_ptilde(
        _make_system(GFN1_XTB, H2O_NUMS, exclude=["scf"]), 0, None
    )

    sys_atomic = _make_system(GFN1_XTB, H2O_NUMS, fermi_partition="atomic")
    assert not fn._can_use_fixed_ptilde(sys_atomic, 0, None)
    assert torch.isfinite(fn.system_forces(sys_atomic, H2O_POS)).all()
    with pytest.raises(NotImplementedError, match="fermi_partition='atomic'"):
        fn.system_hessian(sys_atomic, H2O_POS)

    # Derivative-tracking charge, spin, or electronic temperature
    chrg_grad = torch.tensor(0.0, **DD64, requires_grad=True)
    spin_grad = torch.tensor(0.0, **DD64, requires_grad=True)
    assert not fn._can_use_fixed_ptilde(sys_gfn1, chrg_grad, None)
    assert not fn._can_use_fixed_ptilde(sys_gfn1, 0, spin_grad)

    etemp_grad = torch.tensor(300.0, **DD64, requires_grad=True)
    fermi_t = replace(sys_gfn1.config.scf.fermi, etemp=etemp_grad)  # type: ignore[arg-type]
    scf_t = replace(sys_gfn1.config.scf, fermi=fermi_t)
    sys_etemp = sys_gfn1.replace(config=replace(sys_gfn1.config, scf=scf_t))
    assert not fn._can_use_fixed_ptilde(sys_etemp, 0, None)

    # Non-converged implicit SCF (maxiter=1) raises SCFConvergenceError like system_energy
    sys_nc = _make_system(
        GFN1_XTB,
        H2O_NUMS,
        maxiter=1,
        x_atol=1.0e-12,
        x_atol_max=1.0e-12,
        force_convergence=False,
    )
    with pytest.raises(SCFConvergenceError):
        fn.system_energy(sys_nc, H2O_POS)

    with pytest.raises(SCFConvergenceError):
        fn.system_forces(sys_nc, H2O_POS)

    with pytest.raises(SCFConvergenceError):
        fn.system_dipole(sys_nc, H2O_POS)

    # Tight maxiter that satisfies user x_atol=1e-4 but not 1e-8 falls back cleanly
    sys_default = _make_system(GFN2_XTB, H2O_NUMS)
    iters_loose = int(sys_default.singlepoint(H2O_POS).iterations)
    sys_tight_maxiter = _make_system(GFN2_XTB, H2O_NUMS, maxiter=iters_loose)
    assert torch.isfinite(fn.system_forces(sys_tight_maxiter, H2O_POS)).all()

    # Default x_atol=1e-4 primal polish delivers < 1e-7 stationarity vs x_atol=1e-11
    sys_tight = _make_system(
        GFN2_XTB, H2O_NUMS, x_atol=1.0e-11, x_atol_max=1.0e-11
    )
    torch.testing.assert_close(
        fn.system_forces(sys_default, H2O_POS),
        fn.system_forces(sys_tight, H2O_POS),
        atol=1.0e-7,
        rtol=0.0,
    )
    torch.testing.assert_close(
        fn.system_dipole(sys_default, H2O_POS),
        fn.system_dipole(sys_tight, H2O_POS),
        atol=1.0e-7,
        rtol=0.0,
    )

    # Unrolled non-converged SCF falls back cleanly to system_energy AD
    sys_unrolled_nc = _make_system(
        GFN1_XTB,
        H2O_NUMS,
        differentiation="unrolled",
        maxiter=1,
        x_atol=1.0e-12,
        x_atol_max=1.0e-12,
        force_convergence=False,
    )
    assert not fn._can_use_fixed_ptilde(sys_unrolled_nc, 0, None)
    torch.testing.assert_close(
        fn.system_forces(sys_unrolled_nc, H2O_POS),
        -_REF_GRAD_POS(sys_unrolled_nc, H2O_POS, 0, None, None, None),
        atol=1.0e-12,
        rtol=1.0e-12,
    )


def test_cholesky_and_p_orth_with_inactive_orbitals() -> None:
    """Cholesky factor pads inactive orbitals with identity and preserves symmetry."""
    raw = torch.tensor(
        [
            [1.0, 0.25, 0.9, -0.1],
            [0.2500001, 1.0, -0.7, 0.2],
            [0.3, 0.4, 5.0, 0.6],
            [-0.1, 0.2, -0.8, 1.0],
        ],
        **DD64,
    )
    omask = torch.tensor([True, True, False, True], dtype=torch.bool)
    l_chol = fn._cholesky_factor(raw, omask)
    s_sym = 0.5 * (raw + raw.mT)
    pair = omask[:, None] & omask[None, :]
    s_pad = torch.where(pair, s_sym, 0.0) + torch.diag_embed(
        (~omask).to(torch.float64)
    )
    torch.testing.assert_close(
        l_chol @ l_chol.mT, s_pad, atol=1.0e-13, rtol=1.0e-13
    )
    torch.testing.assert_close(float(l_chol[2, 2]), 1.0, atol=1e-12, rtol=1e-6)

    a = torch.tensor(
        [
            [0.6, -0.1, 0.0, 0.2],
            [-0.1, 0.8, 0.0, -0.15],
            [0.0, 0.0, 0.0, 0.0],
            [0.2, -0.15, 0.0, 0.5],
        ],
        **DD64,
    )
    p_tilde = l_chol.mT @ a @ l_chol
    p_rec = fn._p_orth_from_ptilde(l_chol, p_tilde)
    torch.testing.assert_close(p_rec, a, atol=1.0e-13, rtol=1.0e-13)
    torch.testing.assert_close(p_rec, p_rec.mT, atol=1.0e-14, rtol=1.0e-14)


def test_detached_first_order_skips_implicit_attach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-order inference skips attach_potential_root completely."""
    sys = _make_system(GFN2_XTB, H2O_NUMS, x_atol=1.0e-11, x_atol_max=1.0e-11)
    calc = Calculator(
        H2O_NUMS,
        get_param_module("gfn2", **DD64),
        opts={
            "method": labels.GFN2_XTB,
            "x_atol": 1.0e-11,
            "x_atol_max": 1.0e-11,
            "verbosity": 0,
        },
        **DD64,
    )
    ref_f = -_REF_GRAD_POS(sys, H2O_POS, 0, None, None, None)
    f0 = H2O_POS.new_zeros((3,))
    g0 = H2O_POS.new_zeros((3, 3))
    ref_d = _ref_dipole_fn(sys, H2O_POS, 0, None, f0, None)
    rows, cols = torch.tril_indices(3, 3).unbind()
    ref_q = (
        -3.0 * _REF_JAC_FGRAD(sys, H2O_POS, 0, None, None, g0)[..., rows, cols]
    )

    def _forbid_attach(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("attach_potential_root must not be called")

    monkeypatch.setattr(fn, "attach_potential_root", _forbid_attach)

    pos_req = H2O_POS.clone().requires_grad_(True)
    torch.testing.assert_close(
        fn.system_forces(sys, H2O_POS), ref_f, atol=1.0e-11, rtol=1.0e-11
    )
    torch.testing.assert_close(
        calc.forces(pos_req), ref_f, atol=1.0e-11, rtol=1.0e-11
    )
    torch.testing.assert_close(
        fn.system_dipole(sys, H2O_POS), ref_d, atol=1.0e-11, rtol=1.0e-11
    )
    torch.testing.assert_close(
        fn.system_quadrupole(sys, H2O_POS), ref_q, atol=1.0e-11, rtol=1.0e-11
    )


@pytest.mark.parametrize(
    "method",
    [
        # The GFN1 case runs by default; the GFN2 case (about 20 s) runs
        # nightly with the tests marked `slow`.
        GFN1_XTB,
        pytest.param(GFN2_XTB, marks=pytest.mark.slow),
    ],
    ids=["gfn1-tight", "gfn2-tight"],
)
def test_all_nine_derivatives_and_spectra_parity(method: Any) -> None:
    """All 9 derivative evaluators, IR, and Raman match stock system_energy AD."""
    tol_kw = {"x_atol": 1.0e-11, "x_atol_max": 1.0e-11}
    sys = _make_system(method, H2O_NUMS, **tol_kw)
    assert fn._can_use_fixed_ptilde(sys, 0, None)

    atol = 1.0e-10
    rtol = 1.0e-10

    f0 = H2O_POS.new_zeros((3,))
    g0 = H2O_POS.new_zeros((3, 3))
    rows, cols = torch.tril_indices(3, 3).unbind()

    ref_f = -_REF_GRAD_POS(sys, H2O_POS, 0, None, None, None)
    ref_h = _REF_HESS_POS(sys, H2O_POS, 0, None, None, None)
    ref_d = _ref_dipole_fn(sys, H2O_POS, 0, None, f0, None)
    ref_q = (
        -3.0 * _REF_JAC_FGRAD(sys, H2O_POS, 0, None, None, g0)[..., rows, cols]
    )
    ref_p = _REF_POL_FN(sys, H2O_POS, 0, None, f0, None)
    ref_dmu = _REF_DMU_DR_FN(sys, H2O_POS, 0, None, f0, None)
    ref_da = _REF_POL_POS_FN(sys, H2O_POS, 0, None, f0, None)
    ref_beta = _REF_POL_FIELD_FN(sys, H2O_POS, 0, None, f0, None)

    v = torch.tensor(
        [[0.0, 0.0, -0.5], [0.5, 0.1, 0.25], [-0.5, -0.1, 0.25]], **DD64
    )
    v = v / torch.linalg.vector_norm(v)
    ref_t3 = _ref_third_directional(sys, H2O_POS, v)

    got_f = fn.system_forces(sys, H2O_POS)
    got_h = fn.system_hessian(sys, H2O_POS)
    got_d = fn.system_dipole(sys, H2O_POS)
    got_q = fn.system_quadrupole(sys, H2O_POS)
    got_p = fn.system_polarizability(sys, H2O_POS)
    got_dmu = fn.system_dipole_deriv(sys, H2O_POS)
    got_da = fn.system_pol_deriv(sys, H2O_POS)
    got_beta = fn.system_hyperpolarizability(sys, H2O_POS)
    got_t3 = fn.system_third_order_directional(sys, H2O_POS, v)

    for got, ref in (
        (got_f, ref_f),
        (got_h, ref_h),
        (got_d, ref_d),
        (got_q, ref_q),
        (got_p, ref_p),
        (got_dmu, ref_dmu),
        (got_da, ref_da),
        (got_beta, ref_beta),
        (got_t3, ref_t3),
    ):
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

    # IR and Raman spectra parity against stock-AD vibrational/response tensors
    vr_ref = vib_analysis(sys.numbers, H2O_POS, ref_h)
    ir_got = fn.system_ir(sys, H2O_POS)
    raman_got = fn.system_raman(sys, H2O_POS)
    spec_tol = 1.0e-7
    torch.testing.assert_close(
        ir_got.freqs, vr_ref.freqs, atol=spec_tol, rtol=spec_tol
    )
    torch.testing.assert_close(
        ir_got.ints,
        ir_ints(ref_dmu, vr_ref.modes),
        atol=spec_tol,
        rtol=spec_tol,
    )
    r_ints_ref, r_depol_ref = raman_ints_depol(ref_da, vr_ref.modes)
    torch.testing.assert_close(
        raman_got.ints, r_ints_ref, atol=spec_tol, rtol=spec_tol
    )
    torch.testing.assert_close(
        raman_got.depol, r_depol_ref, atol=spec_tol, rtol=spec_tol
    )

    # Simultaneous non-zero electric field and field gradient on GFN2
    if method is GFN2_XTB:
        ef = torch.tensor([0.002, -0.001, 0.003], **DD64)
        fg = torch.tensor(
            [
                [0.001, 0.0005, 0.0],
                [0.0005, -0.001, 0.0002],
                [0.0, 0.0002, 0.0],
            ],
            **DD64,
        )
        torch.testing.assert_close(
            fn.system_forces(sys, H2O_POS, field=ef, field_grad=fg),
            -_REF_GRAD_POS(sys, H2O_POS, 0, None, ef, fg),
            atol=1.0e-10,
            rtol=1.0e-10,
        )
        torch.testing.assert_close(
            fn.system_dipole(sys, H2O_POS, field=ef, field_grad=fg),
            _ref_dipole_fn(sys, H2O_POS, 0, None, ef, fg),
            atol=1.0e-10,
            rtol=1.0e-10,
        )
        torch.testing.assert_close(
            fn.system_polarizability(sys, H2O_POS, field=ef, field_grad=fg),
            _REF_POL_FN(sys, H2O_POS, 0, None, ef, fg),
            atol=1.0e-10,
            rtol=1.0e-10,
        )


def test_degenerate_open_shell_aufbau_no_classicals_and_custom() -> None:
    """Parity holds for Td CH4, open-shell CH4+, T=0 Aufbau, no classicals, and custom Interaction."""
    tol = {"x_atol": 1.0e-11, "x_atol_max": 1.0e-11}

    # 1. Degenerate Td CH4 (GFN1 & GFN2)
    for method in (GFN1_XTB, GFN2_XTB):
        _assert_forces_and_hessian(
            _make_system(method, CH4_NUMS, **tol), CH4_POS
        )

    # 2. Open-shell CH4+ (chrg=1, spin=1)
    sys_open = _make_system(GFN2_XTB, CH4_NUMS, fermi_etemp=1000.0, **tol)
    pos_open = CH4_POS.clone()
    pos_open[1, 0] += 0.05
    _assert_forces_and_hessian(sys_open, pos_open, chrg=1, spin=1)

    # 3. T=0 Aufbau
    _assert_forces_and_hessian(
        _make_system(GFN2_XTB, H2O_NUMS, fermi_etemp=0.0, **tol), H2O_POS
    )

    # 4. No classical terms (classical split skipped) + default INTLEVEL_HCORE
    sys_nocls = _make_system(
        GFN1_XTB,
        H2O_NUMS,
        int_level=labels.INTLEVEL_HCORE,
        exclude=["rep", "disp", "hal"],
        **tol,
    )
    assert len(sys_nocls.classicals) == 0
    _assert_forces_and_hessian(sys_nocls, H2O_POS)

    # 5. Variational custom Interaction
    penalty = OnsiteShift(
        scale=torch.tensor(0.02, **DD64),
        hardness=torch.tensor(0.15, **DD64),
    )
    _assert_forces_and_hessian(
        _make_system(GFN1_XTB, H2O_NUMS, interaction=(penalty,), **tol), H2O_POS
    )


def test_vmap_create_graph_and_param_gradients() -> None:
    """External vmap, create_graph=True HVP, jacrev(forces), and d(forces)/d(param) work."""
    tol = {"x_atol": 1.0e-11, "x_atol_max": 1.0e-11}
    sys = _make_system(GFN2_XTB, H2O_NUMS, **tol)
    batch_pos = torch.stack([H2O_POS, H2O_POS * 1.03], dim=0)

    # External torch.func.vmap across all five derivative properties
    for prop in (
        sys.forces,
        sys.hessian,
        sys.dipole,
        sys.polarizability,
        sys.dipole_deriv,
    ):
        torch.testing.assert_close(
            torch.func.vmap(prop)(batch_pos)[0],
            prop(H2O_POS),
            atol=1.0e-12,
            rtol=1.0e-12,
        )

    # jacrev(system.forces) matches system_hessian
    h_ref = sys.hessian(H2O_POS)
    torch.testing.assert_close(
        -torch.func.jacrev(sys.forces)(H2O_POS),
        h_ref,
        atol=1.0e-11,
        rtol=1.0e-11,
    )

    # create_graph=True HVP via Calculator.forces
    calc = Calculator(
        H2O_NUMS,
        get_param_module("gfn2", **DD64),
        opts={"method": labels.GFN2_XTB, "verbosity": 0, **tol},
        **DD64,
    )
    pos_req = H2O_POS.clone().requires_grad_(True)
    f_cg = calc.forces(pos_req, create_graph=True)
    w = torch.arange(1, 10, **DD64).reshape(3, 3) / 10.0
    (hvp_cg,) = torch.autograd.grad((f_cg * w).sum(), pos_req)
    hvp_ref = -(h_ref * w[None, None, :, :]).sum(dim=(-2, -1))
    torch.testing.assert_close(hvp_cg, hvp_ref, atol=1.0e-11, rtol=1.0e-11)

    # Parameter gradients d(forces)/d(slater) and d(forces)/d(gam)
    cfg = Config.create(
        method=labels.GFN2_XTB, int_level=labels.INTLEVEL_QUADRUPOLE, **tol
    )
    for key in ("element.H.slater", "element.O.gam"):
        par = ParamModule(GFN2_XTB, **DD64)
        par.set_differentiable(key)
        calc_p = Calculator(
            H2O_NUMS,
            par,
            opts={"method": labels.GFN2_XTB, "verbosity": 0, **tol},
            **DD64,
        )
        f_p = calc_p.forces(H2O_POS, create_graph=True)
        (g_p,) = torch.autograd.grad((f_p * w).sum(), par.get(key))

        par_r = ParamModule(GFN2_XTB, **DD64)
        par_r.set_differentiable(key)
        sys_r = Model(par=par_r, config=cfg).setup(H2O_NUMS)
        pos_r = H2O_POS.clone().requires_grad_(True)
        e_r = fn.system_energy(sys_r, pos_r)
        (ge_r,) = torch.autograd.grad(e_r, pos_r, create_graph=True)
        (g_ref,) = torch.autograd.grad((-ge_r * w).sum(), par_r.get(key))
        torch.testing.assert_close(g_p, g_ref, atol=1.0e-11, rtol=1.0e-11)


def test_float32_dtype_propagation() -> None:
    """Float32 inputs preserve dtype and produce finite derivatives."""
    sys32 = _make_system(GFN2_XTB, H2O_NUMS, dd=DD32)
    pos32 = H2O_POS.to(torch.float32)
    for out in (
        fn.system_forces(sys32, pos32),
        fn.system_hessian(sys32, pos32),
        fn.system_dipole(sys32, pos32),
        fn.system_quadrupole(sys32, pos32),
        fn.system_polarizability(sys32, pos32),
        fn.system_dipole_deriv(sys32, pos32),
    ):
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
