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
"""Regression tests for variational Hellmann-Feynman and Wigner-(2n+1) SCF responses."""

from __future__ import annotations

import math

import pytest
import torch
from tad_mctc.tree import child

from dxtb import (
    GFN1_XTB,
    GFN2_XTB,
    Calculator,
    IndexHelper,
    ParamModule,
    labels,
)
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.properties import functional as prop_fn
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions.base import InteractionCache
from dxtb._src.components.interactions.solvation import GeneralizedBorn
from dxtb._src.typing import Any, Tensor, override
from dxtb.config import Config

_DD64 = {"device": torch.device("cpu"), "dtype": torch.float64}


class _QuarticAtomCache(InteractionCache):
    scale: Tensor = child()


class _QuarticAtomInteraction(Interaction):
    """Smooth nonlinear custom monopole interaction ``E_A = k_A q_A^4 / 4``."""

    k_val: Tensor = child()

    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> _QuarticAtomCache:
        del numbers, ihelp
        assert positions is not None
        r0 = (positions * positions).sum(dim=-1)
        return _QuarticAtomCache(scale=self.k_val * (1.0 + 0.05 * r0))

    @override
    def get_monopole_atom_energy(
        self, cache: _QuarticAtomCache, qat: Tensor, **_: Any
    ) -> Tensor:
        return 0.25 * cache.scale * (qat**4)

    @override
    def get_monopole_atom_potential(
        self, cache: _QuarticAtomCache, qat: Tensor, *_: Any, **__: Any
    ) -> Tensor:
        return cache.scale * (qat**3)


def _make_system(
    numbers: Tensor,
    *,
    method: object = GFN2_XTB,
    etemp: float = 300.0,
    mixer: str = "broyden",
    convergence: str = "standard",
    dtype: torch.dtype = torch.float64,
    interaction: tuple[Any, ...] = (),
) -> System:
    is_gfn2 = method is GFN2_XTB
    par = ParamModule(method, device=torch.device("cpu"), dtype=dtype)
    cfg = Config.create(
        method=labels.GFN2_XTB if is_gfn2 else labels.GFN1_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        differentiation="implicit",
        mixer=mixer,
        convergence=convergence,
        maxiter=80,
        fermi_etemp=etemp,
    )
    return Model(par=par, config=cfg, interaction=interaction).setup(numbers)


def _ref_dipole(
    sys: System,
    pos: Tensor,
    chrg: float,
    spin: float | None,
    f: Tensor,
    fg: Tensor | None,
) -> Tensor:
    return -prop_fn._JAC_E_FIELD(sys, pos, chrg, spin, f, fg)


def _ref_polarizability(
    sys: System,
    pos: Tensor,
    chrg: float,
    spin: float | None,
    f: Tensor,
    fg: Tensor | None,
) -> Tensor:
    return torch.func.jacrev(_ref_dipole, argnums=4)(
        sys, pos, chrg, spin, f, fg
    )


def _fd_pol_deriv(
    sys: System,
    pos: Tensor,
    chrg: float = 0.0,
    spin: float | None = None,
    f: Tensor | None = None,
    fg: Tensor | None = None,
    step: float = 5.0e-4,
) -> Tensor:
    """4-point central finite-difference reference for ``d(alpha)/dR``."""
    nat = int(pos.shape[0])
    out = pos.new_zeros((3, 3, nat, 3))
    for i in range(nat):
        for c in range(3):
            dp = torch.zeros_like(pos)
            dp[i, c] = step
            p_p2 = prop_fn.system_polarizability(
                sys, pos + 2.0 * dp, chrg, spin, f, fg
            )
            p_p1 = prop_fn.system_polarizability(
                sys, pos + dp, chrg, spin, f, fg
            )
            p_m1 = prop_fn.system_polarizability(
                sys, pos - dp, chrg, spin, f, fg
            )
            p_m2 = prop_fn.system_polarizability(
                sys, pos - 2.0 * dp, chrg, spin, f, fg
            )
            out[:, :, i, c] = (-p_p2 + 8.0 * p_p1 - 8.0 * p_m1 + p_m2) / (
                12.0 * step
            )
    return out


@pytest.mark.parametrize("method", [GFN1_XTB, GFN2_XTB])
def test_closed_shell_all_seven_responses_match_implicit_ad(
    method: object,
) -> None:
    """All 7 variational responses match implicit torch.func AD on H2O with fields."""
    nums = torch.tensor([8, 1, 1], dtype=torch.int64)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]], **_DD64
    )
    f0 = torch.tensor([0.008, -0.005, 0.004], **_DD64)
    fg0 = torch.tensor(
        [
            [0.003, 0.001, -0.002],
            [0.001, -0.002, 0.001],
            [-0.002, 0.001, -0.001],
        ],
        **_DD64,
    )
    sys = _make_system(nums, method=method, etemp=300.0)
    sys_ref = _make_system(
        nums, method=method, etemp=300.0, convergence="higher_order"
    )

    assert prop_fn._can_use_fast_response(sys, pos, 0.0, None, f0, fg0)

    f_fast = prop_fn.system_forces(sys, pos, 0.0, None, f0, fg0)
    h_fast = prop_fn.system_hessian(sys, pos, 0.0, None, f0, fg0)
    h_mat = prop_fn.system_hessian(sys, pos, 0.0, None, f0, fg0, matrix=True)
    dip_fast = prop_fn.system_dipole(sys, pos, 0.0, None, f0, fg0)
    quad_fast = prop_fn.system_quadrupole(sys, pos, 0.0, None, f0, fg0)
    pol_fast = prop_fn.system_polarizability(sys, pos, 0.0, None, f0, fg0)
    dmu_fast = prop_fn.system_dipole_deriv(sys, pos, 0.0, None, f0, fg0)
    dpol_fast = prop_fn.system_pol_deriv(sys, pos, 0.0, None, f0, fg0)

    f_ref = -prop_fn._GRAD_E_POS(sys_ref, pos, 0.0, None, f0, fg0)
    h_ref = prop_fn._HESS_E_POS(sys_ref, pos, 0.0, None, f0, fg0)
    dip_ref = _ref_dipole(sys_ref, pos, 0.0, None, f0, fg0)
    deriv_g = prop_fn._JAC_E_FGRAD(sys_ref, pos, 0.0, None, f0, fg0)
    rows, cols = torch.tril_indices(3, 3).unbind()
    quad_ref = -3.0 * deriv_g[rows, cols]
    pol_ref = _ref_polarizability(sys_ref, pos, 0.0, None, f0, fg0)
    dmu_ref = torch.func.jacrev(_ref_dipole, argnums=1)(
        sys_ref, pos, 0.0, None, f0, fg0
    )
    dpol_ref = _fd_pol_deriv(sys_ref, pos, 0.0, None, f0, fg0)

    torch.testing.assert_close(f_fast, f_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(h_fast, h_ref, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(
        h_mat, h_ref.reshape(9, 9), atol=1.0e-8, rtol=1.0e-8
    )
    torch.testing.assert_close(dip_fast, dip_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(quad_fast, quad_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(pol_fast, pol_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(dmu_fast, dmu_ref, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(dpol_fast, dpol_ref, atol=1.0e-6, rtol=1.0e-6)


@pytest.mark.parametrize("etemp", [0.0, 300.0])
def test_degenerate_ch4_and_benzene_responses(etemp: float) -> None:
    """Exact Td CH4 and D6h benzene MO degeneracies produce smooth, exact Hessians."""
    d = 2.05 / math.sqrt(3.0)
    nums_ch4 = torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64)
    pos_ch4 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ],
        **_DD64,
    )
    sys = _make_system(nums_ch4, method=GFN2_XTB, etemp=etemp, mixer="cdiis")
    sys_ref = _make_system(
        nums_ch4,
        method=GFN2_XTB,
        etemp=etemp,
        mixer="cdiis",
        convergence="higher_order",
    )
    f_fast = prop_fn.system_forces(sys, pos_ch4)
    h_fast = prop_fn.system_hessian(sys, pos_ch4)
    pol_fast = prop_fn.system_polarizability(sys, pos_ch4)
    dmu_fast = prop_fn.system_dipole_deriv(sys, pos_ch4)
    dpol_fast = prop_fn.system_pol_deriv(sys, pos_ch4)

    f_ref = -prop_fn._GRAD_E_POS(sys_ref, pos_ch4)
    h_ref = prop_fn._HESS_E_POS(sys_ref, pos_ch4)
    f_zero = torch.zeros((3,), **_DD64)
    pol_ref = _ref_polarizability(sys_ref, pos_ch4, 0.0, None, f_zero, None)
    dmu_ref = torch.func.jacrev(_ref_dipole, argnums=1)(
        sys_ref, pos_ch4, 0.0, None, f_zero, None
    )
    dpol_ref = _fd_pol_deriv(sys_ref, pos_ch4, 0.0, None, f_zero, None)

    torch.testing.assert_close(f_fast, f_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(h_fast, h_ref, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(pol_fast, pol_ref, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(dmu_fast, dmu_ref, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(dpol_fast, dpol_ref, atol=1.0e-6, rtol=1.0e-6)

    if etemp == 300.0:
        angles = [k * math.pi / 3.0 for k in range(6)]
        rc, rh = 2.63, 4.68
        nums_bz = torch.tensor([6] * 6 + [1] * 6, dtype=torch.int64)
        pos_bz = torch.tensor(
            [[rc * math.cos(a), rc * math.sin(a), 0.0] for a in angles]
            + [[rh * math.cos(a), rh * math.sin(a), 0.0] for a in angles],
            **_DD64,
        )
        sys_bz = _make_system(nums_bz, method=GFN2_XTB, etemp=300.0)
        h_bz = prop_fn.system_hessian(sys_bz, pos_bz, matrix=True)
        assert torch.isfinite(h_bz).all()
        torch.testing.assert_close(h_bz, h_bz.mT, atol=1.0e-12, rtol=1.0e-12)
        h_bz_4d = h_bz.reshape(12, 3, 12, 3)
        torch.testing.assert_close(
            h_bz_4d.sum(dim=0),
            torch.zeros((3, 12, 3), **_DD64),
            atol=1.0e-8,
            rtol=1.0e-8,
        )


def test_open_shell_ch4_cation_and_singlet_o2_smearing() -> None:
    """Open-shell doublet CH4+ and smeared biradicaloid O2 match implicit AD."""
    d = 2.06 / math.sqrt(3.0)
    nums_ch4 = torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64)
    pos_ch4 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ],
        **_DD64,
    )
    sys_cat = _make_system(nums_ch4, method=GFN2_XTB, etemp=300.0)
    sys_cat_ref = _make_system(
        nums_ch4, method=GFN2_XTB, etemp=300.0, convergence="higher_order"
    )
    f_cat = prop_fn.system_forces(sys_cat, pos_ch4, 1.0, 1.0)
    h_cat = prop_fn.system_hessian(sys_cat, pos_ch4, 1.0, 1.0)
    dmu_cat = prop_fn.system_dipole_deriv(sys_cat, pos_ch4, 1.0, 1.0)
    dpol_cat = prop_fn.system_pol_deriv(sys_cat, pos_ch4, 1.0, 1.0)

    f_zero = torch.zeros((3,), **_DD64)
    torch.testing.assert_close(
        f_cat,
        -prop_fn._GRAD_E_POS(sys_cat_ref, pos_ch4, 1.0, 1.0),
        atol=1.0e-8,
        rtol=1.0e-8,
    )
    torch.testing.assert_close(
        h_cat,
        prop_fn._HESS_E_POS(sys_cat_ref, pos_ch4, 1.0, 1.0),
        atol=1.0e-7,
        rtol=1.0e-7,
    )
    torch.testing.assert_close(
        dmu_cat,
        torch.func.jacrev(_ref_dipole, argnums=1)(
            sys_cat_ref, pos_ch4, 1.0, 1.0, f_zero, None
        ),
        atol=1.0e-7,
        rtol=1.0e-7,
    )
    torch.testing.assert_close(
        dpol_cat,
        _fd_pol_deriv(sys_cat_ref, pos_ch4, 1.0, 1.0, f_zero, None),
        atol=1.0e-6,
        rtol=1.0e-6,
    )

    nums_o2 = torch.tensor([8, 8], dtype=torch.int64)
    pos_o2 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.28]], **_DD64)
    sys_o2 = _make_system(nums_o2, method=GFN2_XTB, etemp=1500.0)
    sys_o2_ref = _make_system(
        nums_o2, method=GFN2_XTB, etemp=1500.0, convergence="higher_order"
    )
    torch.testing.assert_close(
        prop_fn.system_hessian(sys_o2, pos_o2),
        prop_fn._HESS_E_POS(sys_o2_ref, pos_o2),
        atol=1.0e-8,
        rtol=1.0e-8,
    )


def test_solvation_and_custom_nonlinear_interaction_parity() -> None:
    """GeneralizedBorn solvation and custom nonlinear Interactions match implicit AD."""
    nums = torch.tensor([3, 1], dtype=torch.int64)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.02]], **_DD64)
    gb = GeneralizedBorn.create(nums, 78.4, **_DD64)
    quartic = _QuarticAtomInteraction(k_val=torch.tensor(0.08, **_DD64))
    sys = _make_system(
        nums, method=GFN2_XTB, etemp=300.0, interaction=(gb, quartic)
    )
    sys_ref = _make_system(
        nums,
        method=GFN2_XTB,
        etemp=300.0,
        convergence="higher_order",
        interaction=(gb, quartic),
    )

    f_zero = torch.zeros((3,), **_DD64)
    torch.testing.assert_close(
        prop_fn.system_forces(sys, pos),
        -prop_fn._GRAD_E_POS(sys_ref, pos),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    torch.testing.assert_close(
        prop_fn.system_hessian(sys, pos),
        prop_fn._HESS_E_POS(sys_ref, pos),
        atol=1.0e-8,
        rtol=1.0e-8,
    )
    torch.testing.assert_close(
        prop_fn.system_polarizability(sys, pos),
        _ref_polarizability(sys_ref, pos, 0.0, None, f_zero, None),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    torch.testing.assert_close(
        prop_fn.system_dipole_deriv(sys, pos),
        torch.func.jacrev(_ref_dipole, argnums=1)(
            sys_ref, pos, 0.0, None, f_zero, None
        ),
        atol=1.0e-8,
        rtol=1.0e-8,
    )
    torch.testing.assert_close(
        prop_fn.system_pol_deriv(sys, pos),
        _fd_pol_deriv(sys_ref, pos, 0.0, None, f_zero, None),
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_vmap_conformer_calculator_and_nested_outer_transforms() -> None:
    """Conformer vmap Calculator matches serial; outer jacrev(forces) and create_graph work."""
    nums_1d = torch.tensor([8, 1, 1], dtype=torch.int64)
    nums_b = nums_1d.unsqueeze(0).expand(3, -1).clone()
    pos0 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]], **_DD64
    )
    pos_b = torch.stack([pos0, pos0 * 1.02, pos0 * 0.98], dim=0)
    opts = {
        "int_driver": "pytorch",
        "int_level": labels.INTLEVEL_QUADRUPOLE,
        "differentiation": "implicit",
        "verbosity": 0,
    }
    calc_b = Calculator(nums_b, GFN2_XTB, opts=opts, **_DD64)
    calc_s = Calculator(nums_1d, GFN2_XTB, opts=opts, **_DD64)
    assert calc_b._plan.groups[0].use_vmap

    fg0 = torch.eye(3, **_DD64) * 0.002
    fg_b = fg0.unsqueeze(0).expand(3, 3, 3).clone()
    f_b = calc_b.forces(pos_b)
    h_b = calc_b.hessian(pos_b)
    dip_b = calc_b.dipole(pos_b)
    quad_b = calc_b.quadrupole(pos_b, field_grad=fg_b)
    pol_b = calc_b.polarizability(pos_b)
    ir_b = calc_b.ir(pos_b)
    ram_b = calc_b.raman(pos_b)

    for k in range(3):
        torch.testing.assert_close(
            f_b[k], calc_s.forces(pos_b[k]), atol=1.0e-11, rtol=1.0e-11
        )
        torch.testing.assert_close(
            h_b[k], calc_s.hessian(pos_b[k]), atol=1.0e-10, rtol=1.0e-10
        )
        torch.testing.assert_close(
            dip_b[k], calc_s.dipole(pos_b[k]), atol=1.0e-11, rtol=1.0e-11
        )
        torch.testing.assert_close(
            quad_b[k],
            calc_s.quadrupole(pos_b[k], field_grad=fg0),
            atol=1.0e-11,
            rtol=1.0e-11,
        )
        torch.testing.assert_close(
            pol_b[k],
            calc_s.polarizability(pos_b[k]),
            atol=1.0e-11,
            rtol=1.0e-11,
        )
    ir_0 = calc_s.ir(pos_b[0])
    ram_0 = calc_s.raman(pos_b[0])
    torch.testing.assert_close(
        ir_b.ints[0], ir_0.ints, atol=1.0e-7, rtol=1.0e-7
    )
    torch.testing.assert_close(
        ram_b.ints[0], ram_0.ints, atol=1.0e-7, rtol=1.0e-7
    )

    # Nested outer torch.func transform (-jacrev(calc_s.forces)) routes via smooth AD
    hess_outer = -torch.func.jacrev(calc_s.forces)(pos0)
    torch.testing.assert_close(
        hess_outer, calc_s.hessian(pos0), atol=1.0e-8, rtol=1.0e-8
    )

    # create_graph=True builds valid higher-order autograd graphs
    pos_req = pos0.clone().requires_grad_(True)
    f_graph = calc_s.forces(pos_req, create_graph=True)
    assert f_graph.requires_grad
    (g_f,) = torch.autograd.grad(f_graph.sum(), pos_req)
    torch.testing.assert_close(
        -g_f, calc_s.hessian(pos0).sum(dim=(0, 1)), atol=1.0e-8, rtol=1.0e-8
    )


def test_float32_dtype_propagation() -> None:
    """All 7 variational responses preserve float32 dtype without promotion leaks."""
    nums = torch.tensor([8, 1, 1], dtype=torch.int64)
    pos32 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        dtype=torch.float32,
    )
    fg32 = torch.eye(3, dtype=torch.float32) * 0.002
    sys32 = _make_system(nums, method=GFN2_XTB, dtype=torch.float32)
    for out in (
        prop_fn.system_forces(sys32, pos32),
        prop_fn.system_hessian(sys32, pos32),
        prop_fn.system_dipole(sys32, pos32),
        prop_fn.system_quadrupole(sys32, pos32, field_grad=fg32),
        prop_fn.system_polarizability(sys32, pos32),
        prop_fn.system_dipole_deriv(sys32, pos32),
        prop_fn.system_pol_deriv(sys32, pos32),
    ):
        assert out.dtype is torch.float32
        assert bool(torch.isfinite(out).all())
