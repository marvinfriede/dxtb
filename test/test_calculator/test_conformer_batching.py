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
"""Tests for external ``torch.func.vmap`` CREST conformers and 2D padded compat."""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, ParamModule, labels
from dxtb._src.calculators.batch import PaddedBatch, SingleSystem, pad_atom_axes

DTYPE = torch.float64
TOL = {"atol": 1.0e-8, "rtol": 1.0e-8}

_OPTS = {
    "int_driver": labels.INTDRIVER_PYTORCH,
    "int_level": labels.INTLEVEL_QUADRUPOLE,
    "differentiation": "unrolled",
    "maxiter": 60,
    "fermi_etemp": 300.0,
    "verbosity": 0,
}

_H2O = torch.tensor([8, 1, 1], dtype=torch.int64)
_H2 = torch.tensor([1, 1], dtype=torch.int64)


def _h2o_conformers(
    count: int = 3, *, dtype: torch.dtype = DTYPE
) -> torch.Tensor:
    base = torch.tensor(
        [[0.0, 0.0, 0.0], [0.82, 0.0, 0.61], [-0.82, 0.0, 0.61]], dtype=dtype
    )
    out = []
    for k in range(count):
        p = base.clone()
        p[1, 0] += 0.04 * (k - 1)
        p[2, 2] -= 0.03 * k
        out.append(p)

    return torch.stack(out, dim=0)


def _h2_geometry(shift: float = 0.0) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.42 + shift]], dtype=DTYPE
    )


def test_crest_external_vmap_properties_match_serial() -> None:
    """External ``torch.func.vmap`` over 1D Calculator methods matches serial."""
    pos_3d = _h2o_conformers(3)
    calc = Calculator(_H2O, GFN2_XTB, opts=_OPTS, dtype=DTYPE)
    assert calc.batch_mode == 0
    assert isinstance(calc._runner, SingleSystem)

    # Singlepoint
    res_b = torch.func.vmap(calc.singlepoint)(pos_3d)
    assert res_b.energy.shape == (3, 3)
    for b in range(3):
        ref = calc.singlepoint(pos_3d[b])
        torch.testing.assert_close(res_b.energy[b], ref.energy, **TOL)
        assert res_b.charges is not None and ref.charges is not None
        torch.testing.assert_close(
            res_b.charges.mono[b], ref.charges.mono, **TOL
        )

    # Scalar & derivative properties
    for name in (
        "energy",
        "forces",
        "hessian",
        "dipole",
        "polarizability",
        "bond_orders",
    ):
        actual = torch.func.vmap(getattr(calc, name))(pos_3d)
        expected = torch.stack(
            [getattr(calc, name)(pos_3d[b]) for b in range(3)], dim=0
        )
        torch.testing.assert_close(actual, expected, **TOL)

    # 1D Calculator rejects 3D positions directly (CREST uses external vmap).
    with pytest.raises(ValueError, match="shape"):
        calc.singlepoint(pos_3d)

    # 1D Calculator accepts batch_mode=0 and rejects batch_mode 1/2.
    assert (
        Calculator(
            _H2O, GFN2_XTB, opts=_OPTS, batch_mode=0, dtype=DTYPE
        ).batch_mode
        == 0
    )
    for bad_bm in (1, 2):
        with pytest.raises(ValueError, match="1D"):
            Calculator(
                _H2O, GFN2_XTB, opts=_OPTS, batch_mode=bad_bm, dtype=DTYPE
            )


def test_crest_external_vmap_shared_and_per_conformer_perturbations() -> None:
    """External vmap handles shared (in_dims=None) and per-conformer (in_dims=0) args."""
    pos_3d = _h2o_conformers(3)
    calc = Calculator(_H2O, GFN1_XTB, opts=_OPTS, dtype=DTYPE)

    field_1d = torch.tensor([0.002, -0.001, 0.0015], dtype=DTYPE)
    fg_2d = torch.eye(3, dtype=DTYPE) * 0.0005
    e_shared = torch.func.vmap(
        calc.energy, in_dims=(0, None, None, None, None)
    )(pos_3d, 0.0, 0.0, field_1d, fg_2d)
    for b in range(3):
        ref = calc.energy(
            pos_3d[b], chrg=0.0, spin=0.0, field=field_1d, field_grad=fg_2d
        )
        torch.testing.assert_close(e_shared[b], ref, **TOL)

    chrg_b = torch.tensor([0.0, 1.0, -1.0], dtype=DTYPE)
    spin_b = torch.tensor([0.0, 1.0, 1.0], dtype=DTYPE)
    field_b = torch.stack([field_1d, -field_1d, 0.5 * field_1d], dim=0)
    fg_b = torch.stack([fg_2d, -fg_2d, 2.0 * fg_2d], dim=0)
    e_per = torch.func.vmap(calc.energy, in_dims=(0, 0, 0, 0, 0))(
        pos_3d, chrg_b, spin_b, field_b, fg_b
    )
    for b in range(3):
        ref = calc.energy(
            pos_3d[b],
            chrg=chrg_b[b],
            spin=spin_b[b],
            field=field_b[b],
            field_grad=fg_b[b],
        )
        torch.testing.assert_close(e_per[b], ref, **TOL)


def test_crest_external_vmap_gradients_positions_and_param_module() -> None:
    """External vmap preserves conformer-local position and ParamModule gradients."""
    par = ParamModule(GFN1_XTB, dtype=DTYPE)
    par.set_differentiable("element.H.arep")
    p_param = par.get("element.H.arep", unwrapped=False).param
    calc = Calculator(_H2O, par, opts=_OPTS, dtype=DTYPE)

    pos_3d = _h2o_conformers(3).requires_grad_(True)
    e_b = torch.func.vmap(calc.energy)(pos_3d)
    g_pos, g_par = torch.autograd.grad(e_b.sum(), (pos_3d, p_param))

    # Conformer isolation: dE[1]/dpos[b != 1] == 0.
    pos_iso = _h2o_conformers(3).requires_grad_(True)
    e_iso = torch.func.vmap(calc.energy)(pos_iso)
    (g_lane1,) = torch.autograd.grad(e_iso[1], pos_iso)
    assert torch.all(g_lane1[0] == 0.0)
    assert torch.all(g_lane1[2] == 0.0)
    assert torch.count_nonzero(g_lane1[1]) > 0

    ref_g_pos = []
    ref_g_par = torch.zeros_like(p_param)
    for b in range(3):
        pb = pos_3d[b].detach().clone().requires_grad_(True)
        eb = calc.energy(pb)
        gp, gpar = torch.autograd.grad(eb, (pb, p_param))
        ref_g_pos.append(gp)
        ref_g_par = ref_g_par + gpar

    torch.testing.assert_close(g_pos, torch.stack(ref_g_pos, dim=0), **TOL)
    torch.testing.assert_close(g_par, ref_g_par, **TOL)


def test_batch_mode2_compat_parity_and_validation() -> None:
    """Legacy batch_mode=2 shares one System and rejects heterogeneous rows."""
    pos_3d = _h2o_conformers(2)
    nums_2d = _H2O.unsqueeze(0).expand(2, -1).clone()
    calc_1d = Calculator(_H2O, GFN1_XTB, opts=_OPTS, dtype=DTYPE)
    calc_bm2 = Calculator(
        nums_2d, GFN1_XTB, opts=_OPTS, batch_mode=2, dtype=DTYPE
    )
    assert calc_bm2.batch_mode == 2
    assert isinstance(calc_bm2._runner, PaddedBatch)
    assert len(calc_bm2.systems) == 1
    assert calc_bm2.system is calc_bm2.systems[0]

    torch.testing.assert_close(
        calc_bm2.energy(pos_3d),
        torch.func.vmap(calc_1d.energy)(pos_3d),
        **TOL,
    )
    torch.testing.assert_close(
        calc_bm2.forces(pos_3d),
        torch.func.vmap(calc_1d.forces)(pos_3d),
        **TOL,
    )
    torch.testing.assert_close(
        calc_bm2.bond_orders(pos_3d),
        torch.func.vmap(calc_1d.bond_orders)(pos_3d),
        **TOL,
    )

    with pytest.raises(ValueError, match="identical unpadded"):
        Calculator(
            torch.tensor([[8, 1, 1], [1, 1, 0]], dtype=torch.int64),
            GFN1_XTB,
            opts=_OPTS,
            batch_mode=2,
            dtype=DTYPE,
        )

    with pytest.raises(ValueError, match="positions shape"):
        calc_bm2.singlepoint(_h2o_conformers(3))


def test_batch_mode1_heterogeneous_compat_parity() -> None:
    """Heterogeneous right-padded batch_mode=1 matches 1D serial per molecule."""
    nums = torch.tensor([[8, 1, 1], [1, 1, 0], [8, 1, 1]], dtype=torch.int64)
    p0, p2 = _h2o_conformers(2)
    p1 = _h2_geometry()
    pos_pad = pad_atom_axes((p0, p1, p2), 3, (0,))

    calc_b = Calculator(nums, GFN1_XTB, opts=_OPTS, dtype=DTYPE)
    assert calc_b.batch_mode == 1
    assert isinstance(calc_b._runner, PaddedBatch)
    assert len(calc_b.systems) == 3
    assert calc_b.systems[0] is calc_b.systems[2]
    calc_b32 = calc_b.to(dtype=torch.float32)
    assert calc_b32.systems[0] is calc_b32.systems[2]
    with pytest.raises(AttributeError):
        _ = calc_b.system

    res_b = calc_b.singlepoint(pos_pad)
    f_b = calc_b.forces(pos_pad)
    bo_b = calc_b.bond_orders(pos_pad)

    for idx, (n_1d, p_1d) in enumerate(((_H2O, p0), (_H2, p1), (_H2O, p2))):
        nat = int(n_1d.shape[0])
        c1 = Calculator(n_1d, GFN1_XTB, opts=_OPTS, dtype=DTYPE)
        r1 = c1.singlepoint(p_1d)
        f1 = c1.forces(p_1d)
        bo1 = c1.bond_orders(p_1d)
        torch.testing.assert_close(res_b.energy[idx, :nat], r1.energy, **TOL)
        torch.testing.assert_close(f_b[idx, :nat], f1, **TOL)
        torch.testing.assert_close(bo_b[idx, :nat, :nat], bo1, **TOL)
        if nat < 3:
            assert torch.all(res_b.energy[idx, nat:] == 0.0)
            assert torch.all(f_b[idx, nat:] == 0.0)
            assert torch.all(bo_b[idx, nat:, :] == 0.0)
            assert torch.all(bo_b[idx, :, nat:] == 0.0)
