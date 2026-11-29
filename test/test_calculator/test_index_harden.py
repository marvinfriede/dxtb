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
"""Regression tests for 1D System(Node) setup, AD transforms, and Dynamo kernels."""

from __future__ import annotations

import pytest
import torch
from tad_mctc.exceptions import StructureError
from torch.utils._pytree import tree_flatten, tree_unflatten

from dxtb import GFN2_XTB, labels
from dxtb._src.calculators.model import Model, ModelParameterNode, System
from dxtb._src.calculators.singlepoint import build_integral_matrices
from dxtb._src.integral.driver.pytorch import build_overlap, evaluate_moments
from dxtb._src.param import ParamModule
from dxtb._src.typing import Tensor
from dxtb.config import Config


def _build_water_systems() -> (
    tuple[Model, ParamModule, System, System, Tensor, Tensor]
):
    """Build 1D OH2 ([8, 1, 1]) and HOH ([1, 8, 1]) Systems."""
    nums_oh2 = torch.tensor([8, 1, 1], dtype=torch.int64)
    nums_hoh = torch.tensor([1, 8, 1], dtype=torch.int64)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
        dtype=torch.float64,
    )
    pos_batch = torch.stack([pos, pos * 1.02], dim=0)
    par = ParamModule(GFN2_XTB, dtype=torch.float64)
    cfg = Config.create(
        method=labels.GFN2_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        differentiation="unrolled",
        maxiter=12,
    )
    model = Model(par=par, config=cfg)
    return (
        model,
        par,
        model.setup(nums_oh2),
        model.setup(nums_hoh),
        pos,
        pos_batch,
    )


def test_strictly_1d_model_setup_validation() -> None:
    """Model.setup enforces strictly 1D single-molecule atomic numbers."""
    model, _, sys_oh2, sys_hoh, _, _ = _build_water_systems()
    assert sys_oh2.batch_mode == 0 and sys_hoh.batch_mode == 0
    assert not torch.equal(
        sys_oh2.ihelp.atom_to_unique, sys_hoh.ihelp.atom_to_unique
    )

    for bad_bm in (1, 2):
        with pytest.raises(ValueError, match="1D"):
            model.setup(sys_oh2.numbers, batch_mode=bad_bm)

    with pytest.raises(ValueError, match="1D"):
        model.setup(torch.tensor([[8, 1, 1], [8, 1, 1]], dtype=torch.int64))

    with pytest.raises(StructureError):
        model.setup(torch.tensor([8, 0, 1], dtype=torch.int64))

    with pytest.raises(StructureError):
        model.setup(torch.tensor([999, 1], dtype=torch.int64))


def test_ad_transforms_and_setup_functional() -> None:
    """1D System(Node) and Model.setup_functional compose cleanly under torch.func."""
    _, _, sys_oh2, _, pos, pos_batch = _build_water_systems()
    ref_e = sys_oh2.energy(pos)

    vmap_e = torch.func.vmap(sys_oh2.energy)(pos_batch)
    torch.testing.assert_close(vmap_e[0], ref_e, atol=1e-12, rtol=1e-12)
    _, jvp_val = torch.func.jvp(sys_oh2.energy, (pos,), (torch.ones_like(pos),))
    grad_rev = torch.func.jacrev(sys_oh2.energy)(pos)
    grad_fwd = torch.func.jacfwd(sys_oh2.energy)(pos)
    torch.testing.assert_close(grad_rev, grad_fwd, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(grad_rev.sum(), jvp_val, atol=1e-9, rtol=1e-9)
    batch_grad = torch.func.vmap(torch.func.jacrev(sys_oh2.energy))(pos_batch)
    torch.testing.assert_close(batch_grad[0], grad_rev, atol=1e-11, rtol=1e-11)

    p_mod = ParamModule(GFN2_XTB, dtype=torch.float64)
    p_mod.set_differentiable("element.O.slater")
    m_local = Model(par=p_mod, config=sys_oh2.config)
    base_ptree = m_local.parameter_tree
    target_orig = p_mod.get("element.O.slater")
    base_slater = target_orig.detach().clone()
    leaves_orig, spec_orig = tree_flatten(base_ptree)

    def energy_from_slater(o_slater: Tensor) -> Tensor:
        new_leaves = [
            o_slater if leaf is target_orig else leaf for leaf in leaves_orig
        ]
        ptree: ModelParameterNode = tree_unflatten(new_leaves, spec_orig)
        s_valid = m_local.setup_functional(sys_oh2.numbers, ptree)
        return torch.func.vmap(s_valid.energy)(pos_batch).sum()

    g_rev = torch.func.jacrev(energy_from_slater)(base_slater)
    g_fwd = torch.func.jacfwd(energy_from_slater)(base_slater)
    _, jvp_slater = torch.func.jvp(
        energy_from_slater, (base_slater,), (torch.ones_like(base_slater),)
    )
    torch.testing.assert_close(g_rev, g_fwd, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(g_rev.sum(), jvp_slater, atol=1e-9, rtol=1e-9)


def test_inference_mode_and_node_dtype_conversion() -> None:
    """Inference-mode setup and Node.to dtype conversion preserve invariants."""
    model, _, sys_oh2, _, pos, _ = _build_water_systems()
    ref_e = sys_oh2.energy(pos)

    with torch.inference_mode():
        inf_t = torch.tensor([8, 1, 1], dtype=torch.int64)
        sys_inf = model.setup(inf_t)
        e_inf = sys_inf.singlepoint(pos.clone()).energy.sum()
        torch.testing.assert_close(e_inf.clone(), ref_e, atol=1e-12, rtol=1e-12)

    conv_sys = sys_oh2.to(dtype=torch.float32)
    assert conv_sys.dtype == torch.float32
    assert conv_sys.numbers.dtype == torch.int64
    assert conv_sys.ihelp.atom_to_unique.dtype == torch.int64
    e32 = conv_sys.energy(pos.to(torch.float32))
    assert e32.dtype == torch.float32


@pytest.mark.skipif(
    not torch._dynamo.is_dynamo_supported(),
    reason="torch.compile is not supported for this Python/torch combination",
)
def test_dynamo_fullgraph_kernels() -> None:
    """Pure integral/multipole kernels compile fullgraph."""
    _, _, sys_oh2, _, pos, _ = _build_water_systems()
    assert sys_oh2.integral_setup is not None
    assert sys_oh2.integral_setup.pytorch is not None
    assert sys_oh2.h0_setup is not None
    pt_setup = sys_oh2.integral_setup.pytorch
    chrg0 = torch.tensor(0.0, dtype=pos.dtype)

    def fn_ovlp(p: Tensor) -> Tensor:
        return build_overlap(pt_setup, p)

    def fn_mom(p: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return evaluate_moments(pt_setup, p, labels.INTLEVEL_QUADRUPOLE)

    def fn_int_mats(p: Tensor) -> tuple[Tensor, Tensor]:
        assert sys_oh2.integral_setup is not None
        assert sys_oh2.h0_setup is not None
        mats, _ = build_integral_matrices(
            sys_oh2.integral_setup, sys_oh2.h0_setup, sys_oh2.ihelp, p, chrg0
        )
        return mats.overlap, mats.hcore

    torch._dynamo.reset()
    torch.testing.assert_close(
        torch.compile(fn_ovlp, backend="aot_eager", fullgraph=True)(pos),
        fn_ovlp(pos),
    )
    comp_mom = torch.compile(fn_mom, backend="aot_eager", fullgraph=True)(pos)
    ref_mom = fn_mom(pos)
    for actual, expected in zip(comp_mom, ref_mom):
        torch.testing.assert_close(actual, expected)

    comp_mats = torch.compile(fn_int_mats, backend="aot_eager", fullgraph=True)(
        pos
    )
    ref_mats = fn_int_mats(pos)
    for actual, expected in zip(comp_mats, ref_mats):
        torch.testing.assert_close(actual, expected)
