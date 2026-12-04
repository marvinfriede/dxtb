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
WP-SCF-INDEX-CLOSURE tests for single canonical SCF IndexHelper ownership,
retired dual-index plumbing, and SCF evaluation without a System.
"""

from __future__ import annotations

import inspect
from dataclasses import fields, replace

import pytest
import torch
from tad_mctc.tree import stack
from torch.func import jacfwd, jacrev, jvp, vmap

import dxtb._src.scf as scf_pkg
import dxtb._src.scf.data as scf_data
import dxtb._src.scf.iterator as scf_iterator
from dxtb import GFN0_XTB, GFN1_XTB, GFN2_XTB, Calculator, IndexHelper, labels
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.singlepoint import (
    _build_entries,
    build_integral_matrices,
)
from dxtb._src.components.interactions import InteractionList
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.param import ParamModule
from dxtb._src.scf.data import InteractionEntry, SCFInputs, setup_scf_inputs
from dxtb._src.scf.iterator import get_refocc, solve
from dxtb._src.scf.map import scf_map
from dxtb._src.typing import Tensor
from dxtb.config import Config, ConfigSCF

from ..utils import interaction_entries, make_basis, pytorch_setup


def _water_fixtures() -> tuple[Model, ParamModule, System, System, Tensor]:
    """Return GFN2 Model, ParamModule, OH2/HOH Systems, and geometry."""
    par = ParamModule(GFN2_XTB, dtype=torch.float64)
    cfg = Config.create(
        method=labels.GFN2_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        maxiter=30,
    )
    model = Model(par=par, config=cfg)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
        dtype=torch.float64,
    )
    sys_oh2 = model.setup(torch.tensor([8, 1, 1], dtype=torch.int64))
    sys_hoh = model.setup(torch.tensor([1, 8, 1], dtype=torch.int64))
    return model, par, sys_oh2, sys_hoh, pos


def test_dual_index_plumbing_removed_and_single_index_signatures() -> None:
    """Verify core_index/core_index_owner/solve_with_core_index are removed."""
    assert not hasattr(scf_pkg, "solve_with_core_index")
    assert not hasattr(scf_iterator, "solve_with_core_index")
    assert not hasattr(scf_iterator, "_solve_impl")

    for fn in (setup_scf_inputs, solve):
        param_names = set(inspect.signature(fn).parameters)
        assert "ihelp" in param_names
        assert "core_index" not in param_names
        assert "core_index_owner" not in param_names


def test_single_index_identity_and_single_check_per_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify scf_inputs.index is system.ihelp across singlepoint, Node.to, and batching."""
    _, par, sys_oh2, _, pos = _water_fixtures()
    captured_inputs: list[SCFInputs] = []
    orig_core = scf_data.setup_scf_inputs

    def spy_core(*args, **kwargs) -> SCFInputs:
        out = orig_core(*args, **kwargs)
        captured_inputs.append(out)
        return out

    monkeypatch.setattr(scf_data, "setup_scf_inputs", spy_core)
    monkeypatch.setattr(scf_iterator, "setup_scf_inputs", spy_core)

    captured_inputs.clear()
    res_sp = sys_oh2.singlepoint(pos)
    assert len(captured_inputs) == 1
    assert captured_inputs[0].index is sys_oh2.ihelp

    captured_inputs.clear()
    e_ref = sys_oh2.energy(pos)
    assert len(captured_inputs) == 1
    assert captured_inputs[0].index is sys_oh2.ihelp
    torch.testing.assert_close(
        res_sp.energy.sum(), e_ref, atol=1e-12, rtol=1e-12
    )

    equiv_ihelp = IndexHelper.from_numbers(sys_oh2.numbers.clone(), par)
    assert equiv_ihelp is not sys_oh2.ihelp
    equiv_sys = sys_oh2.replace(ihelp=equiv_ihelp)
    captured_inputs.clear()
    e_equiv = equiv_sys.energy(pos)
    assert len(captured_inputs) == 1
    assert captured_inputs[0].index is equiv_ihelp
    torch.testing.assert_close(e_equiv, e_ref, atol=1e-12, rtol=1e-12)

    conv_sys = sys_oh2.to(dtype=torch.float32)
    captured_inputs.clear()
    res_f32 = conv_sys.singlepoint(pos.to(torch.float32))
    assert len(captured_inputs) == 1
    assert captured_inputs[0].index is conv_sys.ihelp
    assert res_f32.energy.dtype is torch.float32

    calc_grp = Calculator(
        torch.stack((sys_oh2.numbers, sys_oh2.numbers)),
        par,
        opts=sys_oh2.config,
        dtype=torch.float64,
        batch_mode=2,
    )
    captured_inputs.clear()
    grouped_res = calc_grp.singlepoint(torch.stack((pos, pos * 1.01)))
    assert captured_inputs and all(
        inp.index is calc_grp.system.ihelp for inp in captured_inputs
    )
    torch.testing.assert_close(
        grouped_res.energy[0].sum(), e_ref, atol=1e-11, rtol=1e-11
    )

    calc_het = Calculator(
        torch.tensor([[8, 1, 1], [1, 1, 0]], dtype=torch.int64),
        par,
        opts=sys_oh2.config,
        dtype=torch.float64,
    )
    pos_h2_pad = torch.zeros_like(pos)
    pos_h2_pad[:2] = pos[:2]
    captured_inputs.clear()
    packed_res = calc_het.singlepoint(torch.stack((pos, pos_h2_pad)))
    assert [inp.index for inp in captured_inputs] == [
        s.ihelp for s in calc_het.systems
    ]
    torch.testing.assert_close(
        packed_res.energy[0].sum(), e_ref, atol=1e-11, rtol=1e-11
    )

    assert sys_oh2.integral_setup is not None
    assert sys_oh2.h0_setup is not None
    assert sys_oh2.refocc is not None
    standalone_ih = IndexHelper.from_numbers(sys_oh2.numbers.clone(), par)
    chrg0 = torch.tensor([0.0], dtype=torch.float64)
    st_mats = build_integral_matrices(
        sys_oh2.integral_setup, sys_oh2.h0_setup, standalone_ih, pos, chrg0
    )
    st_entries = interaction_entries(
        sys_oh2.interactions, sys_oh2.numbers, pos, standalone_ih
    )
    captured_inputs.clear()
    solve(
        sys_oh2.numbers,
        pos,
        chrg0,
        None,
        st_entries,
        standalone_ih,
        sys_oh2.config.scf,
        st_mats,
        sys_oh2.refocc,
    )
    assert len(captured_inputs) == 1
    assert captured_inputs[0].index is standalone_ih
    monkeypatch.undo()


def test_conformer_transforms_and_inference_mode() -> None:
    """Conformer Calculator, nested vmap + jacrev, and inference_mode work cleanly."""
    model, par, sys_oh2, _, pos = _water_fixtures()
    pos_batch = torch.stack([pos, pos * 1.02], dim=0)
    ref_e = sys_oh2.energy(pos)
    ref_g = jacrev(sys_oh2.energy)(pos)

    calc_b2 = Calculator(
        torch.stack([sys_oh2.numbers, sys_oh2.numbers]),
        par,
        opts={"batch_mode": 2, "verbosity": 0, "maxiter": 30},
        dtype=torch.float64,
    )
    e_b2 = calc_b2.energy(pos_batch)
    torch.testing.assert_close(e_b2[0], ref_e, atol=1e-9, rtol=1e-9)

    nested_g = vmap(jacrev(sys_oh2.energy))(pos_batch)
    torch.testing.assert_close(nested_g[0], ref_g, atol=1e-10, rtol=1e-10)

    with torch.inference_mode():
        inf_sys = model.setup(sys_oh2.numbers.clone())
        e_inf = inf_sys.singlepoint(pos.clone()).energy.sum()
        torch.testing.assert_close(e_inf, ref_e, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(
    not torch._dynamo.is_dynamo_supported(),
    reason="torch.compile is not supported for this Python/torch combination",
)
def test_scf_dynamo_capture_and_post_compile_mutation_guard() -> None:
    """Cover B7 item 12: fullgraph pure SCF step and compiled System guard."""
    par1_comp = ParamModule(GFN1_XTB, dtype=torch.float64)
    nums_h2 = torch.tensor([1, 1], dtype=torch.int64)
    pos_h2 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    comp_cfg = Config.create(
        method=labels.GFN1_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_HCORE,
        exclude=["disp", "rep", "hal"],
        guess=labels.GUESS_SAD,
        fermi_etemp=0.0,
        mixer="linear",
        mix_guess=False,
        maxiter=1,
    )
    comp_sys = Model(par=par1_comp, config=comp_cfg).setup(nums_h2)
    assert comp_sys.integral_setup is not None
    assert comp_sys.h0_setup is not None
    assert comp_sys.refocc is not None
    chrg0 = torch.tensor([0.0], dtype=torch.float64)
    mats = build_integral_matrices(
        comp_sys.integral_setup,
        comp_sys.h0_setup,
        comp_sys.ihelp,
        pos_h2,
        chrg0,
    )
    n0, occ, nel = get_refocc(comp_sys.refocc, chrg0, None, comp_sys.ihelp)
    entries = _build_entries(comp_sys, pos_h2, None, None)
    base_inputs = setup_scf_inputs(
        comp_sys.numbers,
        mats,
        n0,
        occ,
        nel,
        entries,
        comp_sys.ihelp,
        comp_sys.config.scf,
    )
    x0 = torch.zeros((base_inputs.charge_layout.size,), dtype=torch.float64)

    def pure_map_only(x_in: Tensor) -> Tensor:
        assert base_inputs.index is comp_sys.ihelp
        return scf_map(x_in, base_inputs).mapped_x

    def setup_and_step(hcore_in: Tensor, x_in: Tensor) -> Tensor:
        local_mats = replace(mats, hcore=hcore_in)
        inp = setup_scf_inputs(
            comp_sys.numbers,
            local_mats,
            n0,
            occ,
            nel,
            entries,
            comp_sys.ihelp,
            comp_sys.config.scf,
        )
        assert inp.index is comp_sys.ihelp
        return scf_map(x_in, inp).mapped_x

    torch._dynamo.reset()
    ref_mapped = scf_map(x0, base_inputs).mapped_x
    comp_map = torch.compile(pure_map_only, backend="eager", fullgraph=True)
    torch.testing.assert_close(comp_map(x0), ref_mapped, atol=1e-12, rtol=1e-12)
    comp_step = torch.compile(setup_and_step, backend="eager")
    torch.testing.assert_close(
        comp_step(mats.hcore, x0), ref_mapped, atol=1e-12, rtol=1e-12
    )

    ref_comp_e = comp_sys.energy(pos_h2)
    comp_energy = torch.compile(comp_sys.energy, backend="eager")
    torch.testing.assert_close(
        comp_energy(pos_h2), ref_comp_e, atol=1e-12, rtol=1e-12
    )


def test_scf_without_system_object() -> None:
    """``solve`` and ``setup_scf_inputs`` run without a Model or System."""
    from dxtb._src.components.interactions.coulomb.secondorder import new_es2
    from dxtb._src.integral.driver.pytorch import (
        build_overlap,
        setup_integrals,
    )
    from dxtb._src.integral.evaluation import (
        evaluate_integrals,
        setup_integral_evaluation,
    )
    from dxtb._src.xtb import build_hcore, setup_h0, setup_refocc

    nums = torch.tensor([8, 1, 1], dtype=torch.int64)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
        dtype=torch.float64,
    )
    chrg = torch.tensor([0.0], dtype=torch.float64)

    # Pure standalone construction for GFN1 (no Model, System, or Calculator!)
    par1 = ParamModule(GFN1_XTB, dtype=torch.float64)
    ihelp1 = IndexHelper.from_numbers(nums, par1)
    bas1 = make_basis(nums, par1, ihelp1, dtype=torch.float64)
    pt_setup1 = pytorch_setup(bas1)
    ovlp1 = build_overlap(pt_setup1, pos)
    h0_1 = setup_h0(nums, par1, ihelp1, dtype=torch.float64)
    refocc1 = setup_refocc(nums, par1, dtype=torch.float64)
    hcore1 = build_hcore(h0_1, pos, ovlp1, charge=chrg)
    mats1 = IntegralMatrices(hcore=hcore1, overlap=ovlp1)
    es2_1 = new_es2(nums, par1, shell_resolved=True, dtype=torch.float64)
    assert es2_1 is not None
    entries1 = interaction_entries(InteractionList(es2_1), nums, pos, ihelp1)
    scf_cfg1 = ConfigSCF.create(method=labels.GFN1_XTB, maxiter=40)

    n0_1, occ_1, nel_1 = get_refocc(refocc1, chrg, None, ihelp1)
    standalone_inputs = setup_scf_inputs(
        nums,
        mats1,
        n0_1,
        occ_1,
        nel_1,
        entries1,
        ihelp1,
        scf_cfg1,
    )
    assert standalone_inputs.index is ihelp1

    solved1 = solve(
        nums,
        pos,
        chrg,
        None,
        entries1,
        ihelp1,
        scf_cfg1,
        mats1,
        refocc1,
    )
    assert bool(solved1.converged)

    # Standalone GFN0 non-SCF solve
    par0 = ParamModule(GFN0_XTB, dtype=torch.float64)
    ihelp0 = IndexHelper.from_numbers(nums, par0)
    bas0 = make_basis(nums, par0, ihelp0, dtype=torch.float64)
    ovlp0 = build_overlap(pytorch_setup(bas0), pos)
    h0_0 = setup_h0(nums, par0, ihelp0, dtype=torch.float64)
    refocc0 = setup_refocc(nums, par0, dtype=torch.float64)
    hcore0 = build_hcore(h0_0, pos, ovlp0, charge=chrg)
    res0 = solve(
        nums,
        pos,
        chrg,
        None,
        (),
        ihelp0,
        ConfigSCF(method=labels.GFN0_XTB),
        IntegralMatrices(hcore=hcore0, overlap=ovlp0),
        refocc0,
    )
    assert int(res0.iterations) == 0

    # Standalone GFN2 multipole inputs metadata validation
    par2 = ParamModule(GFN2_XTB, dtype=torch.float64)
    ihelp2 = IndexHelper.from_numbers(nums, par2)
    int_setup2 = setup_integral_evaluation(
        nums,
        par2,
        ihelp2,
        driver_type=labels.INTDRIVER_PYTORCH,
        intlevel=labels.INTLEVEL_QUADRUPOLE,
        dtype=torch.float64,
    )
    assert int_setup2 is not None
    ovlp2, dip2, quad2 = evaluate_integrals(int_setup2, pos)
    h0_2 = setup_h0(nums, par2, ihelp2, dtype=torch.float64)
    refocc2 = setup_refocc(nums, par2, dtype=torch.float64)
    hcore2 = build_hcore(h0_2, pos, ovlp2, charge=chrg)
    mats2 = IntegralMatrices(
        hcore=hcore2, overlap=ovlp2, dipole=dip2, quadrupole=quad2
    )
    n0_2, occ_2, nel_2 = get_refocc(refocc2, chrg, None, ihelp2)
    scf_cfg2 = ConfigSCF.create(method=labels.GFN2_XTB, maxiter=40)
    inputs2 = setup_scf_inputs(
        nums,
        mats2,
        n0_2,
        occ_2,
        nel_2,
        (),
        ihelp2,
        scf_cfg2,
    )
    assert inputs2.index is ihelp2


def test_batched_implicit_calculator_gradients() -> None:
    """Batched implicit Calculator runs converge with finite gradients."""
    from tad_mctc.batch import pack

    par1 = ParamModule(GFN1_XTB, dtype=torch.float64)
    par2 = ParamModule(GFN2_XTB, dtype=torch.float64)

    nums_pad = pack([torch.tensor([3, 1]), torch.tensor([8, 1, 1])])
    pos_pad = pack(
        [
            torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float64
            ),
            torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
                dtype=torch.float64,
            ),
        ]
    ).requires_grad_(True)

    nums_conf = torch.tensor([[8, 1, 1], [8, 1, 1]], dtype=torch.int64)
    pos_conf = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.85], [0.0, 1.75, 0.0]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    batch_cases = ((1, nums_pad, pos_pad), (2, nums_conf, pos_conf))
    for bmode, bnums, bpos in batch_cases:
        for m_par in (par1, par2):
            calc_b = Calculator(
                bnums,
                m_par,
                opts={
                    "batch_mode": bmode,
                    "differentiation": "implicit",
                    "verbosity": 0,
                    "maxiter": 60,
                    "x_atol": 1.0e-10,
                    "x_atol_max": 1.0e-10,
                },
                dtype=torch.float64,
            )
            ref_res = calc_b.singlepoint(bpos)
            assert ref_res.hcore is not None and ref_res.overlap is not None
            assert ref_res.converged is not None and bool(
                ref_res.converged.all()
            )
            (bgrad,) = torch.autograd.grad(ref_res.energy.sum(), bpos)
            assert torch.isfinite(bgrad).all()
            assert float(bgrad.abs().max()) > 0.0


def _standalone_h2o_bundle(method_label: int, dtype: torch.dtype) -> tuple[
    Tensor,
    Tensor,
    tuple[InteractionEntry, ...],
    IndexHelper,
    ConfigSCF,
    IntegralMatrices,
    Tensor,
]:
    """Build standalone H2O inputs, integrals, entries, and config."""
    from dxtb._src.integral.driver.pytorch import (
        build_overlap,
        setup_integrals,
    )
    from dxtb._src.integral.evaluation import (
        evaluate_integrals,
        setup_integral_evaluation,
    )
    from dxtb._src.xtb import build_hcore, setup_h0, setup_refocc

    raw_par = {
        labels.GFN0_XTB: GFN0_XTB,
        labels.GFN1_XTB: GFN1_XTB,
        labels.GFN2_XTB: GFN2_XTB,
    }[method_label]
    par = ParamModule(raw_par, dtype=dtype)
    nums = torch.tensor([8, 1, 1], dtype=torch.int64)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]], dtype=dtype
    )
    ihelp = IndexHelper.from_numbers(nums, par)
    pt_setup = pytorch_setup(make_basis(nums, par, ihelp, dtype=dtype))
    h0 = setup_h0(nums, par, ihelp, dtype=dtype)
    refocc = setup_refocc(nums, par, dtype=dtype)
    chrg0 = torch.tensor([0.0], dtype=dtype)
    if method_label == labels.GFN2_XTB:
        int_setup = setup_integral_evaluation(
            nums,
            par,
            ihelp,
            driver_type=labels.INTDRIVER_PYTORCH,
            intlevel=labels.INTLEVEL_QUADRUPOLE,
            dtype=dtype,
        )
        assert int_setup is not None
        ovlp, dip, quad = evaluate_integrals(int_setup, pos)
        hcore = build_hcore(h0, pos, ovlp, charge=chrg0)
        mats = IntegralMatrices(
            hcore=hcore, overlap=ovlp, dipole=dip, quadrupole=quad
        )
    else:
        ovlp = build_overlap(pt_setup, pos)
        hcore = build_hcore(h0, pos, ovlp, charge=chrg0)
        mats = IntegralMatrices(hcore=hcore, overlap=ovlp)
    if method_label == labels.GFN0_XTB:
        entries: tuple[InteractionEntry, ...] = ()
        cfg = ConfigSCF(method=labels.GFN0_XTB)
    else:
        calc = Calculator(
            nums, par, opts={"verbosity": 0, "maxiter": 40}, dtype=dtype
        )
        entries = interaction_entries(calc.interactions, nums, pos, ihelp)
        cfg = ConfigSCF.create(
            method=method_label, differentiation="unrolled", maxiter=40
        )
    cfg = replace(cfg, fermi=replace(cfg.fermi, etemp=300.0))
    return nums, pos, entries, ihelp, cfg, mats, refocc


def test_standalone_solve_charge_spin_dtypes_and_autograd() -> None:
    """Verify WP1.1/WP1.2 charge/spin dtypes, parity, and autograd on solve."""
    combos = (
        (torch.float64, torch.float64, torch.float64),
        (torch.float64, torch.float64, torch.int64),
        (torch.float64, torch.float64, torch.float32),
        (torch.float64, torch.int64, torch.float64),
        (torch.float64, torch.int64, torch.int64),
        (torch.float64, torch.float32, torch.int64),
        (torch.float32, torch.float32, torch.int64),
        (torch.float32, torch.float64, torch.int64),
    )
    bundles = {
        (m, dt): _standalone_h2o_bundle(m, dt)
        for m in (labels.GFN0_XTB, labels.GFN1_XTB, labels.GFN2_XTB)
        for dt in (torch.float64, torch.float32)
    }

    for m_lbl in (labels.GFN0_XTB, labels.GFN1_XTB, labels.GFN2_XTB):
        guesses = (
            (labels.GUESS_EEQ,)
            if m_lbl == labels.GFN0_XTB
            else (labels.GUESS_EEQ, labels.GUESS_SAD)
        )
        for guess in guesses:
            ref_energies: dict[torch.dtype, Tensor] = {}
            ref_chrg_grads: dict[torch.dtype, Tensor] = {}
            for dt in (torch.float64, torch.float32):
                nums, pos, entries, ihelp, cfg, mats, refocc = bundles[
                    (m_lbl, dt)
                ]
                cfg_g = replace(cfg, guess=guess)
                c_ref = torch.tensor([0.0], dtype=dt, requires_grad=True)
                s_ref = torch.tensor([0.0], dtype=dt)
                out_ref = solve(
                    nums,
                    pos,
                    c_ref,
                    s_ref,
                    entries,
                    ihelp,
                    cfg_g,
                    mats,
                    refocc,
                )
                e_ref = out_ref.energy
                ref_energies[dt] = e_ref.detach()
                ref_chrg_grads[dt] = torch.autograd.grad(e_ref.sum(), c_ref)[0]

            for calc_dt, chrg_dt, spin_dt in combos:
                nums, pos, entries, ihelp, cfg, mats, refocc = bundles[
                    (m_lbl, calc_dt)
                ]
                cfg_g = replace(cfg, guess=guess)
                pos_g = pos.clone().requires_grad_(True)
                chrg = torch.tensor([0], dtype=chrg_dt)
                if chrg.is_floating_point():
                    chrg = chrg.clone().requires_grad_(True)
                spin = torch.tensor([0], dtype=spin_dt)
                out = solve(
                    nums,
                    pos_g,
                    chrg,
                    spin,
                    entries,
                    ihelp,
                    cfg_g,
                    mats,
                    refocc,
                )
                energy = out.energy
                assert energy.dtype is calc_dt
                tol = 0.0 if chrg_dt == calc_dt else 1e-6
                torch.testing.assert_close(
                    energy.detach(), ref_energies[calc_dt], atol=tol, rtol=tol
                )
                if m_lbl != labels.GFN0_XTB and guess == labels.GUESS_EEQ:
                    g_pos = torch.autograd.grad(
                        energy.sum(), pos_g, retain_graph=chrg.requires_grad
                    )[0]
                    assert torch.isfinite(g_pos).all()
                if chrg.requires_grad:
                    g_c = torch.autograd.grad(energy.sum(), chrg)[0]
                    assert g_c.dtype is chrg_dt
                    gtol = (
                        1e-5 if torch.float32 in (calc_dt, chrg_dt) else 1e-12
                    )
                    torch.testing.assert_close(
                        g_c.to(calc_dt),
                        ref_chrg_grads[calc_dt],
                        atol=gtol,
                        rtol=gtol,
                    )

    # Implicit SCF route also accepts integer/mixed spin and charge dtypes
    nums, pos, entries, ihelp, cfg, mats, refocc = bundles[
        (labels.GFN1_XTB, torch.float64)
    ]
    cfg_imp = replace(
        cfg, differentiation=cfg.differentiation.__class__.IMPLICIT
    )
    c_imp = torch.tensor([0.0], dtype=torch.float32, requires_grad=True)
    s_imp = torch.tensor([0], dtype=torch.int64)
    res_imp = solve(
        nums, pos, c_imp, s_imp, entries, ihelp, cfg_imp, mats, refocc
    )
    assert not isinstance(res_imp, dict)
    assert res_imp.energy.dtype is torch.float64
    (g_imp,) = torch.autograd.grad(res_imp.energy.sum(), c_imp)
    assert g_imp.dtype is torch.float32 and torch.isfinite(g_imp).all()


def test_standalone_charge_spin_shapes_and_transforms() -> None:
    """Verify WP1.3/WP5 charge/spin shape contract, broadcasting guard, vmap."""
    from tad_mctc.batch import pack

    from dxtb._src.xtb import setup_h0

    nums, pos, entries, ihelp, cfg, mats, refocc = _standalone_h2o_bundle(
        labels.GFN1_XTB, torch.float64
    )
    e_ref = solve(
        nums,
        pos,
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0], dtype=torch.int64),
        entries,
        ihelp,
        cfg,
        mats,
        refocc,
    )
    assert not isinstance(e_ref, dict)
    ref_sum = e_ref.energy.detach().sum()

    # Accepted single-System scalar/1D/list forms
    for c_ok, s_ok in (
        (torch.tensor(0.0, dtype=torch.float64), None),
        (
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor([0], dtype=torch.int64),
        ),
        (torch.tensor([0.0], dtype=torch.float64), [0]),
    ):
        r_ok = solve(
            nums, pos, c_ok, s_ok, entries, ihelp, cfg, mats, refocc  # type: ignore[arg-type]
        )
        assert not isinstance(r_ok, dict)
        torch.testing.assert_close(
            r_ok.energy.sum(), ref_sum, atol=1e-12, rtol=1e-12
        )

    # Charge shapes that do not fit a single System are rejected
    for exc_cls, c_bad, s_bad in (
        (ValueError, torch.zeros((2,), dtype=torch.float64), None),
        (ValueError, torch.zeros((1, 1), dtype=torch.float64), None),
    ):
        with pytest.raises(exc_cls):
            solve(
                nums,
                pos,
                c_bad,  # type: ignore[arg-type]
                s_bad,  # type: ignore[arg-type]
                entries,
                ihelp,
                cfg,
                mats,
                refocc,
            )

    # Batched System: (nbatch, 1) accepted; (nbatch,) 1D broadcasting rejected
    par0 = ParamModule(GFN0_XTB, dtype=torch.float64)
    bnums = pack([torch.tensor([1, 1]), torch.tensor([8, 1, 1])])
    bpos = pack([pos[:2], pos])
    calc_b0 = Calculator(
        bnums,
        par0,
        opts={"batch_mode": 1, "verbosity": 0},
        dtype=torch.float64,
    )
    sp_b0 = calc_b0.singlepoint(bpos)
    bmats0 = IntegralMatrices(hcore=sp_b0.hcore, overlap=sp_b0.overlap)
    b0_ihelp = IndexHelper.from_numbers(bnums, par0, batch_mode=1)
    from dxtb._src.xtb import setup_refocc

    brefocc_0 = setup_refocc(bnums, par0, dtype=torch.float64)
    bcfg0 = ConfigSCF(method=labels.GFN0_XTB)

    out_b0 = solve(
        bnums,
        bpos,
        torch.zeros((2, 1), dtype=torch.int64),
        torch.zeros((2, 1), dtype=torch.int64),
        (),
        b0_ihelp,
        bcfg0,
        bmats0,
        brefocc_0,
    )
    assert not isinstance(out_b0, dict)
    torch.testing.assert_close(
        out_b0.energy.sum(), sp_b0.scf.sum(), atol=1e-12, rtol=1e-12
    )
    with pytest.raises(ValueError, match="shape"):
        solve(
            bnums,
            bpos,
            torch.zeros((2,), dtype=torch.float64),
            None,
            (),
            b0_ihelp,
            bcfg0,
            bmats0,
            brefocc_0,
        )
    with pytest.raises(ValueError, match="incompatible"):
        get_refocc(
            brefocc_0,
            torch.zeros((2,), dtype=torch.float64),
            None,
            b0_ihelp,
        )

    # Transform compatibility (vmap over 0D scalar chrg + int64 spin, jacrev/jvp)
    nums0, pos0, entries0, ihelp0, cfg0, mats0, refocc0 = (
        _standalone_h2o_bundle(labels.GFN0_XTB, torch.float64)
    )

    def eval_gfn0_chrg(c_in: Tensor) -> Tensor:
        cfg0_t0 = replace(cfg0, fermi=replace(cfg0.fermi, etemp=0.0))
        res = solve(
            nums0,
            pos0,
            c_in,
            None,
            entries0,
            ihelp0,
            cfg0_t0,
            mats0,
            refocc0,
        )
        assert not isinstance(res, dict)
        return res.energy.sum()

    def eval_gfn1_fixed_trip(c_in: Tensor, s_in: Tensor) -> Tensor:
        cfg_sad = replace(cfg, guess=labels.GUESS_SAD, maxiter=15)
        res_ft = scf_iterator.solve(
            nums,
            pos,
            c_in,
            s_in,
            entries,
            ihelp,
            cfg_sad,
            mats,
            refocc,
            eager=False,
        )
        assert not isinstance(res_ft, dict)
        return res_ft.energy.sum()

    chrg_vec = torch.tensor([0.0, 0.1], dtype=torch.float64)
    spin_mat = torch.tensor([[0], [0]], dtype=torch.int64)
    vmapped_e0 = vmap(eval_gfn0_chrg)(chrg_vec)
    serial_e0 = torch.stack([eval_gfn0_chrg(chrg_vec[i]) for i in range(2)])
    torch.testing.assert_close(vmapped_e0, serial_e0, atol=1e-12, rtol=1e-12)

    vmapped_e1 = vmap(eval_gfn1_fixed_trip)(chrg_vec, spin_mat)
    serial_e1 = torch.stack(
        [eval_gfn1_fixed_trip(chrg_vec[i], spin_mat[i]) for i in range(2)]
    )
    torch.testing.assert_close(vmapped_e1, serial_e1, atol=1e-12, rtol=1e-12)

    c0 = torch.tensor([0.0], dtype=torch.float64)
    s0 = torch.tensor([0], dtype=torch.int64)

    def eval_c(c_val: Tensor) -> Tensor:
        res = solve(
            nums0,
            pos0,
            c_val,
            s0,
            entries0,
            ihelp0,
            cfg0,
            mats0,
            refocc0,
        )
        assert not isinstance(res, dict)
        return res.energy.sum()

    g_rev = jacrev(eval_c)(c0)
    g_fwd = jacfwd(eval_c)(c0)
    _, g_jvp = jvp(eval_c, (c0,), (torch.ones_like(c0),))
    torch.testing.assert_close(g_rev, g_fwd, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        g_rev, g_jvp.reshape_as(g_rev), atol=1e-12, rtol=1e-12
    )
