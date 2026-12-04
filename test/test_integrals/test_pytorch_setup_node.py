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
"""Production ownership and numerical tests for PyTorch integral Nodes."""

from __future__ import annotations

import pytest
import torch
from tad_mctc.tree import Node, stack
from torch.func import jacfwd, jacrev, jvp, vmap
from torch.utils._pytree import tree_flatten, tree_unflatten

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, IndexHelper, labels
from dxtb._src.integral.driver.pytorch import build_overlap
from dxtb._src.integral.driver.pytorch import setup as pytorch_setup_module
from dxtb._src.integral.driver.pytorch.impls.pairs import (
    AngularGroupPlan,
    PairPlan,
)
from dxtb._src.integral.driver.pytorch.setup import PytorchIntegralSetup
from dxtb._src.param import ParamModule
from dxtb._src.typing import Any, Tensor

from ..utils import make_basis, pytorch_setup
from .samples import samples


def _calculator(method: Any, sample: str = "H2O", level: int | None = None):
    geometry = samples[sample]
    numbers = geometry["numbers"].to(device="cpu")
    positions = geometry["positions"].to(device="cpu", dtype=torch.float64)
    par = ParamModule(method, dtype=positions.dtype)
    par.set_differentiable("element.H.slater")
    opts = {"verbosity": 0, "int_driver": labels.INTDRIVER_PYTORCH}
    if level is not None:
        opts["int_level"] = level
    calc = Calculator(numbers, par, dtype=positions.dtype, opts=opts)
    return calc, par, numbers, positions


def _assert_matrix_parity(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-13)


def test_system_owns_registered_pair_nodes_and_conversion_is_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core structural data is isolated and registered as PyTree leaves."""
    calc, par, numbers, _ = _calculator(GFN1_XTB)
    original_prepare = pytorch_setup_module.prepare
    prepare_calls = []

    def count_prepare(ihelp, device, *args, **kwargs):
        prepare_calls.append(ihelp)
        return original_prepare(ihelp, device, *args, **kwargs)

    monkeypatch.setattr(pytorch_setup_module, "prepare", count_prepare)
    system = calc.model.setup(numbers, dd=calc.dd)
    assert len(prepare_calls) == 1
    assert system.integral_setup is not None
    setup = system.integral_setup.pytorch
    assert type(setup) is PytorchIntegralSetup
    assert isinstance(setup, Node)
    assert isinstance(system, Node)
    assert not hasattr(setup, "index")
    assert type(setup.pair_plan) is PairPlan
    assert type(setup.pair_plan.groups) is tuple
    assert setup.pair_plan.groups
    assert all(
        type(item) is AngularGroupPlan for item in setup.pair_plan.groups
    )
    assert not hasattr(setup.pair_plan, "classes")
    assert not hasattr(setup.pair_plan, "atom")
    assert not hasattr(setup.pair_plan, "orbitals_to_atom")
    assert not hasattr(setup, "ihelp")
    assert not hasattr(setup, "basis")
    assert not hasattr(setup, "param")
    assert setup.algorithm == setup.algorithm.casefold()

    leaves, spec = tree_flatten(setup)
    rebuilt = tree_unflatten(leaves, spec)
    assert type(rebuilt) is PytorchIntegralSetup
    assert type(rebuilt.pair_plan) is PairPlan
    assert all(
        any(leaf is tensor for leaf in leaves) for tensor in setup.alphas
    )
    assert all(
        any(leaf is tensor for leaf in leaves) for tensor in setup.coeffs
    )
    assert all(
        any(leaf is tensor for leaf in leaves)
        for tensor in (
            *(item.ub_local for item in setup.pair_plan.groups),
            *(item.uk_local for item in setup.pair_plan.groups),
            *(item.atom_b for item in setup.pair_plan.groups),
            *(item.atom_k for item in setup.pair_plan.groups),
            *(item.idx_flat for item in setup.pair_plan.groups),
            *(item.idx_bk for item in setup.pair_plan.groups),
            *(item.weight for item in setup.pair_plan.groups),
        )
    )
    assert all(
        all(leaf is not getattr(system.ihelp, name) for leaf in leaves)
        for name in system.ihelp._child_names
    )
    assert setup.algorithm not in leaves

    other_ihelp = IndexHelper.from_numbers(numbers, par)
    other = pytorch_setup(make_basis(numbers, par, other_ihelp))
    grp0 = setup.pair_plan.groups[0]
    system_originals = tuple(
        tensor.clone()
        for tensor in (
            system.ihelp.shells_to_atom,
            system.ihelp.orbitals_to_shell,
            grp0.atom_b,
            grp0.atom_k,
            grp0.idx_flat,
            grp0.idx_bk,
            grp0.weight,
        )
    )
    other_grp = other.pair_plan.groups[0]
    with torch.no_grad():
        other_grp.atom_b[0] = other_grp.atom_b[0] + 1
        other_grp.atom_k[0] = other_grp.atom_k[0] + 1
        other_grp.idx_flat[0] = other_grp.idx_flat[0] + 1
        other_grp.idx_bk[0] = other_grp.idx_bk[0] + 1
        other_grp.weight[0] = other_grp.weight[0] + 7.0
    assert torch.equal(system.ihelp.shells_to_atom, system_originals[0])
    assert torch.equal(system.ihelp.orbitals_to_shell, system_originals[1])
    assert torch.equal(grp0.atom_b, system_originals[2])
    assert torch.equal(grp0.atom_k, system_originals[3])
    assert torch.equal(grp0.idx_flat, system_originals[4])
    assert torch.equal(grp0.idx_bk, system_originals[5])
    assert torch.equal(grp0.weight, system_originals[6])

    def fail_prepare(*args, **kwargs):
        raise AssertionError("Node conversion must not rebuild the pair plan")

    monkeypatch.setattr(pytorch_setup_module, "prepare", fail_prepare)

    converted_dtype = setup.to(dtype=torch.float32)
    assert converted_dtype is not setup
    assert all(value.dtype == torch.float32 for value in converted_dtype.alphas)
    assert all(value.dtype == torch.float32 for value in converted_dtype.coeffs)
    assert converted_dtype.pair_plan.groups[0].atom_b.dtype == torch.int64
    assert converted_dtype.pair_plan.groups[0].idx_flat.dtype == torch.int64
    assert converted_dtype.pair_plan.groups[0].idx_bk.dtype == torch.int64
    assert converted_dtype.pair_plan.groups[0].weight.dtype == torch.float32
    assert (
        converted_dtype.pair_plan.unique_angular
        == setup.pair_plan.unique_angular
    )
    assert converted_dtype.pair_plan.nao == setup.pair_plan.nao
    assert setup.alphas[0].dtype == torch.float64
    converted_back = converted_dtype.to(dtype=torch.float64)
    assert all(value.dtype == torch.float64 for value in converted_back.alphas)
    assert all(value.dtype == torch.float64 for value in converted_back.coeffs)
    assert converted_back.pair_plan.groups[0].weight.dtype == torch.float64
    assert converted_back.pair_plan.groups[0].idx_flat.dtype == torch.int64
    assert converted_back.pair_plan.groups[0].atom_b.dtype == torch.int64

    meta = setup.to(device="meta")
    assert all(value.device.type == "meta" for value in meta.alphas)
    assert all(value.device.type == "meta" for value in meta.coeffs)
    assert meta.pair_plan.groups[0].atom_b.device.type == "meta"
    assert meta.pair_plan.groups[0].idx_flat.device.type == "meta"
    assert meta.pair_plan.groups[0].idx_bk.dtype == torch.int64

    stacked = stack((setup, setup))
    assert type(stacked) is PytorchIntegralSetup
    assert stacked.pair_plan.groups[0].atom_b.shape[0] == 2
    assert stacked.pair_plan.groups[0].weight.shape[0] == 2


@pytest.mark.parametrize("method", [GFN1_XTB, GFN2_XTB], ids=["gfn1", "gfn2"])
def test_position_and_parameter_derivatives_and_transforms(
    method: Any,
) -> None:
    """Reverse, mixed, forward, and vmap transforms remain consistent."""
    calc, par, numbers, positions = _calculator(method)
    assert calc.system.integral_setup is not None
    core = calc.system.integral_setup.pytorch
    assert core is not None
    parameter = par.get("element.H.slater")

    def objective(setup: PytorchIntegralSetup, geometry: Tensor) -> Tensor:
        return build_overlap(setup, geometry).square().sum()

    def position_gradient(
        setup: PytorchIntegralSetup, geometry: Tensor
    ) -> Tensor:
        return torch.autograd.grad(
            objective(setup, geometry), geometry, create_graph=True
        )[0]

    core_positions = positions.clone().requires_grad_(True)
    core_value = objective(core, core_positions)
    (core_parameter_gradient,) = torch.autograd.grad(
        core_value, parameter, retain_graph=True
    )
    assert torch.isfinite(core_parameter_gradient).all()
    assert core_parameter_gradient.abs().sum() > 0

    core_position_gradient = position_gradient(core, core_positions)
    (core_mixed,) = torch.autograd.grad(
        core_position_gradient.sum(),
        parameter,
    )
    assert torch.isfinite(core_mixed).all()

    # Cross-check parameter and mixed position-parameter derivatives via FD.
    eps = 1.0e-6
    base_param = parameter.detach().clone()
    fd_param_grads = []
    fd_mixed_grads = []
    for idx in range(base_param.numel()):
        fd_values = []
        fd_pos_grad_sums = []
        for sign in (1.0, -1.0):
            par_shift = ParamModule(method, dtype=positions.dtype)
            shift_param = par_shift.get("element.H.slater")
            perturbed = base_param.clone()
            perturbed.view(-1)[idx] += sign * eps
            with torch.no_grad():
                shift_param.copy_(perturbed)
            ihelp_shift = IndexHelper.from_numbers(numbers, par_shift)
            setup_shift = pytorch_setup(
                make_basis(numbers, par_shift, ihelp_shift)
            )
            pos_leaf = positions.clone().requires_grad_(True)
            val_shift = objective(setup_shift, pos_leaf)
            grad_shift = torch.autograd.grad(val_shift, pos_leaf)[0]
            fd_values.append(val_shift.detach())
            fd_pos_grad_sums.append(grad_shift.detach().sum())
        fd_param_grads.append((fd_values[0] - fd_values[1]) / (2.0 * eps))
        fd_mixed_grads.append(
            (fd_pos_grad_sums[0] - fd_pos_grad_sums[1]) / (2.0 * eps)
        )
    fd_param_grad = torch.stack(fd_param_grads).reshape_as(
        core_parameter_gradient
    )
    fd_mixed_grad = torch.stack(fd_mixed_grads).reshape_as(core_mixed)
    torch.testing.assert_close(
        core_parameter_gradient, fd_param_grad, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(core_mixed, fd_mixed_grad, rtol=1e-6, atol=1e-7)

    pos_higher = positions.clone().requires_grad_(True)
    first = position_gradient(core, pos_higher)
    direction_ones = torch.ones_like(first)
    second = torch.autograd.grad(
        (first * direction_ones).sum(), pos_higher, create_graph=True
    )[0]
    third = torch.autograd.grad((second * direction_ones).sum(), pos_higher)[0]
    assert torch.isfinite(second).all()
    assert torch.isfinite(third).all()

    def eval_overlap(geometry: Tensor) -> Tensor:
        return build_overlap(core, geometry)

    def flat_overlap(geometry: Tensor) -> Tensor:
        return build_overlap(core, geometry).reshape(-1)

    direction = torch.linspace(
        -0.25, 0.35, positions.numel(), dtype=positions.dtype
    ).reshape_as(positions)
    _, core_tangent = jvp(eval_overlap, (positions,), (direction,))
    fwd_jac = jacfwd(flat_overlap)(positions)
    rev_jac = jacrev(flat_overlap)(positions)
    _assert_matrix_parity(fwd_jac, rev_jac)
    expected_tangent = (
        fwd_jac.reshape(-1, positions.numel()) @ direction.reshape(-1)
    ).reshape_as(core_tangent)
    _assert_matrix_parity(core_tangent, expected_tangent)

    geometries = torch.stack((positions, positions + 0.03))
    mapped = vmap(eval_overlap)(geometries)
    explicit = torch.stack([eval_overlap(x) for x in geometries])
    _assert_matrix_parity(mapped, explicit)

    def eval_for_setup(setup_item: PytorchIntegralSetup) -> Tensor:
        return build_overlap(setup_item, positions)

    stacked = stack((core, core))
    setup_mapped = vmap(eval_for_setup)(stacked)
    setup_explicit = torch.stack(
        [build_overlap(core, positions), build_overlap(core, positions)]
    )
    _assert_matrix_parity(setup_mapped, setup_explicit)


def test_prepare_and_setup_reject_batched_index_helper() -> None:
    """PairPlan preparation and setup_integrals reject batched IndexHelpers."""
    batched_numbers = torch.tensor([[1, 1], [1, 1]])
    batched_ihelp = IndexHelper.from_numbers(batched_numbers, GFN1_XTB)
    with pytest.raises(ValueError, match="requires one single System"):
        pytorch_setup_module.prepare(batched_ihelp, batched_numbers.device)
    with pytest.raises(ValueError, match="requires one single System"):
        pytorch_setup(make_basis(batched_numbers, GFN1_XTB, batched_ihelp))


def test_pytorch_setup_validation_and_meta_conversion() -> None:
    """setup_integrals validates kernel/device and converts cleanly to meta."""
    numbers = samples["H2O"]["numbers"]
    par = ParamModule(GFN1_XTB, dtype=torch.float64)
    ihelp = IndexHelper.from_numbers(numbers, par)
    basis = make_basis(numbers, par, ihelp, dtype=torch.float64)
    assert basis.ihelp is ihelp

    setup = pytorch_setup(basis)
    assert not hasattr(setup, "index")
    assert setup.pair_plan.nao == ihelp.nao
    assert setup.pair_plan.groups

    with pytest.raises(ValueError, match="Unknown integral algorithm"):
        pytorch_setup(basis, algorithm="not_a_kernel")

    meta_setup = setup.to(device="meta")
    meta_leaves, _ = tree_flatten(meta_setup)
    assert all(
        leaf.device.type == "meta"
        for leaf in meta_leaves
        if isinstance(leaf, Tensor)
    )

    with pytest.raises(ValueError, match="must match the device"):
        pytorch_setup_module.setup_integrals(
            basis.expand(), ihelp.to(device="meta")
        )


@pytest.mark.skipif(
    not torch._dynamo.is_dynamo_supported(),
    reason="torch.compile is not supported for this Python/torch combination",
)
def test_node_plan_compiles_fullgraph_without_host_rebuild() -> None:
    """Fullgraph compilation consumes the captured plan directly."""
    calc, _, _, positions = _calculator(GFN1_XTB, "H2")
    assert calc.system.integral_setup is not None
    setup = calc.system.integral_setup.pytorch
    assert setup is not None

    def eval_overlap(geometry: Tensor) -> Tensor:
        return build_overlap(setup, geometry)

    torch._dynamo.reset()
    actual = torch.compile(eval_overlap, fullgraph=True, backend="aot_eager")(
        positions
    )
    torch.testing.assert_close(
        actual, eval_overlap(positions), rtol=1e-12, atol=1e-13
    )


def test_stacked_pytorch_setup_vmap_multipole_moments() -> None:
    """Stacked PytorchIntegralSetup supports vmap across overlap, dipole, and quadrupole."""
    from dxtb._src.integral.driver.pytorch import evaluate_moments

    par = ParamModule(GFN2_XTB, dtype=torch.float64)
    nums_c2 = torch.tensor([6, 6])
    nums_n2 = torch.tensor([7, 7])
    pos_c2 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, -0.2, 2.3]], dtype=torch.float64
    )
    pos_n2 = torch.tensor(
        [[0.0, 0.1, 0.0], [-0.2, 0.0, 2.1]], dtype=torch.float64
    )
    ih_c2 = IndexHelper.from_numbers(nums_c2, par)
    ih_n2 = IndexHelper.from_numbers(nums_n2, par)
    setup_c2 = pytorch_setup(
        make_basis(nums_c2, par, ih_c2, dtype=torch.float64)
    )
    setup_n2 = pytorch_setup(
        make_basis(nums_n2, par, ih_n2, dtype=torch.float64)
    )

    stacked_setup = stack((setup_c2, setup_n2))
    stacked_pos = torch.stack((pos_c2, pos_n2))
    assert stacked_setup.pair_plan.groups[0].atom_b.shape[0] == 2

    def moments_for_lane(
        lane_setup: PytorchIntegralSetup, lane_pos: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate overlap, dipole, and quadrupole moments for one stacked lane."""
        ovlp, dip, quad = evaluate_moments(
            lane_setup, lane_pos, labels.INTLEVEL_QUADRUPOLE
        )
        assert dip is not None and quad is not None
        return ovlp, dip, quad

    mapped_o, mapped_d, mapped_q = vmap(moments_for_lane)(
        stacked_setup, stacked_pos
    )
    ref_c2 = moments_for_lane(setup_c2, pos_c2)
    ref_n2 = moments_for_lane(setup_n2, pos_n2)
    for idx, ref in enumerate((ref_c2, ref_n2)):
        _assert_matrix_parity(mapped_o[idx], ref[0])
        _assert_matrix_parity(mapped_d[idx], ref[1])
        _assert_matrix_parity(mapped_q[idx], ref[2])
