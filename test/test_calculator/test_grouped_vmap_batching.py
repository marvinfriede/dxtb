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
"""Architecture tests for grouped-vmap heterogeneous batching.

Packed batches are split into ordinary single-System lanes. Lanes that share
one System run under ``torch.func.vmap``; every other lane is evaluated
independently. Results must equal serial single-System evaluation, keep the
source order, and keep derivatives lane-local.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields

import pytest
import torch

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, ParamModule, labels, scf
from dxtb._src.calculators.batch import (
    _sp_fixed,
    can_vmap_system,
    evaluate_lane_group,
    evaluate_packed_systems,
    group_lanes,
)
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.result import Result
from dxtb._src.calculators.singlepoint import singlepoint
from dxtb.config import Config

DTYPE = torch.float64
DEVICE = torch.device("cpu")
TOL = {"atol": 1.0e-9, "rtol": 1.0e-9}

_SETTINGS = {
    "int_driver": labels.INTDRIVER_PYTORCH,
    "int_level": labels.INTLEVEL_QUADRUPOLE,
    "differentiation": "unrolled",
    "maxiter": 60,
    "fermi_etemp": 300.0,
}

_COORDINATES = {
    (1, 1): [[0.0, 0.0, 0.0], [0.0, 0.0, 1.42]],
    (8, 1): [[0.0, 0.0, 0.0], [0.0, 0.0, 1.83]],
    (8, 1, 1): [[0.0, 0.0, 0.0], [0.82, 0.0, 0.61], [-0.82, 0.0, 0.61]],
    (7, 1, 1, 1): [
        [0.0, 0.0, 0.0],
        [0.0, 1.77, 0.72],
        [1.53, -0.88, 0.72],
        [-1.53, -0.88, 0.72],
    ],
    (6, 1, 1, 1, 1): [
        [0.0, 0.0, 0.0],
        [1.19, 1.19, 1.19],
        [1.19, -1.19, -1.19],
        [-1.19, 1.19, -1.19],
        [-1.19, -1.19, 1.19],
    ],
}

H2 = (1, 1)
OH = (8, 1)
H2O = (8, 1, 1)
NH3 = (7, 1, 1, 1)
CH4 = (6, 1, 1, 1, 1)


def _geometry(numbers: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """Return a slightly distorted fixture so conformers differ."""
    base = torch.tensor(_COORDINATES[numbers], dtype=DTYPE)
    generator = torch.Generator().manual_seed(seed)
    return base + 0.03 * torch.randn(
        base.shape, generator=generator, dtype=DTYPE
    )


def _model(
    method: int = labels.GFN1_XTB, par: ParamModule | None = None, **settings
) -> Model:
    if par is None:
        par = ParamModule(
            GFN1_XTB if method == labels.GFN1_XTB else GFN2_XTB,
            device=DEVICE,
            dtype=DTYPE,
        )
    config = Config.create(method=method, **(_SETTINGS | settings))
    return Model(par=par, config=config, auto_int_level=False)


def _setup(model: Model, numbers: tuple[int, ...]) -> System:
    return model.setup(torch.tensor(numbers, dtype=torch.int64))


def _calculator(
    compositions: Sequence[tuple[int, ...]],
    par: ParamModule | None = None,
    **settings,
) -> Calculator:
    """Build a public batched Calculator with trailing zero padding."""
    max_atoms = max(map(len, compositions))
    numbers = torch.zeros((len(compositions), max_atoms), dtype=torch.int64)
    for lane, composition in enumerate(compositions):
        numbers[lane, : len(composition)] = torch.tensor(composition)
    opts = dict(_SETTINGS | settings, method=labels.GFN1_XTB, verbosity=0)
    return Calculator(
        numbers,
        GFN1_XTB if par is None else par,
        opts=opts,
        dtype=DTYPE,
        auto_int_level=False,
    )


def _packed_positions(
    compositions: Sequence[tuple[int, ...]], seeds: Sequence[int]
) -> torch.Tensor:
    max_atoms = max(map(len, compositions))
    positions = torch.zeros((len(compositions), max_atoms, 3), dtype=DTYPE)
    for lane, (composition, seed) in enumerate(zip(compositions, seeds)):
        positions[lane, : len(composition)] = _geometry(composition, seed)
    return positions


def _group_layout(groups) -> list[tuple[tuple[int, ...], bool]]:
    return [(group.lane_indices, group.use_vmap) for group in groups]


def _assert_lane_matches(
    packed: Result, lane: int, reference: Result, nat: int, nao: int
) -> None:
    """Compare every populated field of one packed lane with a reference."""
    torch.testing.assert_close(
        packed.energy[lane, :nat], reference.energy, **TOL
    )
    torch.testing.assert_close(packed.scf[lane, :nat], reference.scf, **TOL)
    torch.testing.assert_close(
        packed.fenergy[lane, :nat], reference.fenergy, **TOL
    )
    assert torch.count_nonzero(packed.energy[lane, nat:]) == 0
    packed_classical = dict(packed.classical)
    for label, value in reference.classical:
        torch.testing.assert_close(
            packed_classical[label][lane, :nat], value, **TOL
        )

    for name in ("density", "hamiltonian", "overlap", "hcore"):
        torch.testing.assert_close(
            getattr(packed, name)[lane, :nao, :nao],
            getattr(reference, name),
            **TOL,
        )
    for name in ("dipole_integrals", "quadrupole_integrals"):
        torch.testing.assert_close(
            getattr(packed, name)[lane, :, :nao, :nao],
            getattr(reference, name),
            **TOL,
        )
    torch.testing.assert_close(packed.emo[lane, :nao], reference.emo, **TOL)
    torch.testing.assert_close(
        packed.occupation[lane, ..., :nao], reference.occupation, **TOL
    )
    torch.testing.assert_close(
        packed.coefficients[lane, :nao, :nao].abs(),
        reference.coefficients.abs(),
        **TOL,
    )

    assert packed.charges is not None and reference.charges is not None
    assert packed.potential is not None and reference.potential is not None
    torch.testing.assert_close(
        packed.charges.mono[lane, :nao], reference.charges.mono, **TOL
    )
    torch.testing.assert_close(
        packed.potential.mono[lane, :nao], reference.potential.mono, **TOL
    )
    for name in ("dipole", "quadrupole"):
        for packed_value, value in (
            (getattr(packed.charges, name), getattr(reference.charges, name)),
            (
                getattr(packed.potential, name),
                getattr(reference.potential, name),
            ),
        ):
            if value is None:
                continue
            torch.testing.assert_close(packed_value[lane, :nat], value, **TOL)

    assert int(packed.iterations[lane]) == int(reference.iterations)
    assert bool(packed.converged[lane]) == bool(reference.converged)
    torch.testing.assert_close(
        packed.residual[lane].reshape(reference.residual.shape),
        reference.residual,
        **TOL,
    )


# Grouping and lane-System deduplication


def test_repeated_compositions_share_one_setup_per_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Five lanes with two compositions build Systems once in Calculator.__init__."""
    calls: list[tuple[int, ...]] = []
    original_setup = Model.setup

    def counting_setup(self, numbers, *args, **kwargs):
        calls.append(tuple(int(z) for z in numbers))
        return original_setup(self, numbers, *args, **kwargs)

    compositions = (H2O, CH4, H2O, H2O, CH4)
    monkeypatch.setattr(Model, "setup", counting_setup)
    calc = _calculator(compositions)
    systems = calc.plan.lane_systems

    assert sorted(calls) == sorted([H2O, CH4])
    assert systems[0] is systems[2] is systems[3]
    assert systems[1] is systems[4]
    assert systems[0] is not systems[1]

    # Subsequent evaluations and dtype conversions do not re-run Model.setup.
    calls.clear()
    _ = calc.singlepoint(_packed_positions(compositions, range(5)))
    calc.type(torch.float32)
    calc.type(DTYPE)
    assert calls == []


def test_group_lanes_keeps_heterogeneous_source_order() -> None:
    """Shared Systems form vmap groups; a unique lane stays a singleton."""
    compositions = (H2O, CH4, H2O, NH3, CH4, H2O)
    systems = _calculator(compositions).plan.lane_systems

    groups = group_lanes(systems)

    assert _group_layout(groups) == [
        ((0, 2, 5), True),
        ((1, 4), True),
        ((3,), False),
    ]


def test_perturbation_sequences_rejected_and_conformers_stay_grouped() -> None:
    """Python perturbation sequences are rejected while tensor perturbations keep one vmap group."""
    compositions = (H2O, H2O, H2O)
    calc = _calculator(compositions)
    assert _group_layout(calc.plan.groups) == [((0, 1, 2), True)]

    positions = _packed_positions(compositions, (0, 1, 2))
    f0 = torch.tensor([0.01, -0.02, 0.015], dtype=DTYPE)
    with pytest.raises(TypeError, match="field"):
        calc.singlepoint(positions, field=[f0, None, f0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spin"):
        calc.singlepoint(positions, spin=[0.0, None, 0.0])  # type: ignore[arg-type]


def test_distinct_but_equivalent_systems_are_not_merged() -> None:
    """Grouping uses System identity, never structural comparison."""
    model = _model()
    first, second = _setup(model, H2O), _setup(model, H2O)

    groups = group_lanes((first, second))

    assert _group_layout(groups) == [((0,), False), ((1,), False)]


# Numerical parity with serial single-System evaluation


def test_conformer_batch_is_one_vmap_group_matching_serial() -> None:
    """batch_mode=2 conformers run as one mapped group with serial parity."""
    compositions = (H2O, H2O, H2O)
    calc = _calculator(compositions)
    systems = calc.plan.lane_systems
    assert _group_layout(group_lanes(systems)) == [((0, 1, 2), True)]

    positions = _packed_positions(compositions, (0, 1, 2))
    positions.requires_grad_(True)
    packed = calc.singlepoint(positions)
    (forces,) = torch.autograd.grad(packed.energy.sum(), positions)

    for lane in range(3):
        reference_pos = positions[lane].detach().clone().requires_grad_(True)
        reference = systems[0].singlepoint(reference_pos)
        (reference_grad,) = torch.autograd.grad(
            reference.energy.sum(), reference_pos
        )
        torch.testing.assert_close(packed.energy[lane], reference.energy, **TOL)
        torch.testing.assert_close(forces[lane], reference_grad, **TOL)


def test_repeated_compositions_full_result_parity_in_source_order() -> None:
    """Every Result field of grouped and singleton lanes equals serial."""
    compositions = (H2O, CH4, H2O, NH3, CH4, H2O)
    systems = _calculator(compositions).plan.lane_systems
    positions = tuple(
        _geometry(composition, seed)
        for seed, composition in enumerate(compositions)
    )

    packed = evaluate_packed_systems(systems, positions)

    for lane, (system, position) in enumerate(zip(systems, positions)):
        reference = system.singlepoint(position)
        _assert_lane_matches(
            packed,
            lane,
            reference,
            nat=position.shape[0],
            nao=system.ihelp.nao,
        )


def test_fully_heterogeneous_batch_equals_independent_evaluation() -> None:
    """Without repeated Systems the batch degenerates to independent lanes."""
    compositions = (H2, H2O, CH4, NH3)
    systems = _calculator(compositions).plan.lane_systems
    groups = group_lanes(systems)
    assert all(not group.use_vmap for group in groups)

    positions = tuple(_geometry(c) for c in compositions)
    packed = evaluate_packed_systems(systems, positions)
    independent = [singlepoint(s, p) for s, p in zip(systems, positions)]

    for lane, (system, reference) in enumerate(zip(systems, independent)):
        nat = positions[lane].shape[0]
        nao = system.ihelp.nao
        torch.testing.assert_close(
            packed.energy[lane, :nat], reference.energy, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            packed.density[lane, :nao, :nao],
            reference.density,
            atol=0.0,
            rtol=0.0,
        )


def test_mapped_group_matches_independent_eager_evaluation() -> None:
    """Fixed-trip vmap and eager independent evaluation agree per lane."""
    system = _setup(_model(), H2O)
    positions = tuple(_geometry(H2O, seed) for seed in range(3))
    pos_b = torch.stack(positions, dim=0)
    chrg_b = torch.zeros(3, dtype=DTYPE)
    group = group_lanes((system,) * 3)[0]
    assert group.use_vmap

    mapped = evaluate_lane_group(
        group, _sp_fixed, pos_b, chrg_b, None, None, None
    )
    eager = [singlepoint(system, p, 0.0) for p in positions]

    for lane in range(3):
        nao = system.ihelp.nao
        _assert_lane_matches(mapped, lane, eager[lane], 3, nao)


def test_public_padded_mode1_right_padding_and_interior_zero_rejection() -> (
    None
):
    """Right-padded batches match serial lanes while interior zeros are rejected."""
    for bad_nums in (
        torch.tensor([[8, 1, 1], [1, 0, 1]], dtype=torch.int64),
        torch.tensor([[0, 8, 1, 1], [8, 1, 1, 0]], dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="right-padded"):
            Calculator(
                bad_nums,
                GFN1_XTB,
                opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
                dtype=DTYPE,
                auto_int_level=False,
            )

    compositions = (H2O, H2, H2O)
    calc = _calculator(compositions)
    positions = _packed_positions(compositions, (0, 0, 1))
    positions[1, 2] = torch.tensor([9.0, 9.0, 9.0], dtype=DTYPE)
    positions.requires_grad_(True)

    packed = calc.singlepoint(positions)
    (packed_grad,) = torch.autograd.grad(packed.energy.sum(), positions)

    systems = calc.plan.lane_systems
    assert systems[0] is systems[2]
    assert systems[1].numbers.tolist() == [1, 1]
    h2_grad = positions[1, :2].detach().clone().requires_grad_(True)
    reference_h2 = systems[1].singlepoint(h2_grad)
    (reference_h2_grad,) = torch.autograd.grad(
        reference_h2.energy.sum(), h2_grad
    )
    torch.testing.assert_close(packed.energy[1, :2], reference_h2.energy, **TOL)
    torch.testing.assert_close(packed_grad[1, :2], reference_h2_grad, **TOL)
    assert packed.energy[1, 2] == 0.0
    assert torch.count_nonzero(packed_grad[1, 2]) == 0
    for lane in (0, 2):
        lane_pos = positions[lane].detach().clone().requires_grad_(True)
        reference = systems[0].singlepoint(lane_pos)
        (reference_grad,) = torch.autograd.grad(
            reference.energy.sum(), lane_pos
        )
        torch.testing.assert_close(packed.energy[lane], reference.energy, **TOL)
        torch.testing.assert_close(packed_grad[lane], reference_grad, **TOL)


def test_mixed_gfn1_gfn2_groups_are_separate() -> None:
    """Different methods never share a group but pack into one Result."""
    gfn1 = _setup(_model(labels.GFN1_XTB), H2O)
    gfn2 = _setup(
        _model(
            labels.GFN2_XTB, mixer="anderson", variable=scf.SCFVariable.FOCK
        ),
        H2O,
    )
    systems = (gfn1, gfn2, gfn1, gfn2)
    positions = tuple(_geometry(H2O, seed) for seed in range(4))

    assert _group_layout(group_lanes(systems)) == [
        ((0, 2), True),
        ((1, 3), True),
    ]
    packed = evaluate_packed_systems(systems, positions)
    for lane, (system, position) in enumerate(zip(systems, positions)):
        reference = system.singlepoint(position)
        torch.testing.assert_close(packed.energy[lane], reference.energy, **TOL)


# Charge and spin


def test_per_lane_and_fractional_charges_with_derivatives() -> None:
    """Mapped per-lane charges keep serial values and charge derivatives."""
    system = _setup(_model(), H2O)
    positions = tuple(_geometry(H2O, seed) for seed in range(3))
    charges = torch.tensor([0.0, 0.3, -0.25], dtype=DTYPE, requires_grad=True)

    packed = evaluate_packed_systems((system,) * 3, positions, chrg=charges)
    (packed_grad,) = torch.autograd.grad(packed.energy.sum(), charges)

    serial_charges = charges.detach().clone().requires_grad_(True)
    serial = [
        system.singlepoint(position, chrg=serial_charges[lane])
        for lane, position in enumerate(positions)
    ]
    (serial_grad,) = torch.autograd.grad(
        sum(result.energy.sum() for result in serial), serial_charges
    )
    for lane, reference in enumerate(serial):
        torch.testing.assert_close(packed.energy[lane], reference.energy, **TOL)
    torch.testing.assert_close(packed_grad, serial_grad, **TOL)
    assert float(packed_grad.abs().min()) > 0.0


def test_spin_none_explicit_and_open_shell_lanes() -> None:
    """spin=None and explicit spin form separate groups with serial parity."""
    model = _model()
    water = _setup(model, H2O)
    hydroxyl = _setup(model, OH)
    systems = (water, hydroxyl, water, hydroxyl)
    positions = (
        _geometry(H2O, 0),
        _geometry(OH, 0),
        _geometry(H2O, 1),
        _geometry(OH, 1),
    )
    spins = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=DTYPE)

    groups = group_lanes(systems)
    assert _group_layout(groups) == [((0, 2), True), ((1, 3), True)]

    positions_grad = tuple(p.clone().requires_grad_(True) for p in positions)
    packed = evaluate_packed_systems(systems, positions_grad, spin=spins)
    packed_grads = torch.autograd.grad(packed.energy.sum(), positions_grad)
    for lane, (system, position, spin) in enumerate(
        zip(systems, positions, spins)
    ):
        reference_pos = position.clone().requires_grad_(True)
        reference = system.singlepoint(reference_pos, spin=spin)
        (reference_grad,) = torch.autograd.grad(
            reference.energy.sum(), reference_pos
        )
        nat = position.shape[0]
        torch.testing.assert_close(
            packed.energy[lane, :nat], reference.energy, **TOL
        )
        torch.testing.assert_close(packed_grads[lane], reference_grad, **TOL)


def test_invalid_electron_configuration_in_mapped_group_raises() -> None:
    """Eager electron/spin validation runs before a group is mapped."""
    system = _setup(_model(), H2O)
    positions = (_geometry(H2O, 0), _geometry(H2O, 1))

    with pytest.raises(ValueError) as excinfo:
        evaluate_packed_systems(
            (system, system),
            positions,
            spin=torch.tensor([0.0, 1.0], dtype=DTYPE),
        )
    assert getattr(excinfo.value, "source_id", None) == 1


# Fields


@pytest.mark.parametrize("kind", ["field", "field_grad"])
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "per-lane"])
def test_field_inputs_match_serial_with_gradients(
    kind: str, shared: bool
) -> None:
    """Shared and per-lane perturbations keep serial values and gradients."""
    system = _setup(_model(), H2O)
    positions = tuple(_geometry(H2O, seed) for seed in range(3))
    shape = (3,) if kind == "field" else (3, 3)
    scale = 1.0e-3 if kind == "field" else 2.0e-4
    if shared:
        base = scale * torch.arange(1, 1 + torch.Size(shape).numel())
        value = base.reshape(shape).to(DTYPE).requires_grad_(True)
        lane_values = (value, value, value)
        call_value = value
        leaves = (value,)
    else:
        lane_values = tuple(
            (
                scale * (lane + 1) * torch.ones(shape, dtype=DTYPE)
            ).requires_grad_(True)
            for lane in range(3)
        )
        call_value = torch.stack(lane_values, dim=0)
        leaves = lane_values

    packed = evaluate_packed_systems(
        (system,) * 3, positions, **{kind: call_value}
    )
    packed_grads = torch.autograd.grad(packed.energy.sum(), leaves)

    serial = [
        system.singlepoint(position, **{kind: lane_value})
        for position, lane_value in zip(positions, lane_values)
    ]
    serial_grads = torch.autograd.grad(
        sum(result.energy.sum() for result in serial), leaves
    )
    for lane, reference in enumerate(serial):
        torch.testing.assert_close(packed.energy[lane], reference.energy, **TOL)
    for packed_grad, serial_grad in zip(packed_grads, serial_grads):
        torch.testing.assert_close(packed_grad, serial_grad, **TOL)
        assert float(packed_grad.abs().max()) > 0.0


# Derivative isolation and model parameters


def test_position_gradients_are_lane_local() -> None:
    """A lane's energy has no derivative w.r.t. other lanes' positions."""
    compositions = (H2O, CH4, H2O)
    calc = _calculator(compositions)
    positions = _packed_positions(compositions, (0, 1, 2)).requires_grad_(True)

    packed = calc.singlepoint(positions)
    (grad,) = torch.autograd.grad(packed.energy[0].sum(), positions)

    assert float(grad[0, :3].abs().max()) > 0.0
    assert torch.count_nonzero(grad[1]) == 0
    assert torch.count_nonzero(grad[2]) == 0


def test_higher_order_directional_derivatives_with_multi_lane_tangents_match_serial() -> (
    None
):
    """First-, second-, and third-order directional derivatives with simultaneous
    nonzero tangents across mapped and singleton lanes match serial evaluation.
    """
    model = _model(maxiter=40)
    water = _setup(model, H2O)
    hydrogen = _setup(model, H2)
    systems = (water, hydrogen, water)
    base_positions = (_geometry(H2O, 0), _geometry(H2, 0), _geometry(H2O, 1))
    generator = torch.Generator().manual_seed(17)
    tangents = tuple(
        torch.randn(pos.shape, generator=generator, dtype=DTYPE)
        for pos in base_positions
    )

    positions = tuple(
        pos.clone().requires_grad_(True) for pos in base_positions
    )
    packed = evaluate_packed_systems(systems, positions)
    assert bool(packed.converged.all())

    first_grads = torch.autograd.grad(
        packed.energy.sum(), positions, create_graph=True
    )
    d1 = sum(
        (grad * tangent).sum() for grad, tangent in zip(first_grads, tangents)
    )
    second_grads = torch.autograd.grad(d1, positions, create_graph=True)
    d2 = sum(
        (grad * tangent).sum() for grad, tangent in zip(second_grads, tangents)
    )
    third_grads = torch.autograd.grad(d2, positions)
    d3 = sum(
        (grad * tangent).sum() for grad, tangent in zip(third_grads, tangents)
    )

    serial_d1 = torch.zeros((), dtype=DTYPE)
    serial_d2 = torch.zeros((), dtype=DTYPE)
    serial_d3 = torch.zeros((), dtype=DTYPE)
    for lane, (system, base_pos, tangent) in enumerate(
        zip(systems, base_positions, tangents)
    ):
        pos = base_pos.clone().requires_grad_(True)
        ref = system.singlepoint(pos)
        (g1,) = torch.autograd.grad(ref.energy.sum(), pos, create_graph=True)
        lane_d1 = (g1 * tangent).sum()
        (g2,) = torch.autograd.grad(lane_d1, pos, create_graph=True)
        lane_d2 = (g2 * tangent).sum()
        (g3,) = torch.autograd.grad(lane_d2, pos)
        lane_d3 = (g3 * tangent).sum()

        assert float(g3.abs().max()) > 0.0
        torch.testing.assert_close(first_grads[lane], g1, **TOL)
        torch.testing.assert_close(second_grads[lane], g2, **TOL)
        torch.testing.assert_close(third_grads[lane], g3, **TOL)
        serial_d1 = serial_d1 + lane_d1.detach()
        serial_d2 = serial_d2 + lane_d2.detach()
        serial_d3 = serial_d3 + lane_d3.detach()

    torch.testing.assert_close(d1.detach(), serial_d1, **TOL)
    torch.testing.assert_close(d2.detach(), serial_d2, **TOL)
    torch.testing.assert_close(d3.detach(), serial_d3, **TOL)

    def packed_total_energy(
        p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor
    ) -> torch.Tensor:
        return evaluate_packed_systems(systems, (p0, p1, p2)).energy.sum()

    _, jvp_d1 = torch.func.jvp(packed_total_energy, base_positions, tangents)
    torch.testing.assert_close(jvp_d1, serial_d1, **TOL)


def test_shared_model_parameter_gradients_match_serial_sum() -> None:
    """Grouped and singleton lanes accumulate the serial parameter gradient."""
    par = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    par.set_differentiable("element", "O", "gam")
    par.set_differentiable("element", "H", "gam")
    model = _model(par=par)
    water = _setup(model, H2O)
    methane = _setup(model, CH4)
    systems = (water, methane, water)
    positions = (_geometry(H2O, 0), _geometry(CH4, 0), _geometry(H2O, 1))
    params = tuple(
        tensor
        for tensor in model.parameter_tree.parameters.params.values()
        if tensor.requires_grad
    )
    assert params

    packed = evaluate_packed_systems(systems, positions)
    packed_grads = torch.autograd.grad(
        packed.energy.sum(), params, allow_unused=True, retain_graph=True
    )
    serial = [
        system.singlepoint(position)
        for system, position in zip(systems, positions)
    ]
    serial_grads = torch.autograd.grad(
        sum(result.energy.sum() for result in serial),
        params,
        allow_unused=True,
    )

    nonzero = 0
    for packed_grad, serial_grad in zip(packed_grads, serial_grads):
        if serial_grad is None:
            assert packed_grad is None
            continue
        torch.testing.assert_close(packed_grad, serial_grad, **TOL)
        nonzero += int(float(packed_grad.abs().max()) > 0.0)
    assert nonzero > 0


# Fallback routes


def test_valid_non_vmap_systems_are_evaluated_independently() -> None:
    """libcint and SCF-free lanes use the eager route; implicit (maxiter>0) uses vmap."""
    pytest.importorskip("tad_libcint")
    assert can_vmap_system(_setup(_model(differentiation="implicit"), H2O))
    variants = {
        "libcint": _model(int_driver=labels.INTDRIVER_LIBCINT),
        "scf-free": _model(exclude=["scf"]),
    }
    for name, model in variants.items():
        system = _setup(model, H2O)
        assert not can_vmap_system(system), name
        systems = (system, system)
        positions = (_geometry(H2O, 0), _geometry(H2O, 1))
        assert _group_layout(group_lanes(systems)) == [
            ((0,), False),
            ((1,), False),
        ], name

        packed = evaluate_packed_systems(systems, positions)
        for lane, position in enumerate(positions):
            reference = system.singlepoint(position)
            torch.testing.assert_close(
                packed.energy[lane], reference.energy, **TOL
            )


def test_invalid_configuration_raises_instead_of_falling_back() -> None:
    """Configuration errors are not hidden by the independent route."""
    system = _setup(_model(), H2O)
    invalid = _setup(_model(fermi_maxiter=-1), H2O)

    with pytest.raises(ValueError, match="Fermi maxiter"):
        evaluate_packed_systems(
            (system, invalid), (_geometry(H2O, 0), _geometry(H2O, 1))
        )


def test_result_fields_are_all_split_from_a_mapped_group() -> None:
    """Mapped group evaluation populates every expected Result field and label."""
    system = _setup(_model(), H2O)
    positions = torch.stack([_geometry(H2O, 0), _geometry(H2O, 1)], dim=0)
    group = group_lanes((system, system))[0]
    charges = torch.zeros(2, dtype=DTYPE)

    mapped = evaluate_lane_group(
        group, _sp_fixed, positions, charges, None, None, None
    )
    reference = system.singlepoint(positions[1])

    for field in fields(Result):
        expected = getattr(reference, field.name)
        actual = getattr(mapped, field.name)
        assert (actual is None) == (expected is None), field.name
    assert [label for label, _ in mapped.classical] == [
        label for label, _ in reference.classical
    ]
    assert mapped.charges is not None and reference.charges is not None
    assert (mapped.charges.dipole is None) == (reference.charges.dipole is None)


@pytest.mark.parametrize(
    "module",
    [
        "dxtb._src.calculators.canonical_padding",
        "dxtb._src.calculators.padding",
        "dxtb._src.calculators.padded_integrals",
        "dxtb._src.calculators.lane_evaluation",
        "dxtb._src.calculators.packed_result",
        "dxtb._src.scf.padded",
    ],
)
def test_cross_composition_padding_modules_are_removed(module: str) -> None:
    """No legacy padding or split lane/packed modules remain."""
    from importlib.util import find_spec

    assert find_spec(module) is None


def test_outer_jacrev_and_jacfwd_of_calculator_forces_match_hessian() -> None:
    """Outer torch.func transforms see forces derivatives while eager create_graph=False stays detached."""
    from torch.func import jacfwd, jacrev

    calc_1d = Calculator(
        torch.tensor(H2O),
        GFN1_XTB,
        dtype=DTYPE,
        opts={"verbosity": 0},
    )
    pos_1d = _geometry(H2O, 0)
    eager_1d = calc_1d.forces(pos_1d.clone().requires_grad_(True))
    assert eager_1d.requires_grad is False

    hess_1d = calc_1d.hessian(pos_1d)
    torch.testing.assert_close(
        -jacrev(calc_1d.forces)(pos_1d), hess_1d, atol=1e-9, rtol=1e-9
    )
    torch.testing.assert_close(
        -jacfwd(calc_1d.forces)(pos_1d), hess_1d, atol=1e-9, rtol=1e-9
    )

    compositions = (H2O, CH4)
    calc_2d = _calculator(compositions)
    pos_2d = _packed_positions(compositions, (0, 1))
    eager_2d = calc_2d.forces(pos_2d.clone().requires_grad_(True))
    assert eager_2d.requires_grad is False

    hess_2d = calc_2d.hessian(pos_2d)
    jac_rev_2d = -jacrev(calc_2d.forces)(pos_2d)
    for lane, comp in enumerate(compositions):
        nat = len(comp)
        torch.testing.assert_close(
            jac_rev_2d[lane, :nat, :, lane, :nat, :],
            hess_2d[lane, :nat, :, :nat, :],
            atol=1e-9,
            rtol=1e-9,
        )
