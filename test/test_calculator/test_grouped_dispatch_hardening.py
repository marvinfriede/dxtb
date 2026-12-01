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
"""Dispatcher mechanics of BatchPlan and grouped-vmap batching."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from test.test_calculator.test_grouped_vmap_batching import (
    _SETTINGS,
    CH4,
    DTYPE,
    H2,
    H2O,
    NH3,
    TOL,
    _calculator,
    _geometry,
    _model,
    _packed_positions,
    _setup,
)

import pytest
import torch
from torch.overrides import TorchFunctionMode

from dxtb import GFN1_XTB, Calculator, OutputHandler, ParamModule, labels
from dxtb._src.calculators import batch as batch_mod
from dxtb._src.calculators.batch import (
    LaneGroup,
    _enforce_mapped_convergence,
    _sp_fixed,
    _validate_mapped_spin,
    _vmap_group,
    build_batch_plan,
    pack_lane_results,
)
from dxtb._src.calculators.singlepoint import singlepoint
from dxtb._src.components.classicals import new_dispersion
from dxtb._src.scf.iterator import get_refocc
from dxtb._src.typing.exceptions import (
    SCFConvergenceError,
    SCFConvergenceWarning,
)

_HOST_CONVERSIONS = ("item", "tolist", "__bool__", "__int__", "__float__")


@contextmanager
def _count_host_conversions() -> Iterator[Counter]:
    """Count Python-level tensor-to-host conversions inside the block."""
    counter: Counter = Counter()
    originals = {
        name: getattr(torch.Tensor, name) for name in _HOST_CONVERSIONS
    }
    own = {name for name in _HOST_CONVERSIONS if name in vars(torch.Tensor)}

    def _wrap(name: str, original: Callable) -> Callable:
        def wrapper(self, *args, **kwargs):
            counter[name] += 1
            return original(self, *args, **kwargs)

        return wrapper

    for name, original in originals.items():
        setattr(torch.Tensor, name, _wrap(name, original))
    try:
        yield counter
    finally:
        for name, original in originals.items():
            if name in own:
                setattr(torch.Tensor, name, original)
            else:
                delattr(torch.Tensor, name)


def _identity_partition(systems) -> list[int]:
    ids = [id(system) for system in systems]
    return [ids.index(i) for i in ids]


def _padded_numbers(compositions) -> torch.Tensor:
    numbers = torch.zeros(
        (len(compositions), max(map(len, compositions))), dtype=torch.int64
    )
    for lane, composition in enumerate(compositions):
        numbers[lane, : len(composition)] = torch.tensor(composition)
    return numbers


def test_dedup_key_partitions_lanes_by_composition() -> None:
    """BatchPlan deduplicates identical right-padded compositions."""
    compositions = (H2O, CH4, H2O, NH3, CH4, H2O)
    calc = _calculator(compositions)
    assert _identity_partition(calc.plan.lane_systems) == [0, 1, 0, 3, 1, 0]


def test_interior_zero_padding_is_rejected_at_boundary() -> None:
    """Non-contiguous interior zero slots raise ValueError at plan creation."""
    numbers = torch.zeros((3, 6), dtype=torch.int64)
    numbers[0, :3] = torch.tensor(H2O)
    numbers[1, [0, 2, 5]] = torch.tensor(H2O)
    numbers[2, :5] = torch.tensor(CH4)
    with pytest.raises(ValueError, match="right-padded"):
        Calculator(
            numbers,
            GFN1_XTB,
            opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
            dtype=DTYPE,
            auto_int_level=False,
        )


class _BoolMaskIndexCounter(TorchFunctionMode):
    """Count dynamic-shape Boolean-mask indexing (``t[mask]``)."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__getitem__:
            index = args[1]
            indices = index if isinstance(index, tuple) else (index,)
            if any(
                isinstance(item, torch.Tensor) and item.dtype == torch.bool
                for item in indices
            ):
                self.count += 1
        return func(*args, **(kwargs or {}))


def test_lane_numbers_slice_prefix_without_boolean_masks() -> None:
    """Right-padded lane numbers slice prefix atoms without bool masks."""
    numbers = _padded_numbers((H2O, CH4, H2O))
    par = ParamModule(GFN1_XTB, dtype=DTYPE)
    d3 = new_dispersion(numbers, par, dtype=DTYPE)
    assert d3 is not None
    model = replace(_model(par=par, exclude=["disp"]), classical=(d3,))

    with _BoolMaskIndexCounter() as counter:
        plan = build_batch_plan(
            numbers, model, dd={"device": numbers.device, "dtype": DTYPE}
        )
    assert counter.count == 0
    for lane, system in enumerate(plan.lane_systems):
        nat = plan.nats[lane]
        assert torch.equal(system.numbers, numbers[lane, :nat])


def test_dedup_host_conversions_do_not_scale_with_batch_or_atoms() -> None:
    """BatchPlan construction transfers numbers in bulk, not per atom."""
    counts = []
    model = _model()
    for batch in (2, 12):
        nums = _padded_numbers((CH4,) * batch)
        with _count_host_conversions() as counter:
            plan = build_batch_plan(
                nums, model, dd={"device": nums.device, "dtype": DTYPE}
            )
        assert len({id(s) for s in plan.lane_systems}) == 1
        counts.append(dict(counter))
    assert counts[0] == counts[1]


def test_each_distinct_system_is_classified_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six lanes over three compositions check vmap eligibility once per group."""
    calls: list[int] = []
    original = batch_mod._is_vmap_eligible

    def counting(system):
        calls.append(id(system))
        return original(system)

    monkeypatch.setattr(batch_mod, "_is_vmap_eligible", counting)
    compositions = (H2O, CH4, H2O, NH3, H2O, CH4)
    calc = _calculator(compositions)
    assert len(calls) == 2 and len(set(calls)) == 2
    calls.clear()
    calc.singlepoint(_packed_positions(compositions, range(6)))
    assert calls == []


def test_direct_singlepoint_still_validates() -> None:
    """A direct single point keeps the configuration validation."""
    system = _setup(_model(fermi_maxiter=-1), H2O)
    with pytest.raises(ValueError, match="Fermi maxiter"):
        singlepoint(system, _geometry(H2O, 0))


_ELECTRON_CASES = [
    (0.0, 0.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (1.0, 0.0),
    (0.0, 2.0),
    (0.5, 0.0),
    (0.6, 0.0),
    (-0.4, 0.0),
    (0.0, 10.0),
    (-2.0, 2.0),
]


def test_group_electron_rules_match_single_system_rules() -> None:
    """The grouped spin check equals the eager single-System check per lane."""
    system = _setup(_model(), H2O)
    assert system.h0_setup is not None
    expected_invalid = []
    for lane, (charge, spin) in enumerate(_ELECTRON_CASES):
        try:
            get_refocc(
                system.h0_setup.refocc,
                torch.tensor(charge, dtype=DTYPE),
                torch.tensor(spin, dtype=DTYPE),
                system.ihelp,
                validate_spin=True,
            )
        except ValueError:
            expected_invalid.append(lane)
    assert expected_invalid

    chrg_b = torch.tensor([c for c, _ in _ELECTRON_CASES], dtype=DTYPE)
    spin_b = torch.tensor([s for _, s in _ELECTRON_CASES], dtype=DTYPE)
    for lane in range(len(_ELECTRON_CASES)):
        group = LaneGroup(
            system=system,
            lane_indices=(lane,),
            index_tensor=torch.tensor([lane], dtype=torch.int64),
            use_vmap=True,
        )
        try:
            _validate_mapped_spin(group, chrg_b, spin_b)
            raised = False
        except ValueError:
            raised = True
        assert raised == (lane in expected_invalid), lane


def test_group_electron_validation_raises_matching_error() -> None:
    """Mixed valid/invalid lanes raise the eager get_refocc error."""
    calc = _calculator((H2O,) * 5)
    system = calc.plan.groups[0].system
    assert system.h0_setup is not None
    positions = _packed_positions((H2O,) * 5, range(5))
    charges = torch.tensor([0.0, 0.5, 1.0, 0.0, 0.0], dtype=DTYPE)
    spins = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0], dtype=DTYPE)

    with pytest.raises(ValueError) as excinfo:
        calc.singlepoint(positions, chrg=charges, spin=spins)

    with pytest.raises(ValueError) as reference:
        get_refocc(
            system.h0_setup.refocc,
            torch.tensor(1.0, dtype=DTYPE),
            torch.tensor(0.0, dtype=DTYPE),
            system.ihelp,
            validate_spin=True,
        )
    assert str(excinfo.value) == str(reference.value)

    calc3 = _calculator((H2O,) * 3)
    with pytest.raises(ValueError, match="larger than"):
        calc3.singlepoint(
            positions[:3],
            chrg=torch.zeros(3, dtype=DTYPE),
            spin=torch.tensor([0.0, 2.0, 10.0], dtype=DTYPE),
        )


def test_valid_groups_need_no_per_lane_electron_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid groups never invoke per-lane get_refocc error formatting."""
    calls: list[int] = []
    original = batch_mod.get_refocc

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(batch_mod, "get_refocc", counting)
    calc = _calculator((H2O,) * 3)
    positions = _packed_positions((H2O,) * 3, range(3))
    chrg = torch.tensor([0.0, 0.0, 0.5], dtype=DTYPE)
    for spin in (None, torch.tensor([0.0, 2.0, 0.0], dtype=DTYPE)):
        calc.singlepoint(positions, chrg=chrg, spin=spin)
    assert calls == []


@pytest.mark.parametrize("force", [False, True])
def test_mapped_nonconvergence_policy_per_lane(force: bool) -> None:
    """Every unconverged mapped lane warns, or the first one raises."""
    calc = _calculator((H2O,) * 3, maxiter=1, force_convergence=force)
    positions = _packed_positions((H2O,) * 3, range(3))

    OutputHandler.clear_warnings()
    if force:
        with pytest.raises(SCFConvergenceError):
            calc.singlepoint(positions)
        assert OutputHandler.warnings == []
    else:
        calc.singlepoint(positions)
        assert [w[1] for w in OutputHandler.warnings] == [
            SCFConvergenceWarning
        ] * 3
    OutputHandler.clear_warnings()


def test_mapped_orbital_capacity_failure_raises() -> None:
    """Mapped lanes exceeding orbital capacity raise ValueError like 1D."""
    calc1 = Calculator(
        torch.tensor(H2, dtype=torch.int64),
        GFN1_XTB,
        opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
        dtype=DTYPE,
        auto_int_level=False,
    )
    calc3 = _calculator((H2,) * 3)
    positions = _packed_positions((H2,) * 3, range(3))

    with pytest.raises(ValueError) as reference:
        calc1.singlepoint(positions[0], chrg=torch.tensor(-6.5, dtype=DTYPE))
    with pytest.raises(ValueError) as excinfo:
        calc3.singlepoint(
            positions, chrg=torch.tensor([0.0, -6.5, -6.5], dtype=DTYPE)
        )
    assert str(excinfo.value) == str(reference.value)


def test_group_status_inspection_is_one_host_decision() -> None:
    """Status of a mapped group is inspected with one host transfer."""
    counts = []
    for batch in (2, 6):
        calc = _calculator((H2O,) * batch, maxiter=1)
        positions = _packed_positions((H2O,) * batch, range(batch))
        group = calc.plan.groups[0]
        assert group.use_vmap
        mapped = _vmap_group(
            group,
            _sp_fixed,
            positions,
            torch.zeros((batch, 1), dtype=DTYPE),
            None,
            None,
            None,
            direct=True,
        )
        OutputHandler.clear_warnings()
        with _count_host_conversions() as counter:
            _enforce_mapped_convergence(group, mapped)
        assert len(OutputHandler.warnings) == batch
        OutputHandler.clear_warnings()
        counts.append(dict(counter))
    assert counts[0] == counts[1]
    assert counts[0].get("tolist", 0) == 1


def test_mapped_dispatch_host_conversions_do_not_scale_with_group_size() -> (
    None
):
    """Public conformer batches: structural host decisions are O(1) in B."""
    counts = []
    for batch in (2, 6):
        calc = _calculator((H2O,) * batch)
        positions = _packed_positions((H2O,) * batch, range(batch))
        spin = torch.zeros(batch, dtype=DTYPE)
        calc.singlepoint(positions, spin=spin)
        with _count_host_conversions() as counter:
            calc.singlepoint(positions, spin=spin)
        counts.append(dict(counter))
    assert counts[0] == counts[1]


def test_packing_right_pads_atoms_and_preserves_gradients() -> None:
    """pack_lane_results right-pads heterogeneous lanes with exact gradients."""
    model = _model()
    systems = (_setup(model, H2O), _setup(model, CH4), _setup(model, H2O))
    positions = (_geometry(H2O, 0), _geometry(CH4, 0), _geometry(H2O, 1))
    results = [singlepoint(s, p) for s, p in zip(systems, positions)]

    target = 7
    leaves = [r.energy.detach().clone().requires_grad_(True) for r in results]
    dipoles = [
        torch.randn((r.energy.shape[-1], 3), dtype=DTYPE, requires_grad=True)
        for r in results
    ]
    lanes = [
        replace(r, energy=e, charges=replace(r.charges, dipole=d))
        for r, e, d in zip(results, leaves, dipoles)
    ]

    packed = pack_lane_results(lanes, target_atoms=target)
    for lane, (e, d) in enumerate(zip(leaves, dipoles)):
        nat = e.shape[-1]
        expected = torch.zeros(target, dtype=DTYPE)
        expected[:nat] = e.detach()
        torch.testing.assert_close(packed.energy[lane], expected, **TOL)
        expected_dip = torch.zeros((target, 3), dtype=DTYPE)
        expected_dip[:nat] = d.detach()
        torch.testing.assert_close(
            packed.charges.dipole[lane], expected_dip, **TOL
        )

    weights = torch.randn(packed.energy.shape, dtype=DTYPE)
    dipole_weights = torch.randn(packed.charges.dipole.shape, dtype=DTYPE)
    objective = (weights * packed.energy).sum() + (
        dipole_weights * packed.charges.dipole
    ).sum()
    grads = torch.autograd.grad(objective, [*leaves, *dipoles])
    for lane, e in enumerate(leaves):
        nat = e.shape[-1]
        torch.testing.assert_close(grads[lane], weights[lane, :nat], **TOL)
        torch.testing.assert_close(
            grads[3 + lane], dipole_weights[lane, :nat], **TOL
        )
