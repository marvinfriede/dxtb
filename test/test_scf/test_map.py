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
"""E4.0 raw charge-map characterization and purity checks."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from types import SimpleNamespace
from typing import Callable

import pytest
import torch
from tad_mctc import storch
from tad_mctc.math import einsum
from tad_mctc.tree import context
from torch.func import jacfwd, jacrev, jvp, vmap

import dxtb._src.scf.map as functional_map
from dxtb import GFN1_XTB, GFN2_XTB, Calculator, labels
from dxtb._src.basis.indexhelper import IndexHelper
from dxtb._src.calculators.model import Model
from dxtb._src.calculators.singlepoint import (
    _interaction_cache,
    build_integral_matrices,
)
from dxtb._src.components.base import Component
from dxtb._src.components.classicals.dispersion.d3 import DispersionD3
from dxtb._src.components.interactions import Interaction, InteractionList
from dxtb._src.components.interactions.base import InteractionCache
from dxtb._src.components.interactions.container import Charges
from dxtb._src.components.interactions.coulomb.multipole import AES2
from dxtb._src.components.interactions.coulomb.secondorder import ES2
from dxtb._src.components.interactions.coulomb.thirdorder import ES3
from dxtb._src.components.interactions.dispersion.d4sc import DispersionD4SC
from dxtb._src.components.interactions.field.efield import ElectricField
from dxtb._src.components.interactions.field.efieldgrad import ElectricFieldGrad
from dxtb._src.components.interactions.list import InteractionListCache
from dxtb._src.components.interactions.solvation.alpb import GeneralizedBorn
from dxtb._src.constants import defaults
from dxtb._src.param import ParamModule
from dxtb._src.scf import (
    ChargeLayout,
    Charges,
    Potential,
    PotentialLayout,
    fock_initial_guess,
    fock_map,
    free_energy_from_spectral,
    interaction_energy_from_charges,
    pack_charges,
    pack_potential,
    potential_from_charges,
    potential_initial_guess,
    potential_layout,
    potential_map,
    scf_interactions_eligible,
    scf_map,
    setup_scf_inputs,
    unpack_charges,
    unpack_potential,
    validate_scf_interactions,
)
from dxtb._src.scf.converger import LinearConverger
from dxtb._src.scf.guess import get_guess
from dxtb._src.scf.iterator import get_refocc
from dxtb._src.scf.map import (
    _transitional_diagonalize,
    evaluate_hamiltonian,
)
from dxtb._src.scf.problem import SCFProblem, SCFVariable
from dxtb._src.scf.solver import (
    SCFSolverSettings,
    _solve_map,
    solve_scf_problem,
)
from dxtb._src.wavefunction import filling

from ..molecules import mols
from ..utils import get_param_module
from ..utils import scf_options as _scf_options
from .samples import samples


def _prepare_case(
    method: int,
    *,
    sample_name: str = "H2O",
    charge: float | torch.Tensor = 0.0,
    spin: float = 0.0,
    field: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    par: ParamModule | None = None,
    dtype: torch.dtype = torch.float64,
    int_level: int | None = None,
    scf_options: dict[str, object] | None = None,
    setup_functional: bool = True,
) -> SimpleNamespace:
    sample = (
        samples[sample_name] if sample_name in samples else mols[sample_name]
    )
    numbers = sample["numbers"].to(device="cpu")
    if positions is None:
        positions = sample["positions"].to(device="cpu", dtype=dtype).clone()
    if par is None:
        if method is GFN1_XTB:
            parameter_model = "gfn1"
        elif method is GFN2_XTB:
            parameter_model = "gfn2"
        else:
            raise ValueError(f"Unknown parameter model {method!r}.")
        par = get_param_module(
            parameter_model,
            device="cpu",
            dtype=dtype,
        )
    if int_level is None:
        int_level = (
            labels.INTLEVEL_DIPOLE
            if field is not None
            else labels.INTLEVEL_QUADRUPOLE
        )
    opts: dict[str, object] = {
        "verbosity": 0,
        "differentiation": "unrolled",
        **_scf_options("anderson", "charge"),
        "int_driver": labels.INTDRIVER_PYTORCH,
        "int_level": int_level,
        "fermi_etemp": 0.0,
    }
    if scf_options is not None:
        opts.update(scf_options)
    calc = Calculator(
        numbers,
        par,
        device="cpu",
        dtype=dtype,
        opts=opts,
    )
    system = calc.model.setup(numbers, dd=calc.dd)
    if isinstance(charge, torch.Tensor):
        charge_tensor = charge.reshape(1).to(
            device=positions.device, dtype=positions.dtype
        )
    else:
        charge_tensor = positions.new_tensor([charge])
    spin_tensor = positions.new_tensor([spin])
    integrals, refocc = build_integral_matrices(
        system.integral_setup,
        system.h0_setup,
        system.ihelp,
        positions,
        charge_tensor,
    )
    n0, occupation, nel = get_refocc(
        refocc, charge_tensor, spin_tensor, system.ihelp
    )

    interactions = system.interactions
    if field is not None:
        interactions = InteractionList(
            *system.interactions.components, ElectricField(field=field)
        )
    interaction_data = _interaction_cache(system, positions, interactions)
    guess = get_guess(
        numbers,
        positions,
        charge_tensor,
        system.ihelp,
        system.config.scf.guess,
    )
    inputs = None
    if setup_functional:
        inputs = setup_scf_inputs(
            numbers,
            integrals,
            n0,
            occupation,
            nel,
            interactions,
            interaction_data,
            system.ihelp,
            system.config.scf,
        )
    if inputs is not None:
        initial_charges = Charges(
            mono=guess,
            dipole=(
                None
                if inputs.charge_layout.dipole_shape is None
                else guess.new_zeros(inputs.charge_layout.dipole_shape)
            ),
            quad=(
                None
                if inputs.charge_layout.quadrupole_shape is None
                else guess.new_zeros(inputs.charge_layout.quadrupole_shape)
            ),
        )
        rep = system.config.scf.variable
        if rep == SCFVariable.CHARGE:
            x = pack_charges(initial_charges, inputs.charge_layout)
        elif rep == SCFVariable.POTENTIAL:
            x, _ = potential_initial_guess(initial_charges, inputs)
        elif rep == SCFVariable.FOCK:
            x = fock_initial_guess(initial_charges, inputs)
        else:
            raise ValueError(f"Unknown variable {rep!r}.")
    else:
        x = guess.unsqueeze(0)
    return SimpleNamespace(
        method=method,
        sample_name=sample_name,
        int_level=int_level,
        field=field,
        par=par,
        calc=calc,
        system=system,
        positions=positions,
        charge=charge_tensor,
        spin=spin_tensor,
        integrals=integrals,
        refocc=refocc,
        n0=n0,
        occupation=occupation,
        nel=nel,
        interactions=interactions,
        interaction_data=interaction_data,
        x=x,
        initial_charges=guess,
        inputs=inputs,
        scf_options=scf_options,
    )


def _assert_tensor_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-13)


def _assert_directional_fd(
    function: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
    gradient: torch.Tensor,
    direction: torch.Tensor | None = None,
    one_sided: int | None = None,
) -> None:
    """Check one response direction against a detected central-FD window."""
    if direction is None:
        direction = gradient.detach()
    direction = direction / torch.linalg.vector_norm(direction)
    automatic = torch.sum(gradient.detach() * direction)
    steps = (1.0e-3, 5.0e-4, 2.0e-4, 1.0e-4, 5.0e-5)
    finite_differences = []
    for step in steps:
        delta = point.new_tensor(step)
        if one_sided is None:
            difference = function(
                point.detach() + delta * direction
            ) - function(point.detach() - delta * direction)
            denominator = 2.0 * delta
        else:
            assert one_sided in (-1, 1)
            difference = function(
                point.detach() + one_sided * delta * direction
            ) - function(point.detach())
            denominator = one_sided * delta
        finite_differences.append(difference / denominator)
    windows = [
        torch.stack(finite_differences[index : index + 3])
        for index in range(len(finite_differences) - 2)
    ]
    plateau = min(
        windows, key=lambda values: float(values.max() - values.min())
    )
    center = plateau.median()
    spread = plateau.max() - plateau.min()
    assert torch.isfinite(plateau).all()
    assert spread < 5.0e-5 * max(1.0, float(center.abs()))
    assert torch.isclose(
        automatic,
        center,
        rtol=5.0e-6,
        atol=max(8.0 * float(spread), 2.0e-7),
    ), (automatic, center, spread, finite_differences)


def _snapshot_tree(value: object, seen: dict[int, int] | None = None) -> object:
    """Copy tensor values through a small persistent-state object graph."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if value is None or isinstance(value, (str, int, float, bool, torch.dtype)):
        return value
    if seen is None:
        seen = {}
    identity = id(value)
    if identity in seen:
        return ("cycle", seen[identity])
    seen[identity] = len(seen)
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple(
                (field.name, _snapshot_tree(getattr(value, field.name), seen))
                for field in fields(value)
            ),
        )
    if isinstance(value, dict):
        return tuple(
            (key, _snapshot_tree(item, seen))
            for key, item in sorted(
                value.items(), key=lambda pair: str(pair[0])
            )
        )
    if isinstance(value, (tuple, list)):
        return tuple(_snapshot_tree(item, seen) for item in value)
    slots: list[str] = []
    for cls in type(value).__mro__:
        declared = getattr(cls, "__slots__", ())
        slots.extend((declared,) if isinstance(declared, str) else declared)
    if slots:
        return (
            type(value).__qualname__,
            tuple(
                (name, _snapshot_tree(getattr(value, name), seen))
                for name in dict.fromkeys(slots)
                if name not in ("__dict__", "__weakref__")
                and hasattr(value, name)
            ),
        )
    if hasattr(value, "__dict__"):
        return (
            type(value).__qualname__,
            _snapshot_tree(vars(value), seen),
        )
    return value


def _assert_snapshot_equal(actual: object, expected: object) -> None:
    if isinstance(actual, torch.Tensor):
        assert isinstance(expected, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        return
    if isinstance(actual, tuple):
        assert isinstance(expected, tuple)
        assert len(actual) == len(expected)
        for current, original in zip(actual, expected):
            _assert_snapshot_equal(current, original)
        return
    assert actual == expected


def _tensor_leaves(
    value: object, seen: set[int] | None = None
) -> tuple[torch.Tensor, ...]:
    """Collect tensor values from call-local interaction data."""
    if isinstance(value, torch.Tensor):
        return (value,)
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return ()
    seen.add(identity)
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(
            leaf
            for field in fields(value)
            for leaf in _tensor_leaves(getattr(value, field.name), seen)
        )
    if isinstance(value, dict):
        return tuple(
            leaf
            for item in value.values()
            for leaf in _tensor_leaves(item, seen)
        )
    if isinstance(value, (tuple, list)):
        return tuple(
            leaf for item in value for leaf in _tensor_leaves(item, seen)
        )
    slots: list[str] = []
    for cls in type(value).__mro__:
        declared = getattr(cls, "__slots__", ())
        slots.extend((declared,) if isinstance(declared, str) else declared)
    if slots:
        return tuple(
            leaf
            for name in dict.fromkeys(slots)
            if name not in ("__dict__", "__weakref__") and hasattr(value, name)
            for leaf in _tensor_leaves(getattr(value, name), seen)
        )
    if hasattr(value, "__dict__"):
        return _tensor_leaves(vars(value), seen)
    return ()


@pytest.mark.parametrize(
    "layout,charges",
    [
        pytest.param(
            ChargeLayout((5,)),
            Charges(mono=torch.arange(5, dtype=torch.double)),
            id="monopole",
        ),
        pytest.param(
            ChargeLayout((5,), (2, 3)),
            Charges(
                mono=torch.arange(5, dtype=torch.double),
                dipole=torch.arange(6, dtype=torch.double).reshape(2, 3),
            ),
            id="dipole",
        ),
        pytest.param(
            ChargeLayout((5,), (2, 3), (2, 6)),
            Charges(
                mono=torch.arange(5, dtype=torch.double),
                dipole=torch.arange(6, dtype=torch.double).reshape(2, 3),
                quad=torch.arange(12, dtype=torch.double).reshape(2, 6),
            ),
            id="quadrupole",
        ),
    ],
)
def test_charge_layout_round_trip(
    layout: ChargeLayout, charges: Charges
) -> None:
    packed = pack_charges(charges, layout)
    unpacked = unpack_charges(packed, layout)
    _assert_tensor_equal(packed, pack_charges(unpacked, layout))
    _assert_tensor_equal(unpacked.mono, charges.mono)
    if charges.dipole is not None:
        assert unpacked.dipole is not None
        _assert_tensor_equal(unpacked.dipole, charges.dipole)
    if charges.quad is not None:
        assert unpacked.quad is not None
        _assert_tensor_equal(unpacked.quad, charges.quad)
    if packed.shape[0] > 1:
        for row, shape in enumerate(layout.shapes):
            length = shape[0]
            for size in shape[1:]:
                length *= size
            if length < packed.shape[-1]:
                assert torch.all(packed[row, length:] == defaults.PADNZ)


def _check_raw_map_invariants(case: SimpleNamespace, x: torch.Tensor) -> None:
    """Verify spectral projector, Mulliken charges, and potential consistency."""
    actual = scf_map(x.clone(), case.inputs)
    if actual.fermi_status is not None:
        assert torch.isfinite(actual.fermi_status.residual).all()
        assert bool(actual.fermi_status.converged.all())
        assert bool(actual.fermi_status.electron_count_ok.all())

    unpacked = unpack_charges(actual.mapped_x, case.inputs.charge_layout)
    _assert_tensor_equal(actual.charges.mono, unpacked.mono)
    if unpacked.dipole is not None:
        assert actual.charges.dipole is not None
        _assert_tensor_equal(actual.charges.dipole, unpacked.dipole)
    if unpacked.quad is not None:
        assert actual.charges.quad is not None
        _assert_tensor_equal(actual.charges.quad, unpacked.quad)

    input_charges = unpack_charges(x, case.inputs.charge_layout)
    expected_potential = potential_from_charges(input_charges, case.inputs)
    _assert_tensor_equal(actual.driving_potential.mono, expected_potential.mono)
    if expected_potential.dipole is not None:
        assert actual.driving_potential.dipole is not None
        _assert_tensor_equal(
            actual.driving_potential.dipole, expected_potential.dipole
        )
    if expected_potential.quad is not None:
        assert actual.driving_potential.quad is not None
        _assert_tensor_equal(
            actual.driving_potential.quad, expected_potential.quad
        )

    # Coefficients are compared through their occupation-weighted
    # projector, which is invariant to eigenvector column signs.
    projector = torch.einsum(
        "ik,k,jk->ij",
        actual.coefficients,
        actual.occupation.sum(-2),
        actual.coefficients,
    )
    _assert_tensor_equal(projector, actual.density)


def test_gfn1_h2o_raw_map_initial_and_perturbed() -> None:
    initial = _prepare_case(GFN1_XTB)
    _check_raw_map_invariants(initial, initial.x)

    perturbed = _prepare_case(GFN1_XTB)
    x = perturbed.x.clone()
    x[0, 0] += 0.025
    _check_raw_map_invariants(perturbed, x)


def test_monopole_only_raw_map() -> None:
    case = _prepare_case(GFN1_XTB, int_level=labels.INTLEVEL_HCORE)
    assert case.inputs.charge_layout.dipole_shape is None
    assert case.inputs.charge_layout.quadrupole_shape is None
    _check_raw_map_invariants(case, case.x)


def test_gfn2_h2o_multipole_raw_map() -> None:
    case = _prepare_case(GFN2_XTB)
    assert case.inputs.charge_layout.dipole_shape is not None
    assert case.inputs.charge_layout.quadrupole_shape is not None
    _check_raw_map_invariants(case, case.x)


@pytest.mark.parametrize(
    "sample_name,method,charge,spin,temperature",
    [
        pytest.param("H2O", GFN1_XTB, 0.0, 0.0, 300.0, id="gfn1-300K"),
        pytest.param("H2O", GFN1_XTB, 1.0, 1.0, 1000.0, id="open-shell"),
        pytest.param(
            "H2O", GFN1_XTB, 0.25, 0.0, 5000.0, id="fractional-charge"
        ),
        pytest.param(
            "LiH", GFN1_XTB, 0.5, 0.0, 5000.0, id="small-gap-fractional"
        ),
        pytest.param("H2O", GFN2_XTB, 0.0, 0.0, 300.0, id="gfn2-multipoles"),
        pytest.param("NO2", GFN2_XTB, 0.0, 1.0, 300.0, id="gfn2-no2-doublet"),
    ],
)
def test_finite_temperature_raw_map_invariants(
    sample_name: str,
    method: int,
    charge: float,
    spin: float,
    temperature: float,
) -> None:
    """Finite-T occupation, density and charge map satisfy physical invariants."""
    case = _prepare_case(
        method,
        sample_name=sample_name,
        charge=charge,
        spin=spin,
        scf_options={"fermi_etemp": temperature},
    )
    assert case.inputs.fermi_settings is not None
    _check_raw_map_invariants(case, case.x)


def test_integrated_fermi_evaluation_uses_one_authoritative_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One evaluation shares configured Fermi primal state and status."""
    case = _prepare_case(
        GFN2_XTB,
        sample_name="NO2",
        spin=1.0,
        scf_options={
            "fermi_etemp": 300.0,
            "fermi_maxiter": 37,
            "fermi_diff_order": 3,
            "fermi_thresh": 2.0e-12,
        },
    )
    settings = case.inputs.fermi_settings
    assert settings is not None
    original = filling._get_fermi_occupation_core_state
    calls: list[tuple[tuple[object, ...], dict[str, object], object]] = []

    def record(*args: object, **kwargs: object):
        state = original(*args, **kwargs)
        calls.append((args, kwargs, state))
        return state

    monkeypatch.setattr(filling, "_get_fermi_occupation_core_state", record)
    spectral = evaluate_hamiltonian(case.inputs.integrals.hcore, case.inputs)

    assert len(calls) == 1
    args, kwargs, state = calls[0]
    assert args[0] is case.inputs.nel
    assert args[1].shape[-2:] == (2, case.inputs.orbital_mask.shape[-1])
    assert args[2] is settings.kt
    assert kwargs["mask"].shape == (
        *case.inputs.nel.shape,
        *case.inputs.orbital_mask.shape,
    )
    assert torch.equal(
        kwargs["mask"], case.inputs.orbital_mask.expand_as(kwargs["mask"])
    )
    assert kwargs["thr"] is settings.threshold
    assert kwargs["maxiter"] == settings.maxiter == 37
    assert kwargs["diff_order"] == settings.diff_order == 3
    assert spectral.fermi_status is state.result.status
    torch.testing.assert_close(
        spectral.occupation.sum(-1), case.inputs.nel, atol=1.0e-4, rtol=0.0
    )
    assert torch.isfinite(spectral.density).all()


def test_no2_integrated_fermi_channels_share_density_response() -> None:
    """NO2 alpha/beta filling and invariant density retain channel semantics."""
    case = _prepare_case(
        GFN2_XTB,
        sample_name="NO2",
        spin=1.0,
        scf_options={"fermi_etemp": 300.0, "fermi_diff_order": 3},
    )
    inputs = case.inputs
    assert inputs.fermi_settings is not None
    h0 = inputs.integrals.hcore
    direction = torch.zeros_like(h0)
    direction[0, 1] = direction[1, 0] = 0.2
    weight = torch.zeros_like(h0)
    weight[0, 1] = weight[1, 0] = 0.5

    def scalar(parameter: torch.Tensor) -> torch.Tensor:
        result = evaluate_hamiltonian(h0 + parameter * direction, inputs)
        assert result.fermi_status is not None
        torch.testing.assert_close(
            result.occupation.sum(-1), inputs.nel, atol=1.0e-4, rtol=0.0
        )
        return torch.sum(weight * result.density)

    parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)
    primal = evaluate_hamiltonian(h0, inputs)
    assert primal.fermi_status is not None
    assert primal.occupation.shape[-2] == 2
    assert torch.allclose(
        primal.occupation.sum(-1), inputs.nel, atol=1.0e-4, rtol=0.0
    )
    reverse = torch.autograd.grad(scalar(parameter), parameter)[0]
    _, tangent = jvp(
        scalar, (parameter.detach(),), (torch.ones_like(parameter),)
    )
    forward = jacfwd(scalar)(parameter.detach())
    torch.testing.assert_close(reverse, tangent, atol=1.0e-7, rtol=1.0e-7)
    torch.testing.assert_close(reverse, forward, atol=1.0e-7, rtol=1.0e-7)


def test_integrated_fermi_exact_degeneracy_is_rotation_invariant() -> None:
    """The full filling-to-density path is smooth at finite-T degeneracy."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={"fermi_etemp": 300.0, "fermi_diff_order": 3},
    )
    n = case.inputs.integrals.hcore.shape[-1]
    identity = torch.eye(n, dtype=case.positions.dtype)
    inputs = replace(
        case.inputs,
        inverse_cholesky=identity,
        integrals=replace(case.inputs.integrals, overlap=identity),
    )
    h0 = torch.zeros_like(inputs.integrals.hcore)
    direction = torch.zeros_like(h0)
    direction[0, 0] = 1.0
    direction[1, 1] = -1.0
    direction[0, 1] = direction[1, 0] = 0.2
    weight = torch.zeros_like(h0)
    weight[0, 0] = 0.3
    weight[1, 1] = -0.1
    weight[0, 1] = weight[1, 0] = 0.4

    def density(matrix: torch.Tensor) -> torch.Tensor:
        spectral = evaluate_hamiltonian(matrix, inputs)
        assert spectral.fermi_status is not None
        torch.testing.assert_close(
            spectral.occupation.sum(-1), inputs.nel, atol=1e-4, rtol=0.0
        )
        torch.testing.assert_close(
            torch.sum(spectral.density * inputs.integrals.overlap.mT),
            inputs.nel.sum(),
            atol=2e-10,
            rtol=0.0,
        )
        return spectral.density

    parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)
    response = lambda value: torch.sum(weight * density(h0 + value * direction))
    reverse = torch.autograd.grad(response(parameter), parameter)[0]
    _, tangent = jvp(
        response, (parameter.detach(),), (torch.ones_like(parameter),)
    )
    forward = jacfwd(response)(parameter.detach())
    torch.testing.assert_close(reverse, tangent, atol=2e-8, rtol=2e-8)
    torch.testing.assert_close(reverse, forward, atol=2e-8, rtol=2e-8)
    step = h0.new_tensor(1.0e-7)
    finite_difference = (response(step) - response(-step)) / (2.0 * step)
    torch.testing.assert_close(reverse, finite_difference, atol=2e-5, rtol=2e-5)

    angle = h0.new_tensor(0.71)
    rotation = torch.eye(n, dtype=h0.dtype)
    rotation[:2, :2] = torch.stack(
        (
            torch.stack((torch.cos(angle), -torch.sin(angle))),
            torch.stack((torch.sin(angle), torch.cos(angle))),
        )
    )
    rotated_direction = rotation @ direction @ rotation.mT
    rotated_weight = rotation @ weight @ rotation.mT

    def rotated_density_response(value: torch.Tensor) -> torch.Tensor:
        result = evaluate_hamiltonian(
            rotation @ (h0 + value * direction) @ rotation.mT, inputs
        )
        return torch.sum(rotated_weight * result.density)

    rotated_parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)
    rotated_first = torch.autograd.grad(
        rotated_density_response(rotated_parameter), rotated_parameter
    )[0]
    torch.testing.assert_close(rotated_first, reverse, atol=2e-8, rtol=2e-8)


def test_integrated_fractional_aufbau_response_matches_legacy_density() -> None:
    """Production evaluation preserves fractional-channel density response."""
    case = _prepare_case(GFN1_XTB, charge=-0.25)
    inputs = case.inputs
    h0 = inputs.integrals.hcore
    direction = torch.diag(
        torch.linspace(-0.1, 0.1, h0.shape[-1], dtype=h0.dtype)
    )
    parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)

    def density(value: torch.Tensor) -> torch.Tensor:
        return evaluate_hamiltonian(h0 + value * direction, inputs).density

    spectral = evaluate_hamiltonian(h0, inputs)
    legacy = einsum(
        "...ik,...k,...jk->...ij",
        spectral.coefficients,
        inputs.occupation.sum(-2),
        spectral.coefficients,
    )
    torch.testing.assert_close(
        spectral.density, legacy, atol=2.0e-10, rtol=2.0e-10
    )
    torch.testing.assert_close(
        torch.sum(spectral.density * inputs.integrals.overlap.mT),
        inputs.nel.sum(),
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    reverse = torch.autograd.grad(
        torch.sum(density(parameter) ** 2), parameter
    )[0]
    _, tangent = jvp(
        lambda value: torch.sum(density(value) ** 2),
        (parameter.detach(),),
        (torch.ones_like(parameter),),
    )
    forward = jacfwd(lambda value: torch.sum(density(value) ** 2))(
        parameter.detach()
    )
    torch.testing.assert_close(reverse, tangent, atol=2.0e-8, rtol=2.0e-8)
    torch.testing.assert_close(reverse, forward, atol=2.0e-8, rtol=2.0e-8)


def test_physical_scf_outputs_do_not_depend_on_reporting_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detaching reporting coefficients leaves physical map responses intact."""
    case = _prepare_case(
        GFN1_XTB, scf_options={"fermi_etemp": 300.0, "fermi_diff_order": 3}
    )
    original = functional_map._transitional_diagonalize
    direction = torch.zeros_like(case.inputs.integrals.hcore)
    direction[0, 1] = direction[1, 0] = 0.15
    parameter = torch.zeros((), dtype=direction.dtype, requires_grad=True)

    def run(detach_coefficients: bool) -> tuple[torch.Tensor, torch.Tensor]:
        def diagonalize(hamiltonian: torch.Tensor, inputs: object):
            energies, coefficients = original(hamiltonian, inputs)
            if detach_coefficients:
                coefficients = coefficients.detach()
            return energies, coefficients

        monkeypatch.setattr(
            functional_map, "_transitional_diagonalize", diagonalize
        )
        integrals = replace(
            case.inputs.integrals,
            hcore=case.inputs.integrals.hcore + parameter * direction,
        )
        inputs = replace(case.inputs, integrals=integrals)
        result = scf_map(case.x, inputs)
        value = (
            torch.sum(result.density**2)
            + torch.sum(result.charges.mono**2)
            + torch.sum(result.mapped_x**2)
            + result.orbital_energy.sum()
        )
        derivative = torch.autograd.grad(value, parameter)[0]
        return value.detach(), derivative.detach()

    connected = run(False)
    detached = run(True)
    torch.testing.assert_close(
        connected[0], detached[0], atol=2e-10, rtol=2e-10
    )
    torch.testing.assert_close(connected[1], detached[1], atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize(
    "partition",
    [labels.FERMI_PARTITION_EQUAL, labels.FERMI_PARTITION_ATOMIC],
)
def test_free_energy_does_not_depend_on_reporting_coefficients(
    partition: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free-energy value and derivatives are owned by the invariant matrix."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            "fermi_etemp": 300.0,
            "fermi_partition": partition,
            "fermi_diff_order": 3,
        },
    )
    original = functional_map._transitional_diagonalize
    h0 = case.inputs.integrals.hcore
    direction = torch.zeros_like(h0)
    direction[0, 1] = direction[1, 0] = 0.15

    def evaluate(parameter: torch.Tensor, detach: bool) -> torch.Tensor:
        def diagonalize(hamiltonian: torch.Tensor, inputs: object):
            energies, coefficients = original(hamiltonian, inputs)
            return energies, coefficients.detach() if detach else coefficients

        monkeypatch.setattr(
            functional_map, "_transitional_diagonalize", diagonalize
        )
        integral = replace(
            case.inputs.integrals, hcore=h0 + parameter * direction
        )
        inputs = replace(case.inputs, integrals=integral)
        spectral = evaluate_hamiltonian(integral.hcore, inputs)
        return free_energy_from_spectral(spectral, inputs).sum()

    def eval_detached(p: torch.Tensor) -> torch.Tensor:
        return evaluate(p, True)

    parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)
    value = evaluate(parameter, False)
    first = torch.autograd.grad(value, parameter, create_graph=True)[0]
    if partition == labels.FERMI_PARTITION_EQUAL:
        second = torch.autograd.grad(first, parameter, create_graph=True)[0]
        third = torch.autograd.grad(second, parameter)[0]
        assert torch.isfinite(torch.stack([first, second, third])).all()
    else:
        assert torch.isfinite(first).all()
        with pytest.raises(
            NotImplementedError, match="fermi_partition='atomic'"
        ):
            torch.autograd.grad(first, parameter)
    reverse = torch.autograd.grad(evaluate(parameter, False), parameter)[0]
    detached_parameter = parameter.detach().requires_grad_()
    detached_value = evaluate(detached_parameter, True)
    detached_first = torch.autograd.grad(detached_value, detached_parameter)[0]
    _, tangent = jvp(
        eval_detached,
        (parameter.detach(),),
        (torch.ones_like(parameter),),
    )
    forward = jacfwd(eval_detached)(parameter.detach())
    torch.testing.assert_close(value.detach(), detached_value.detach())
    torch.testing.assert_close(
        first.detach(), detached_first, atol=2e-8, rtol=2e-8
    )
    torch.testing.assert_close(reverse, tangent, atol=2e-8, rtol=2e-8)
    torch.testing.assert_close(reverse, forward, atol=2e-8, rtol=2e-8)


def test_map_uses_input_potential_and_output_charge_potential_is_distinct() -> (
    None
):
    case = _prepare_case(GFN1_XTB)
    x = case.x.clone()
    x[0, 0] += 0.4
    result = scf_map(x, case.inputs)
    output_potential = potential_from_charges(result.charges, case.inputs)

    assert result.driving_potential.mono is not None
    assert output_potential.mono is not None
    difference = torch.max(
        torch.abs(result.driving_potential.mono - output_potential.mono)
    )
    assert difference > 1.0e-5


def test_full_finalization_recomputes_potential_from_returned_charges() -> None:
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            "maxiter": 1,
            "mix_guess": False,
            "x_atol": 1.0e5,
            "x_atol_max": 1.0e5,
        },
    )
    guess = case.x.clone()
    guess[0, 0] += 0.4
    settings = SCFSolverSettings(
        maxiter=1,
        mix_guess=False,
        damp=0.2,
        x_atol=1.0e5,
        x_atol_max=1.0e5,
    )
    problem = SCFProblem(case.inputs, SCFVariable.CHARGE)
    outcome = _solve_map(
        guess, settings, problem.map, problem=problem, method=LinearConverger()
    )
    result = solve_scf_problem(guess, problem, settings, LinearConverger())
    expected_potential = potential_from_charges(result.charges, case.inputs)
    _assert_tensor_equal(result.potential.mono, expected_potential.mono)
    assert outcome.step.driving_potential is not None
    assert (
        torch.max(
            torch.abs(
                result.potential.mono - outcome.step.driving_potential.mono
            )
        )
        > 1.0e-5
    )


def test_static_scf_configuration_is_validated_at_setup() -> None:
    case = _prepare_case(GFN1_XTB)
    assert not hasattr(case.inputs, "config")
    baseline = scf_map(case.x, case.inputs)

    potential_config = case.system.config.scf
    potential_inputs = setup_scf_inputs(
        case.system.numbers,
        case.integrals,
        case.n0,
        case.occupation,
        case.nel,
        case.interactions,
        case.interaction_data,
        case.system.ihelp,
        potential_config,
    )
    _assert_tensor_equal(
        scf_map(case.x, potential_inputs).mapped_x, baseline.mapped_x
    )

    warm_config = replace(
        case.system.config.scf,
        fermi=replace(case.system.config.scf.fermi, etemp=1000.0),
    )
    warm_inputs = setup_scf_inputs(
        case.system.numbers,
        case.integrals,
        case.n0,
        case.occupation,
        case.nel,
        case.interactions,
        case.interaction_data,
        case.system.ihelp,
        warm_config,
    )
    assert warm_inputs.fermi_settings is not None
    with pytest.raises(ValueError, match="non-negative"):
        setup_scf_inputs(
            case.system.numbers,
            case.integrals,
            case.n0,
            case.occupation,
            case.nel,
            case.interactions,
            case.interaction_data,
            case.system.ihelp,
            replace(
                case.system.config.scf,
                fermi=replace(case.system.config.scf.fermi, etemp=-1.0),
            ),
        )
    with pytest.raises(ValueError, match="maxiter"):
        setup_scf_inputs(
            case.system.numbers,
            case.integrals,
            case.n0,
            case.occupation,
            case.nel,
            case.interactions,
            case.interaction_data,
            case.system.ihelp,
            replace(
                warm_config,
                fermi=replace(warm_config.fermi, maxiter=-1),
            ),
        )

    iterates = torch.stack((case.x, case.x + 0.01))
    before_config_change = vmap(lambda xx: scf_map(xx, case.inputs).mapped_x)(
        iterates
    )
    after_config_change = vmap(lambda xx: scf_map(xx, case.inputs).mapped_x)(
        iterates
    )
    _assert_tensor_equal(after_config_change, before_config_change)


def _initial_potential_guess(
    case: SimpleNamespace,
) -> tuple[torch.Tensor, PotentialLayout]:
    layout = case.inputs.charge_layout
    charges = Charges(
        mono=case.initial_charges,
        dipole=(
            None
            if layout.dipole_shape is None
            else case.initial_charges.new_zeros(layout.dipole_shape)
        ),
        quad=(
            None
            if layout.quadrupole_shape is None
            else case.initial_charges.new_zeros(layout.quadrupole_shape)
        ),
    )
    return potential_initial_guess(charges, case.inputs)


@pytest.mark.parametrize(
    "layout,potential",
    [
        (
            PotentialLayout((5,)),
            Potential(mono=torch.arange(5, dtype=torch.double)),
        ),
        (
            PotentialLayout((5,), (2, 3)),
            Potential(
                mono=torch.arange(5, dtype=torch.double),
                dipole=torch.arange(6, dtype=torch.double).reshape(2, 3),
            ),
        ),
        (
            PotentialLayout((5,), (2, 3), (2, 6)),
            Potential(
                mono=torch.arange(5, dtype=torch.double),
                dipole=torch.arange(6, dtype=torch.double).reshape(2, 3),
                quad=torch.arange(12, dtype=torch.double).reshape(2, 6),
            ),
        ),
    ],
)
def test_potential_layout_round_trip_and_transforms(
    layout: PotentialLayout, potential: Potential
) -> None:
    """Potential packing is fixed-shape and composes with AD transforms."""
    packed = pack_potential(potential, layout)
    unpacked = unpack_potential(packed, layout)
    _assert_tensor_equal(pack_potential(unpacked, layout), packed)
    _assert_tensor_equal(unpacked.mono, potential.mono)
    if potential.dipole is not None:
        assert unpacked.dipole is not None
        _assert_tensor_equal(unpacked.dipole, potential.dipole)
    if potential.quad is not None:
        assert unpacked.quad is not None
        _assert_tensor_equal(unpacked.quad, potential.quad)

    def roundtrip(value: torch.Tensor) -> torch.Tensor:
        return pack_potential(unpack_potential(value, layout), layout)

    physical = torch.zeros(packed.numel(), dtype=torch.bool)
    width = packed.shape[-1]
    for row, shape in enumerate(layout.shapes):
        physical[
            row * width : row * width + int(torch.tensor(shape).prod())
        ] = True
    expected_jacobian = torch.diag(physical.to(packed.dtype))
    jacobian = jacrev(roundtrip)(packed).reshape(packed.numel(), packed.numel())
    torch.testing.assert_close(jacobian, expected_jacobian)
    tangent = torch.randn_like(packed)
    primal, tangent_out = jvp(roundtrip, (packed,), (tangent,))
    _assert_tensor_equal(primal, packed)
    _assert_tensor_equal(
        tangent_out, (tangent.reshape(-1) * physical).reshape_as(tangent)
    )
    _assert_tensor_equal(jacfwd(roundtrip)(packed), jacrev(roundtrip)(packed))
    batch = torch.stack((packed, packed + 0.25, packed - 0.5))
    _assert_tensor_equal(
        vmap(roundtrip)(batch), torch.stack([roundtrip(item) for item in batch])
    )


def test_potential_layout_rejects_incompatible_components() -> None:
    """Potential packing rejects static row and component mismatches."""
    mono_layout = PotentialLayout((5,))
    mono = torch.zeros(5, dtype=torch.double)
    dipole = torch.zeros((2, 3), dtype=torch.double)
    with pytest.raises(ValueError, match="Unexpected dipole"):
        pack_potential(Potential(mono=mono, dipole=dipole), mono_layout)
    with pytest.raises(ValueError, match="Dipole potential is required"):
        pack_potential(Potential(mono=mono), PotentialLayout((5,), (2, 3)))
    with pytest.raises(ValueError, match="shape"):
        pack_potential(
            Potential(
                mono=mono, dipole=torch.zeros((3, 2), dtype=torch.double)
            ),
            PotentialLayout((5,), (2, 3)),
        )
    with pytest.raises(ValueError, match="Quadrupole potential requires"):
        PotentialLayout((5,), quadrupole_shape=(2, 6))
    with pytest.raises(ValueError, match="does not match the configured"):
        unpack_potential(torch.zeros((2, 5)), mono_layout)
    with pytest.raises(ValueError, match="Packed potential width"):
        unpack_potential(torch.zeros((1, 4)), mono_layout)


@pytest.mark.parametrize("row", [0, 1, 2], ids=["mono", "dipole", "quad"])
def test_gfn2_potential_map_uses_each_packed_row(row: int) -> None:
    """Each GFN2 potential row affects the next physical map."""
    options = {
        **_scf_options("linear", "potential"),
        "maxiter": 0,
        "fermi_etemp": 0.0,
    }
    functional = _prepare_case(GFN2_XTB, scf_options=options)
    guess, layout = _initial_potential_guess(functional)
    _assert_tensor_equal(guess, functional.x)
    baseline = potential_map(guess, functional.inputs, layout)
    perturbed = guess.clone()
    perturbed[row, 0] += 0.037
    expected = potential_map(perturbed, functional.inputs, layout)
    assert not torch.allclose(expected.mapped_x, baseline.mapped_x)
    for r_idx, shape in enumerate(layout.shapes):
        length = 1
        for size in shape:
            length *= size
        if length < perturbed.shape[-1]:
            assert torch.all(perturbed[r_idx, length:] == defaults.PADNZ)
            assert torch.all(
                expected.mapped_x[r_idx, length:] == defaults.PADNZ
            )


_POTENTIAL_CALLS: list[str] = []


class _MutatingPotentialInteraction(Interaction):
    label: str = context(default="MutatingPotentialInteraction")

    def get_monopole_atom_potential(
        self,
        cache: InteractionCache,
        qat: torch.Tensor,
        qdp: torch.Tensor | None = None,
        qqp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _POTENTIAL_CALLS.append(self.label)
        return torch.zeros_like(qat)


def test_eligibility_accepts_custom_interactions_and_rejects_non_interactions() -> (
    None
):
    """Custom Interaction subclasses are eligible for SCF while non-Interactions fail."""
    case = _prepare_case(GFN1_XTB)
    _POTENTIAL_CALLS.clear()
    custom = _MutatingPotentialInteraction()
    interactions = InteractionList(*case.interactions.components, custom)
    eligible, names = scf_interactions_eligible(interactions)
    assert eligible is True and names == ""
    validate_scf_interactions(interactions)
    assert len(_POTENTIAL_CALLS) == 0

    interaction_data = InteractionListCache()
    for key, val in case.interaction_data.items():
        interaction_data[key] = val
    interaction_data[custom.label] = custom.get_cache(
        numbers=case.system.numbers,
        positions=case.positions,
        ihelp=case.system.ihelp,
    )
    inputs = setup_scf_inputs(
        case.system.numbers,
        case.integrals,
        case.n0,
        case.occupation,
        case.nel,
        interactions,
        interaction_data,
        case.system.ihelp,
        case.system.config.scf,
    )
    scf_map(case.x, inputs)
    assert len(_POTENTIAL_CALLS) >= 1

    invalid = InteractionList()
    invalid.components.append(object())  # type: ignore[arg-type]
    eligible_bad, names_bad = scf_interactions_eligible(invalid)
    assert eligible_bad is False and "object" in names_bad
    with pytest.raises(TypeError, match="Interaction"):
        validate_scf_interactions(invalid)
    with pytest.raises(TypeError, match="Interaction"):
        setup_scf_inputs(
            case.system.numbers,
            case.integrals,
            case.n0,
            case.occupation,
            case.nel,
            invalid,
            case.interaction_data,
            case.system.ihelp,
            case.system.config.scf,
        )


def test_charged_spin_raw_map() -> None:
    case = _prepare_case(GFN1_XTB, charge=1.0, spin=1.0)
    _check_raw_map_invariants(case, case.x)


def test_explicit_field_raw_map() -> None:
    sample_positions = samples["H2O"]["positions"].to(
        device="cpu", dtype=torch.float64
    )
    field = torch.tensor([0.002, -0.001, 0.0015], dtype=torch.float64)
    case = _prepare_case(GFN1_XTB, field=field, positions=sample_positions)
    _check_raw_map_invariants(case, case.x)


def test_map_is_history_independent_and_repeated_backward_is_fresh() -> None:
    case = _prepare_case(GFN1_XTB)
    x_a = case.x.clone()
    x_b = case.x.clone()
    x_b[0, 0] += 0.02
    result_a = scf_map(x_a, case.inputs)
    _ = scf_map(x_b, case.inputs)
    result_a_again = scf_map(x_a.clone(), case.inputs)
    _assert_tensor_equal(result_a.mapped_x, result_a_again.mapped_x)
    _assert_tensor_equal(result_a.hamiltonian, result_a_again.hamiltonian)

    leaf = case.x.clone().requires_grad_(True)
    grad1 = torch.autograd.grad(
        scf_map(leaf, case.inputs).mapped_x.square().sum(), leaf
    )[0]
    grad2 = torch.autograd.grad(
        scf_map(leaf, case.inputs).mapped_x.square().sum(), leaf
    )[0]
    _assert_tensor_equal(grad1, grad2)


def test_map_position_derivatives_and_iterate_vmap() -> None:
    case = _prepare_case(GFN1_XTB)
    x = case.x.clone()

    def scalar(pos: torch.Tensor) -> torch.Tensor:
        local = _prepare_case(GFN1_XTB, positions=pos)
        return scf_map(x, local.inputs).mapped_x.square().sum()

    position = case.positions.clone().requires_grad_(True)
    grad1 = torch.autograd.grad(scalar(position), position, create_graph=True)[
        0
    ]
    grad2 = torch.autograd.grad(grad1.sum(), position)[0]
    assert torch.isfinite(grad1).all()
    assert torch.isfinite(grad2).all()

    # JVP/jacfwd characterize the unchanged transitional spectral primitive.
    # Its broadening selection is based on requires_grad, so forward- and
    # reverse-mode derivatives are not required to agree until E3.
    direction = torch.ones_like(x) / x.numel() ** 0.5
    scalar = lambda xx: scf_map(xx, case.inputs).mapped_x.sum()
    _, tangent = jvp(scalar, (x,), (direction,))
    reverse_leaf = x.clone().requires_grad_(True)
    (reverse_gradient,) = torch.autograd.grad(
        scalar(reverse_leaf), reverse_leaf
    )
    forward_jacobian = jacfwd(scalar)(x)
    assert torch.isfinite(tangent)
    assert torch.isfinite(reverse_gradient).all()
    assert torch.isfinite(forward_jacobian).all()

    iterates = torch.stack((x, x + 0.01, x - 0.015))
    mapped = vmap(lambda xx: scf_map(xx, case.inputs).mapped_x)(iterates)
    looped = torch.stack([scf_map(xx, case.inputs).mapped_x for xx in iterates])
    _assert_tensor_equal(mapped, looped)


def test_forward_eigensystem_uses_one_fixed_derivative_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward eigensystem reporting no longer selects semantics from AD mode."""
    case = _prepare_case(GFN1_XTB)
    hamiltonian = scf_map(case.x, case.inputs).hamiltonian.detach()
    direction = torch.ones_like(hamiltonian)
    original = storch.eighb
    observed: list[str | None] = []

    def record(*args, **kwargs):
        observed.append(kwargs.get("broadening_method"))
        return original(*args, **kwargs)

    monkeypatch.setattr(storch, "eighb", record)
    _transitional_diagonalize(hamiltonian, case.inputs)
    reverse_leaf = hamiltonian.clone().requires_grad_(True)
    energy, _ = _transitional_diagonalize(reverse_leaf, case.inputs)
    torch.autograd.grad(energy.sum(), reverse_leaf)
    jvp(
        lambda value: _transitional_diagonalize(value, case.inputs)[0].sum(),
        (hamiltonian,),
        (direction,),
    )
    jacfwd(lambda value: _transitional_diagonalize(value, case.inputs)[0])(
        hamiltonian
    )
    assert observed == [None, None, None, None]


def test_map_parameter_graph_reaches_param_module() -> None:
    par = ParamModule(GFN1_XTB, device="cpu", dtype=torch.float64)
    parameter = par.get("element.O.levels")
    parameter.requires_grad_(True)
    case = _prepare_case(GFN1_XTB, par=par)
    value = scf_map(case.x, case.inputs).mapped_x.square().sum()
    gradient = torch.autograd.grad(value, parameter)[0]
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


def test_core_has_no_legacy_mutation_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All raw variables run without receiving legacy containers."""
    case = _prepare_case(
        GFN2_XTB,
        field=torch.tensor([0.001, -0.0005, 0.00025], dtype=torch.float64),
        scf_options={"fermi_etemp": 300.0},
    )
    from tad_mctc.tree import Node

    inputs = case.inputs
    assert isinstance(inputs, Node)
    assert isinstance(inputs.index, IndexHelper)
    assert isinstance(inputs.interactions, tuple)
    assert {field.name for field in fields(type(inputs))}.isdisjoint(
        {"ihelp", "interaction_data"}
    )
    for entry in inputs.interactions:
        assert isinstance(entry, Node)
        assert isinstance(entry.component, Node)

    def reject_legacy_owner(value: object) -> None:
        if isinstance(
            value,
            (
                InteractionList,
                InteractionListCache,
            ),
        ):
            raise AssertionError(
                f"Legacy mutable owner retained in core input: {type(value)}"
            )
        if is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                reject_legacy_owner(getattr(value, field.name))
        elif isinstance(value, tuple):
            for item in value:
                reject_legacy_owner(item)

    reject_legacy_owner(inputs)

    initial = evaluate_hamiltonian(inputs.integrals.hcore, inputs).charges
    charge_first = scf_map(case.x, inputs)
    charge_again = scf_map(case.x, inputs)
    _assert_tensor_equal(charge_first.mapped_x, charge_again.mapped_x)

    potential_x, layout = potential_initial_guess(initial, inputs)
    potential_first = potential_map(potential_x, inputs, layout)
    potential_again = potential_map(potential_x, inputs, layout)
    _assert_tensor_equal(potential_first.mapped_x, potential_again.mapped_x)

    fock_x = fock_initial_guess(initial, inputs)
    fock_first = fock_map(fock_x, inputs)
    fock_again = fock_map(fock_x, inputs)
    _assert_tensor_equal(fock_first.mapped_x, fock_again.mapped_x)

    assert charge_first.fermi_status is not None
    assert potential_first.fermi_status is not None
    assert fock_first.fermi_status is not None
    solved = solve_scf_problem(
        case.x,
        SCFProblem(inputs, SCFVariable.CHARGE),
        SCFSolverSettings(
            maxiter=1,
            mix_guess=True,
            damp=0.4,
            x_atol=1.0e-8,
            x_atol_max=1.0e-8,
        ),
        LinearConverger(),
    )
    assert torch.isfinite(solved.energy).all()


def test_b6a_functional_interaction_boundary_is_history_independent() -> None:
    """All seven interactions together exercise the functional-map boundary."""
    case = _prepare_case(GFN2_XTB)
    numbers = case.system.numbers
    d3_case = _prepare_case(GFN1_XTB)
    d3_component = next(
        item
        for item in d3_case.system.classicals.components
        if type(item) is DispersionD3
    )
    model = Model(
        par=case.par,
        config=case.system.config,
        classical=(d3_component,),
        interaction=(
            GeneralizedBorn.create(
                numbers, 78.9, device="cpu", dtype=torch.float64
            ),
        ),
        auto_int_level=False,
    )

    def make_system():
        return model.setup(numbers)

    system = make_system()
    expected_types = {
        ES2,
        ES3,
        AES2,
        DispersionD4SC,
        GeneralizedBorn,
        ElectricField,
        ElectricFieldGrad,
    }
    call_fields = (
        ElectricField(field=torch.zeros(3, dtype=torch.float64)),
        ElectricFieldGrad(field_grad=torch.zeros((3, 3), dtype=torch.float64)),
    )
    interactions = InteractionList(
        *system.interactions.components, *call_fields
    )
    assert {type(item) for item in interactions.components} == expected_types
    assert scf_interactions_eligible(interactions) == (True, "")

    def persistent_snapshot(current_system):
        return _snapshot_tree(
            (
                current_system.ihelp,
                current_system.interactions,
                current_system.classicals,
                current_system.term(ES2).setup,
                current_system.term(ES3).setup,
                current_system.term(AES2).setup,
                current_system.term(DispersionD4SC).setup,
                current_system.term(GeneralizedBorn).setup,
                current_system.integral_setup,
                current_system.h0_setup,
                current_system.classical_terms,
                current_system.interaction_terms,
            )
        )

    before = persistent_snapshot(system)

    def evaluate(current_system, positions, field, field_grad):
        positions = positions.clone().requires_grad_(True)
        field = field.clone().requires_grad_(True)
        field_grad = field_grad.clone().requires_grad_(True)
        local_interactions = InteractionList(
            *current_system.interactions.components,
            ElectricField(field=field),
            ElectricFieldGrad(field_grad=field_grad),
        )
        integrals, _ = build_integral_matrices(
            current_system.integral_setup,
            current_system.h0_setup,
            current_system.ihelp,
            positions,
            case.charge,
        )
        data = _interaction_cache(current_system, positions, local_interactions)
        assert any(
            type(item) is DispersionD3
            for item in current_system.classicals.components
        )
        assert set(data) == {
            "ES2",
            "ES3",
            "AES2",
            "DispersionD4SC",
            "GeneralizedBorn",
            "ElectricField",
            "ElectricFieldGrad",
        }
        assert "Dispersion" not in data
        assert "DispersionD3" not in data
        inputs = setup_scf_inputs(
            numbers,
            integrals,
            case.n0,
            case.occupation,
            case.nel,
            local_interactions,
            data,
            current_system.ihelp,
            current_system.config.scf,
        )
        assert {
            type(item.component) for item in inputs.interactions
        } == expected_types
        assert not hasattr(inputs, "classicals")
        mapped = scf_map(case.x, inputs)
        value = (
            mapped.mapped_x.square().sum() + mapped.hamiltonian.square().sum()
        )
        gradients = torch.autograd.grad(value, (positions, field, field_grad))
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        return value, gradients, data

    positions_a = case.positions
    positions_b = positions_a.clone()
    positions_b[1, 2] += 0.07
    field_a = torch.tensor([0.001, -0.0005, 0.00025], dtype=torch.float64)
    field_b = field_a + torch.tensor([0.0003, 0.0002, -0.0001])
    field_grad_a = torch.full((3, 3), 0.0001, dtype=torch.float64)
    field_grad_b = field_grad_a * 1.5

    value_a, grad_a, data_a = evaluate(
        system, positions_a, field_a, field_grad_a
    )
    value_b, _, data_b = evaluate(system, positions_b, field_b, field_grad_b)
    value_a_again, grad_a_again, data_a_again = evaluate(
        system, positions_a, field_a, field_grad_a
    )
    fresh_system = make_system()
    value_a_fresh, grad_a_fresh, data_a_fresh = evaluate(
        fresh_system, positions_a, field_a, field_grad_a
    )

    torch.testing.assert_close(value_a_again, value_a, rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(value_a_fresh, value_a, rtol=2e-10, atol=2e-12)
    for actual, expected, fresh in zip(grad_a_again, grad_a, grad_a_fresh):
        torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-10)
        torch.testing.assert_close(actual, fresh, rtol=2e-8, atol=2e-10)

    assert data_a is not data_a_again
    assert data_a is not data_a_fresh
    for label in data_a:
        assert data_a[label] is not data_a_again[label]
        leaves_a = _tensor_leaves(data_a[label])
        leaves_b = _tensor_leaves(data_b[label])
        leaves_a_again = _tensor_leaves(data_a_again[label])
        leaves_a_fresh = _tensor_leaves(data_a_fresh[label])
        assert leaves_a
        assert len(leaves_a) == len(leaves_b) == len(leaves_a_again)
        for first, repeated in zip(leaves_a, leaves_a_again):
            _assert_tensor_equal(first, repeated)
        assert len(leaves_a) == len(leaves_a_fresh)
        if label == "ES3":
            for first, changed in zip(leaves_a, leaves_b):
                _assert_tensor_equal(first, changed)
        else:
            assert any(
                not torch.equal(first, changed)
                for first, changed in zip(leaves_a, leaves_b)
            ), f"{label} call data did not respond to changed geometry/input"

    _assert_snapshot_equal(persistent_snapshot(system), before)


def test_interaction_aggregates_match_legacy() -> None:
    """Pure interaction dispatch preserves legacy potential and energy."""
    case = _prepare_case(GFN2_XTB)
    numbers = case.system.numbers
    d3_case = _prepare_case(GFN1_XTB)
    d3_component = next(
        item
        for item in d3_case.system.classicals.components
        if type(item) is DispersionD3
    )
    model = Model(
        par=case.par,
        config=case.system.config,
        classical=(d3_component,),
        interaction=(
            GeneralizedBorn.create(
                numbers, 78.9, device="cpu", dtype=torch.float64
            ),
        ),
        auto_int_level=False,
    )
    system = model.setup(numbers)
    field = ElectricField(
        field=torch.tensor([0.001, -0.0005, 0.00025], dtype=torch.float64)
    )
    field_grad = ElectricFieldGrad(
        field_grad=torch.full((3, 3), 0.0001, dtype=torch.float64)
    )
    all_interactions = InteractionList(
        *system.interactions.components, field, field_grad
    )
    integrals, _ = build_integral_matrices(
        system.integral_setup,
        system.h0_setup,
        system.ihelp,
        case.positions,
        case.charge,
    )
    nat = numbers.numel()
    nmo = case.n0.numel()
    core_charges = Charges(
        mono=torch.linspace(-0.17, 0.23, nmo, dtype=torch.float64),
        dipole=torch.linspace(
            -0.08, 0.11, nat * 3, dtype=torch.float64
        ).reshape(nat, 3),
        quad=torch.linspace(-0.05, 0.07, nat * 6, dtype=torch.float64).reshape(
            nat, 6
        ),
    )
    legacy_charges = Charges(
        mono=core_charges.mono,
        dipole=core_charges.dipole,
        quad=core_charges.quad,
    )

    def compare(interactions: InteractionList) -> None:
        data = _interaction_cache(system, case.positions, interactions)
        inputs = setup_scf_inputs(
            numbers,
            integrals,
            case.n0,
            case.occupation,
            case.nel,
            interactions,
            data,
            system.ihelp,
            system.config.scf,
        )
        old_potential = interactions.get_potential(
            data, legacy_charges, system.ihelp
        )
        new_potential = potential_from_charges(core_charges, inputs)
        for name in ("mono", "dipole", "quad"):
            old = getattr(old_potential, name)
            new = getattr(new_potential, name)
            assert (old is None) == (new is None), name
            if old is not None:
                assert new is not None
                torch.testing.assert_close(new, old, rtol=2e-12, atol=2e-13)

        old_energy = interactions.get_energy(legacy_charges, data, system.ihelp)
        new_energy = interaction_energy_from_charges(core_charges, inputs)
        torch.testing.assert_close(
            new_energy, old_energy, rtol=2e-12, atol=2e-13
        )

    # The singleton rows make each migrated formula independently visible;
    # the aggregate row also protects composition and optional multipoles.
    for interaction in all_interactions.components:
        compare(InteractionList(interaction))
    compare(all_interactions)


def test_map_inputs_are_not_mutated_and_values_are_frozen() -> None:
    """Evaluating scf_map leaves all input tensor leaves untouched and frozen."""
    case = _prepare_case(GFN2_XTB)
    assert case.inputs is not None
    inputs_before = _snapshot_tree(case.inputs)
    interaction_data_before = _snapshot_tree(case.interaction_data)
    integrals_before = _snapshot_tree(case.integrals)
    x_before = case.x.clone()

    out = scf_map(case.x, case.inputs)

    _assert_tensor_equal(case.x, x_before)
    _assert_snapshot_equal(_snapshot_tree(case.inputs), inputs_before)
    _assert_snapshot_equal(
        _snapshot_tree(case.interaction_data), interaction_data_before
    )
    _assert_snapshot_equal(_snapshot_tree(case.integrals), integrals_before)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.inputs.n0 = case.inputs.n0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        out.mapped_x = out.mapped_x  # type: ignore[misc]
