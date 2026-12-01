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
"""Differential controls for public packed batches against serial Systems."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from os import environ
from pathlib import Path

import pytest
import torch
from tad_mctc.tree import child, context

from dxtb import (
    GFN1_XTB,
    GFN2_XTB,
    Calculator,
    OutputHandler,
    ParamModule,
    labels,
    scf,
)
from dxtb._src.calculators.batch import pad_atom_axes
from dxtb._src.calculators.model import Model
from dxtb._src.components.classicals import DispersionD3
from dxtb.config import Config

DTYPE = torch.float64
DEVICE = torch.device("cpu")

_SETTINGS = {
    "int_driver": labels.INTDRIVER_PYTORCH,
    "int_level": labels.INTLEVEL_QUADRUPOLE,
    "differentiation": "unrolled",
    "mixer": "linear",
    "maxiter": 12,
    "damp": 0.3,
    "fermi_etemp": 0.0,
}


def _geometry(numbers: tuple[int, ...], variant: int = 0) -> torch.Tensor:
    """Return stable float64 fixtures for the public and private paths."""
    coordinates = {
        (1, 1): [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.42]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.68]],
        ],
        (1, 1, 1): [
            [[0.0, 0.0, 0.0], [0.0, 1.4, 1.0], [0.0, -1.4, 1.0]],
        ],
        (8, 1, 1): [
            [[0.0, 0.0, 0.0], [0.82, 0.0, 0.61], [-0.82, 0.0, 0.61]],
        ],
        (6, 1, 1, 1, 1): [
            [
                [0.0, 0.0, 0.0],
                [0.629, 0.629, 0.629],
                [0.629, -0.629, -0.629],
                [-0.629, 0.629, -0.629],
                [-0.629, -0.629, 0.629],
            ],
        ],
    }
    return torch.tensor(coordinates[numbers][variant], dtype=DTYPE)


def _gfn2_fock_anderson() -> dict[str, object]:
    """Build the Fock Anderson options supported by packed GFN2."""
    return {"mixer": "anderson", "variable": scf.SCFVariable.FOCK}


def _pad_public_inputs(
    compositions: Sequence[tuple[int, ...]],
    source_positions: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    max_atoms = max(map(len, compositions))
    numbers = torch.zeros((len(compositions), max_atoms), dtype=torch.int64)
    for lane, composition in enumerate(compositions):
        numbers[lane, : len(composition)] = torch.tensor(
            composition, dtype=torch.int64
        )
    positions = pad_atom_axes(source_positions, max_atoms, (0,))
    return numbers, positions


def _serial_references(
    method: int,
    compositions: Sequence[tuple[int, ...]],
    positions: Sequence[torch.Tensor],
    charges: Sequence[float],
    spins: Sequence[float],
    *,
    field: torch.Tensor | None = None,
    field_grad: torch.Tensor | None = None,
    settings: dict | None = None,
):
    """Build independent Systems and their serial single-System Results."""
    param = ParamModule(
        GFN1_XTB if method == labels.GFN1_XTB else GFN2_XTB,
        device=DEVICE,
        dtype=DTYPE,
    )
    config = Config.create(method=method, **(_SETTINGS | (settings or {})))
    model = Model(par=param, config=config, auto_int_level=False)
    systems = tuple(
        model.setup(torch.tensor(composition, dtype=torch.int64))
        for composition in compositions
    )
    serial = tuple(
        system.singlepoint(
            position,
            torch.tensor(charge, dtype=DTYPE),
            torch.tensor(spin, dtype=DTYPE),
            field=field,
            field_grad=field_grad,
        )
        for system, position, charge, spin in zip(
            systems, positions, charges, spins
        )
    )
    return param, systems, serial


def _assert_vector_row(
    public: torch.Tensor | None,
    private: torch.Tensor | None,
    lane: int,
    extent: int,
) -> None:
    if private is None:
        assert public is None
        return
    assert public is not None
    torch.testing.assert_close(
        public.select(0, lane)[..., :extent], private, atol=2.0e-9, rtol=2.0e-9
    )


def _assert_matrix_row(
    public: torch.Tensor | None,
    private: torch.Tensor | None,
    lane: int,
    extent: int,
) -> None:
    if private is None:
        assert public is None
        return
    assert public is not None
    row = public.select(0, lane)
    torch.testing.assert_close(
        row[..., :extent, :extent], private, atol=2.0e-9, rtol=2.0e-9
    )


def _assert_packed_serial_parity(
    public, serial, systems, compositions: Sequence[tuple[int, ...]]
) -> None:
    count = len(compositions)
    max_atoms = max(map(len, compositions))
    assert public.energy.shape == (count, max_atoms)
    assert public.scf.shape == (count, max_atoms)
    assert tuple(name for name, _ in public.classical) == tuple(
        name for name, _ in serial[0].classical
    )
    # Per-Lane SCF metadata of the batched Result.
    assert public.iterations.shape == (count,)
    for lane, physical in enumerate(serial):
        assert int(public.iterations[lane]) == int(physical.iterations)
        if physical.converged is not None:
            assert public.converged is not None
            assert bool(public.converged[lane]) == bool(physical.converged)
    for lane, (physical, system, composition) in enumerate(
        zip(serial, systems, compositions)
    ):
        atoms = len(composition)
        orbitals = system.ihelp.nao
        _assert_vector_row(public.energy, physical.energy, lane, atoms)
        _assert_vector_row(public.scf, physical.scf, lane, atoms)
        _assert_vector_row(public.fenergy, physical.fenergy, lane, atoms)
        if atoms < max_atoms:
            assert torch.count_nonzero(public.energy[lane, atoms:]) == 0
            assert torch.count_nonzero(public.scf[lane, atoms:]) == 0
            for _, values in public.classical:
                assert torch.count_nonzero(values[lane, atoms:]) == 0
        assert torch.isfinite(public.iterations[lane])
        assert public.iterations[lane] >= 0
        for name, private_value in physical.classical:
            public_value = dict(public.classical)[name]
            _assert_vector_row(public_value, private_value, lane, atoms)
        for field_name in ("density", "hamiltonian", "overlap", "hcore"):
            _assert_matrix_row(
                getattr(public, field_name),
                getattr(physical, field_name),
                lane,
                orbitals,
            )
        for field_name in (
            "dipole_integrals",
            "quadrupole_integrals",
        ):
            _assert_matrix_row(
                getattr(public, field_name),
                getattr(physical, field_name),
                lane,
                orbitals,
            )
        for field_name in ("emo", "occupation"):
            _assert_vector_row(
                getattr(public, field_name),
                getattr(physical, field_name),
                lane,
                orbitals,
            )
        assert public.charges is not None and physical.charges is not None
        _assert_vector_row(
            public.charges.mono, physical.charges.mono, lane, orbitals
        )
        assert public.potential is not None and physical.potential is not None
        _assert_vector_row(
            public.potential.mono, physical.potential.mono, lane, orbitals
        )
        torch.testing.assert_close(
            torch.as_tensor(public.energy[lane, :atoms].sum()),
            physical.energy.sum(),
            atol=2.0e-9,
            rtol=2.0e-9,
        )


@pytest.mark.parametrize(
    "compositions",
    [
        ((1, 1), (1, 1, 1)),
        ((8, 1, 1), (6, 1, 1, 1, 1)),
    ],
    ids=["h2-h3plus", "water-ch4"],
)
def test_public_gfn1_mode1_matches_serial_and_serial_references(
    compositions: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    """Compare packed mode 1 with independent serial and mapped Results."""
    source_positions = tuple(_geometry(numbers) for numbers in compositions)
    charges = (0.0, 1.0) if compositions[1] == (1, 1, 1) else (0.0, 0.0)
    spins = (0.0, 0.0) if charges[1] == 1.0 else (0.0, 0.0)
    param, systems, serial = _serial_references(
        labels.GFN1_XTB,
        compositions,
        source_positions,
        charges,
        spins,
    )
    public_numbers, public_positions = _pad_public_inputs(
        compositions, source_positions
    )
    opts = dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0)
    calculator = Calculator(
        public_numbers,
        param,
        opts=opts,
        batch_mode=1,
        dtype=DTYPE,
        auto_int_level=False,
    )
    public = calculator.singlepoint(
        public_positions,
        torch.tensor(charges, dtype=DTYPE),
        torch.tensor(spins, dtype=DTYPE),
    )
    _assert_packed_serial_parity(public, serial, systems, compositions)

    batch_charge = torch.tensor(charges, dtype=DTYPE)
    batch_spin = torch.tensor(spins, dtype=DTYPE)
    energy = calculator.energy(public_positions, batch_charge, batch_spin)
    energy_keepdim = calculator.energy(
        public_positions, batch_charge, batch_spin, keepdim=True
    )
    assert energy.shape == (2,)
    assert energy_keepdim.shape == (2, 1)
    torch.testing.assert_close(energy, public.energy.sum(dim=-1))
    torch.testing.assert_close(energy_keepdim[:, 0], energy)


def test_public_gfn1_mode2_matches_serial_and_serial_references() -> None:
    """Compare same-composition packed conformers and force derivatives."""
    compositions = ((1, 1), (1, 1))
    source_positions = (
        _geometry((1, 1), 0).requires_grad_(),
        _geometry((1, 1), 1).requires_grad_(),
    )
    charges = (0.0, 0.0)
    spins = (0.0, 0.0)
    param, systems, serial = _serial_references(
        labels.GFN1_XTB,
        compositions,
        source_positions,
        charges,
        spins,
    )
    public_numbers, public_positions = _pad_public_inputs(
        compositions, source_positions
    )
    public_positions.requires_grad_()
    opts = dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0)
    calculator = Calculator(
        public_numbers,
        param,
        opts=opts,
        batch_mode=2,
        dtype=DTYPE,
        auto_int_level=False,
    )
    public = calculator.singlepoint(
        public_positions,
        torch.tensor(charges, dtype=DTYPE),
        torch.tensor(spins, dtype=DTYPE),
    )
    _assert_packed_serial_parity(public, serial, systems, compositions)
    public_total = public.energy.sum(dim=-1)
    (public_gradient,) = torch.autograd.grad(
        public_total.sum(), public_positions
    )
    mapped_gradients = torch.autograd.grad(
        torch.stack(tuple(result.energy.sum() for result in serial)).sum(),
        tuple(source_positions),
    )
    torch.testing.assert_close(
        public_gradient,
        torch.stack(mapped_gradients),
        atol=2.0e-8,
        rtol=2.0e-8,
    )
    assert torch.count_nonzero(public_gradient) > 0


def test_public_gfn2_packed_fock_matches_serial() -> None:
    """The legacy GFN2 Fock policy preserves physical packed values."""
    compositions = ((1, 1), (8, 1, 1))
    source_positions = tuple(_geometry(numbers) for numbers in compositions)
    settings = _SETTINGS | _gfn2_fock_anderson()
    param, systems, serial = _serial_references(
        labels.GFN2_XTB,
        compositions,
        source_positions,
        (0.0, 0.0),
        (0.0, 0.0),
        settings=settings,
    )
    public_numbers, public_positions = _pad_public_inputs(
        compositions, source_positions
    )
    opts = dict(
        settings,
        method=labels.GFN2_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        verbosity=0,
    )
    calculator = Calculator(
        public_numbers,
        param,
        opts=opts,
        batch_mode=1,
        dtype=DTYPE,
        auto_int_level=False,
    )
    OutputHandler.clear_warnings()
    public = calculator.singlepoint(
        public_positions,
        torch.zeros(2, dtype=DTYPE),
        torch.zeros(2, dtype=DTYPE),
    )
    _assert_packed_serial_parity(public, serial, systems, compositions)
    assert not any(
        "Changing to Fock matrix automatically" in message
        for message, _ in OutputHandler.warnings
    )


def test_public_shared_fields_match_serial_mode2() -> None:
    """Shared field perturbations preserve values and response gradients."""
    compositions = ((1, 1), (1, 1))
    source_positions = (_geometry((1, 1), 0), _geometry((1, 1), 1))
    field = torch.tensor(
        [0.004, -0.003, 0.002], dtype=DTYPE, requires_grad=True
    )
    field_grad = (torch.eye(3, dtype=DTYPE) * 0.001).requires_grad_()
    charges = (0.0, 0.0)
    spins = (0.0, 0.0)
    settings = _SETTINGS | {"maxiter": 100, "convergence": "tight"}
    param, systems, serial = _serial_references(
        labels.GFN1_XTB,
        compositions,
        source_positions,
        charges,
        spins,
        field=field,
        field_grad=field_grad,
        settings=settings,
    )
    numbers, positions = _pad_public_inputs(compositions, source_positions)
    opts = dict(settings, method=labels.GFN1_XTB, verbosity=0)
    calculator = Calculator(
        numbers,
        param,
        opts=opts,
        batch_mode=2,
        dtype=DTYPE,
        auto_int_level=False,
    )
    public = calculator.singlepoint(
        positions,
        torch.tensor(charges, dtype=DTYPE),
        torch.tensor(spins, dtype=DTYPE),
        field=field,
        field_grad=field_grad,
    )
    _assert_packed_serial_parity(public, serial, systems, compositions)
    public_field_grad = torch.autograd.grad(
        public.energy.sum(), (field, field_grad), retain_graph=True
    )
    mapped_field_grad = torch.autograd.grad(
        torch.stack(tuple(result.energy.sum() for result in serial)).sum(),
        (field, field_grad),
        retain_graph=True,
    )
    for actual, reference in zip(public_field_grad, mapped_field_grad):
        torch.testing.assert_close(actual, reference, atol=2.0e-8, rtol=2.0e-8)
        assert torch.count_nonzero(actual) > 0


@pytest.mark.parametrize(
    "variable",
    [scf.SCFVariable.CHARGE, scf.SCFVariable.POTENTIAL],
    ids=["charge", "potential"],
)
def test_packed_gfn2_supports_nonfock_strategy_without_substitution(
    variable: scf.SCFVariable,
) -> None:
    """Calculator batch_mode=1 and batch_mode=2 support non-Fock GFN2 without substitution."""
    from dxtb._src.calculators.batch import _is_vmap_eligible

    config = Config.create(
        method=labels.GFN2_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        differentiation="unrolled",
        mixer="anderson",
        variable=variable,
        maxiter=12,
        fermi_etemp=0.0,
    )
    param = ParamModule(GFN2_XTB, device=DEVICE, dtype=DTYPE)
    model = Model(par=param, config=config, auto_int_level=False)
    sys_h2 = model.setup(torch.tensor([1, 1], dtype=torch.int64))
    sys_h2o = model.setup(torch.tensor([8, 1, 1], dtype=torch.int64))
    assert _is_vmap_eligible(sys_h2)
    assert _is_vmap_eligible(sys_h2o)
    assert sys_h2.config.scf.variable is variable

    pos_h2 = _geometry((1, 1), 0)
    pos_h2o = _geometry((8, 1, 1), 0)
    padded_nums, padded_pos = _pad_public_inputs(
        ((1, 1), (8, 1, 1)), (pos_h2, pos_h2o)
    )
    OutputHandler.clear_warnings()
    packed = Calculator(
        padded_nums,
        param,
        opts=config,
        batch_mode=1,
        dtype=DTYPE,
        auto_int_level=False,
    ).singlepoint(padded_pos)
    assert not any(
        "Fock" in msg or "fock" in msg for msg, _ in OutputHandler.warnings
    )
    ref_h2 = sys_h2.singlepoint(pos_h2)
    ref_h2o = sys_h2o.singlepoint(pos_h2o)
    torch.testing.assert_close(
        packed.energy[0, :2], ref_h2.energy, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        packed.energy[1, :3], ref_h2o.energy, atol=1e-12, rtol=1e-12
    )

    numbers = torch.tensor([[1, 1], [1, 1]], dtype=torch.int64)
    positions = torch.stack((pos_h2, _geometry((1, 1), 1)))
    calculator = Calculator(
        numbers,
        param,
        opts=config,
        batch_mode=2,
        dtype=DTYPE,
        auto_int_level=False,
    )
    OutputHandler.clear_warnings()
    res_calc = calculator.singlepoint(positions)
    assert not OutputHandler.warnings
    torch.testing.assert_close(
        res_calc.energy[0], ref_h2.energy, atol=1e-12, rtol=1e-12
    )


def test_public_packed_gfn2_fock_route_has_no_nonfock_warning() -> None:
    """The supported packed GFN2 Fock configuration has no switch warning."""
    numbers = torch.tensor([[1, 1], [1, 1]], dtype=torch.int64)
    positions = torch.stack((_geometry((1, 1), 0), _geometry((1, 1), 1)))
    calculator = Calculator(
        numbers,
        GFN2_XTB,
        opts={
            "method": labels.GFN2_XTB,
            "int_driver": labels.INTDRIVER_LIBCINT,
            "int_level": labels.INTLEVEL_QUADRUPOLE,
            "differentiation": "unrolled",
            **_gfn2_fock_anderson(),
            "maxiter": 2,
            "verbosity": 0,
        },
        batch_mode=2,
        dtype=DTYPE,
    )
    OutputHandler.clear_warnings()
    result = calculator.singlepoint(positions)
    assert result.energy.shape == (2, 2)
    assert not any(
        "Changing to Fock matrix automatically" in message
        for message, _ in OutputHandler.warnings
    )


def test_missing_libcint_dependency_is_not_replaced_by_pytorch() -> None:
    """An unavailable explicit libcint request propagates its import error."""
    script = r"""
import builtins
original_import = builtins.__import__
def without_tad_libcint(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "tad_libcint" or name.startswith("tad_libcint."):
        raise ModuleNotFoundError("No module named 'tad_libcint'", name="tad_libcint")
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = without_tad_libcint
import torch
from dxtb import Calculator, GFN1_XTB, OutputHandler, labels
from dxtb.config import Config
try:
    Calculator(
        torch.tensor([1, 1], dtype=torch.int64),
        GFN1_XTB,
        opts={
            "method": labels.GFN1_XTB,
            "int_driver": "libcint",
            "int_level": labels.INTLEVEL_QUADRUPOLE,
            "mixer": "linear",
            "maxiter": 2,
            "verbosity": 0,
        },
        dtype=torch.float64,
    )
except ValueError as exc:
    assert "interface is not installed" in str(exc)
else:
    raise AssertionError("explicit libcint request was not rejected")
OutputHandler.clear_warnings()
default_config = Config.create(
    method=labels.GFN1_XTB,
    int_driver=labels.INTDRIVER_LIBCINT,
)
assert default_config.ints.driver == labels.INTDRIVER_PYTORCH
assert any("Falling back to the PyTorch driver" in message for message, _ in OutputHandler.warnings)
print("EXPLICIT_REJECT_AND_DEFAULT_WARNED_FALLBACK")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={
            **environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        },
    )
    assert completed.returncode == 0, completed.stderr
    assert "EXPLICIT_REJECT_AND_DEFAULT_WARNED_FALLBACK" in completed.stdout


@pytest.mark.parametrize("method", [labels.GFN1_XTB, labels.GFN2_XTB])
def test_pack_lane_results_and_batched_calculator_parity(
    method: int,
) -> None:
    """Batched Calculator and pack_lane_results match serial single-System Results."""
    from dxtb._src.calculators.batch import pack_lane_results

    compositions = ((1, 1), (8, 1, 1), (6, 1, 1, 1, 1))
    source_positions = tuple(
        _geometry(comp, 0).clone().requires_grad_(True) for comp in compositions
    )
    charges = (0.0, 0.0, 0.0)
    spins = (0.0, 0.0, 0.0)
    field = torch.tensor(
        [0.0015, -0.001, 0.002], dtype=DTYPE, requires_grad=True
    )
    field_grad = torch.tensor(
        [
            [0.0005, 0.0002, -0.0001],
            [0.0002, -0.0003, 0.0001],
            [-0.0001, 0.0001, -0.0002],
        ],
        dtype=DTYPE,
        requires_grad=True,
    )
    extra_settings: dict[str, object] = {"maxiter": 100, "convergence": "tight"}
    if method == labels.GFN2_XTB:
        extra_settings.update(_gfn2_fock_anderson())
    param, systems, serial = _serial_references(
        method,
        compositions,
        source_positions,
        charges,
        spins,
        field=field,
        field_grad=field_grad,
        settings=extra_settings,
    )
    numbers, padded_positions = _pad_public_inputs(
        compositions, source_positions
    )
    opts = dict(_SETTINGS, **extra_settings, method=method, verbosity=0)
    calculator = Calculator(
        numbers,
        param,
        opts=opts,
        batch_mode=1,
        dtype=DTYPE,
        auto_int_level=False,
    )
    public = calculator.singlepoint(
        padded_positions,
        torch.tensor(charges, dtype=DTYPE),
        torch.tensor(spins, dtype=DTYPE),
        field=field,
        field_grad=field_grad,
    )
    _assert_packed_serial_parity(public, serial, systems, compositions)
    assert public.iterations.shape == (3,)
    assert public.converged is not None and public.converged.shape == (3,)
    assert public.residual is not None and public.residual.shape[0] == 3
    assert public.multipoles is not None

    repacked_serial = pack_lane_results(serial)
    torch.testing.assert_close(
        public.energy, repacked_serial.energy, atol=2.0e-9, rtol=2.0e-9
    )

    for lane_idx in range(len(compositions)):
        grads = torch.autograd.grad(
            public.energy[lane_idx].sum(),
            source_positions,
            retain_graph=True,
        )
        for other_idx, g in enumerate(grads):
            if other_idx == lane_idx:
                ref_g = torch.autograd.grad(
                    serial[lane_idx].energy.sum(),
                    source_positions[lane_idx],
                    retain_graph=True,
                )[0]
                torch.testing.assert_close(g, ref_g, atol=1.0e-10, rtol=1.0e-10)
            else:
                assert float(g.abs().max()) == 0.0

    serial_fg = torch.autograd.grad(
        sum(r.energy.sum() for r in serial),
        (field, field_grad),
        retain_graph=True,
    )
    public_fg = torch.autograd.grad(
        public.energy.sum(), (field, field_grad), retain_graph=True
    )
    for actual, expected in zip(public_fg, serial_fg):
        torch.testing.assert_close(actual, expected, atol=2.0e-8, rtol=2.0e-8)


def test_gfn2_default_potential_and_open_shell_calculator_routes() -> None:
    """Default GFN2 Anderson/Potential and open-shell OH run cleanly via Calculator."""
    param_gfn1 = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    param_gfn2 = ParamModule(GFN2_XTB, device=DEVICE, dtype=DTYPE)

    OutputHandler.clear_warnings()
    calc_gfn2 = Calculator(
        torch.tensor([[1, 1], [1, 1]], dtype=torch.int64),
        param_gfn2,
        opts=dict(
            _SETTINGS, method=labels.GFN2_XTB, mixer="anderson", verbosity=0
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    assert calc_gfn2.opts.scf.variable is scf.SCFVariable.POTENTIAL
    assert calc_gfn2.plan.groups[0].use_vmap
    pos_h2 = _geometry((1, 1), 0)
    res_gfn2 = calc_gfn2.singlepoint(torch.stack((pos_h2, pos_h2)))
    assert not OutputHandler.warnings
    torch.testing.assert_close(
        res_gfn2.energy[0],
        calc_gfn2.plan.groups[0].system.singlepoint(pos_h2).energy,
        atol=1e-12,
        rtol=1e-12,
    )

    oh_pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.83]], dtype=DTYPE)
    calc_oh = Calculator(
        torch.tensor([[8, 1], [1, 1]], dtype=torch.int64),
        param_gfn1,
        opts=dict(
            _SETTINGS, method=labels.GFN1_XTB, fermi_etemp=300.0, verbosity=0
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    res_oh = calc_oh.singlepoint(torch.stack((oh_pos, pos_h2)))
    ref_oh = calc_oh.plan.lane_systems[0].singlepoint(oh_pos)
    torch.testing.assert_close(
        res_oh.energy[0], ref_oh.energy, atol=1.0e-12, rtol=1.0e-12
    )
    assert res_oh.occupation is not None and res_oh.occupation.shape[:2] == (
        2,
        2,
    )


def test_packed_classical_multiplicity_and_gradients() -> None:
    """Multiple distinct classical terms preserve order and individual gradients in Calculator batches."""
    from torch.utils import _pytree as pytree

    from dxtb._src.components.classicals.base import Classical
    from dxtb._src.components.classicals.dispersion import new_dispersion

    param = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    numbers_h2 = torch.tensor([1, 1], dtype=torch.int64)
    padded_nums = torch.tensor([[1, 1, 0], [8, 1, 1]], dtype=torch.int64)

    s8_a = torch.tensor(0.15, dtype=DTYPE, requires_grad=True)
    s8_b = torch.tensor(0.35, dtype=DTYPE, requires_grad=True)
    d3_a = new_dispersion(numbers_h2, param, device=DEVICE, dtype=DTYPE)
    d3_b = new_dispersion(numbers_h2, param, device=DEVICE, dtype=DTYPE)
    assert d3_a is not None and d3_b is not None
    d3_a = d3_a.replace(param={**d3_a.param, "s8": s8_a}, label="D3:first")
    d3_b = d3_b.replace(param={**d3_b.param, "s8": s8_b}, label="D3:second")

    calc = Calculator(
        padded_nums,
        param,
        classical=(d3_a, d3_b),
        opts=dict(
            _SETTINGS, method=labels.GFN1_XTB, exclude=["disp"], verbosity=0
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    for sys in calc.plan.lane_systems:
        assert len(sys.terms(DispersionD3)) == 2

    pos_h2 = _geometry((1, 1), 0).clone().requires_grad_(True)
    pos_h2o = _geometry((8, 1, 1), 0).clone().requires_grad_(True)
    pos_pad = pad_atom_axes((pos_h2, pos_h2o), 3, (0,))
    packed = calc.singlepoint(pos_pad)
    serial_h2 = calc.plan.lane_systems[0].singlepoint(pos_h2)
    serial_h2o = calc.plan.lane_systems[1].singlepoint(pos_h2o)

    d3_slots = [
        val for label, val in packed.classical if label.startswith("D3:")
    ]
    serial_h2_d3 = [
        val for label, val in serial_h2.classical if label.startswith("D3:")
    ]
    serial_h2o_d3 = [
        val for label, val in serial_h2o.classical if label.startswith("D3:")
    ]
    assert len(d3_slots) == 2
    torch.testing.assert_close(
        d3_slots[0][0, :2], serial_h2_d3[0], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        d3_slots[1][0, :2], serial_h2_d3[1], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        d3_slots[0][1, :3], serial_h2o_d3[0], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        d3_slots[1][1, :3], serial_h2o_d3[1], atol=1e-12, rtol=1e-12
    )

    g_a = torch.autograd.grad(
        d3_slots[0][0, :2].sum(),
        (pos_h2, s8_a, s8_b),
        retain_graph=True,
        allow_unused=True,
    )
    g_b = torch.autograd.grad(
        d3_slots[1][0, :2].sum(),
        (pos_h2, s8_a, s8_b),
        retain_graph=True,
        allow_unused=True,
    )
    assert g_a[1] is not None and float(g_a[1].abs()) > 0.0 and g_a[2] is None
    assert g_b[1] is None and g_b[2] is not None and float(g_b[2].abs()) > 0.0

    energies_summary = packed.get_energies()
    expected_ctotal = float(
        sum(val.sum().item() for _, val in packed.classical)
    )
    assert abs(energies_summary["Classical"]["value"] - expected_ctotal) < 1e-12
    assert "D3:first" in energies_summary["Classical"]["sub"]
    assert "D3:second" in energies_summary["Classical"]["sub"]

    leaves, spec = pytree.tree_flatten(packed)
    unflattened = pytree.tree_unflatten(leaves, spec)
    assert len(unflattened.classical) == len(packed.classical)
    for (l1, v1), (l2, v2) in zip(packed.classical, unflattened.classical):
        assert l1 == l2
        assert v1 is v2

    class _ScaledHarmonicClassical(Classical):
        scale: torch.Tensor = child()
        label: str = context(default="CustomHarmonic")

        def get_cache(self, numbers: torch.Tensor, ihelp=None, **kwargs):
            _ = (ihelp, kwargs)
            return numbers

        def get_energy(
            self, positions: torch.Tensor, cache, **kwargs
        ) -> torch.Tensor:
            _ = (cache, kwargs)
            return self.scale * (positions**2).sum(dim=-1)

    scale_a = torch.tensor(0.15, dtype=DTYPE, requires_grad=True)
    scale_b = torch.tensor(0.35, dtype=DTYPE, requires_grad=True)
    hc_a = _ScaledHarmonicClassical(scale=scale_a, label="CustomHarmonic:a")
    hc_b = _ScaledHarmonicClassical(scale=scale_b, label="CustomHarmonic:b")
    calc_hc = Calculator(
        padded_nums,
        param,
        classical=(hc_a, hc_b),
        opts=dict(
            _SETTINGS, method=labels.GFN1_XTB, exclude=["scf"], verbosity=0
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    pos_hc = _geometry((1, 1), 0).clone().requires_grad_(True)
    pos_hc_pad = pad_atom_axes((pos_hc, pos_h2o), 3, (0,))
    packed_hc = calc_hc.singlepoint(pos_hc_pad)
    harmonic_slots = [
        val
        for label, val in packed_hc.classical
        if label.startswith("CustomHarmonic")
    ]
    assert len(harmonic_slots) == 2
    gh_a = torch.autograd.grad(
        harmonic_slots[0][0, :2].sum(),
        (pos_hc, scale_a, scale_b),
        retain_graph=True,
        allow_unused=True,
    )
    gh_b = torch.autograd.grad(
        harmonic_slots[1][0, :2].sum(),
        (pos_hc, scale_a, scale_b),
        retain_graph=True,
        allow_unused=True,
    )
    torch.testing.assert_close(gh_a[0], 2.0 * scale_a * pos_hc)
    torch.testing.assert_close(gh_b[0], 2.0 * scale_b * pos_hc)
    assert (
        gh_a[1] is not None and float(gh_a[1].abs()) > 0.0 and gh_a[2] is None
    )
    assert (
        gh_b[1] is None and gh_b[2] is not None and float(gh_b[2].abs()) > 0.0
    )


def test_packed_options_charge_spin_and_unknown_kwargs_contract() -> None:
    """Verify unknown kwargs, charge/spin normalization, parity, and capacity rules."""
    param_gfn1 = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    param_gfn2 = ParamModule(GFN2_XTB, device=DEVICE, dtype=DTYPE)
    pos_h2 = _geometry((1, 1), 0)
    pos_h3p = _geometry((1, 1, 1), 0)

    calc_1d = Calculator(
        torch.tensor([1, 1], dtype=torch.int64),
        param_gfn1,
        opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
        dtype=DTYPE,
        auto_int_level=False,
    )
    for bad_kw in (
        "unknown_public_option",
        "store_overlap",
        "ignore_unknown_kwargs",
    ):
        with pytest.raises(
            TypeError, match=f"unexpected keyword argument {bad_kw!r}"
        ):
            calc_1d.singlepoint(pos_h2, **{bad_kw: True})

    calc_h2 = Calculator(
        torch.tensor([[1, 1], [1, 1]], dtype=torch.int64),
        param_gfn1,
        opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
        dtype=DTYPE,
        auto_int_level=False,
    )
    res_default_chrg = calc_h2.singlepoint(
        torch.stack((pos_h2, pos_h2)), chrg=0
    )
    assert res_default_chrg.energy.shape == (2, 2)

    calc_h3p = Calculator(
        torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.int64),
        param_gfn2,
        opts=dict(
            _SETTINGS,
            **_gfn2_fock_anderson(),
            method=labels.GFN2_XTB,
            verbosity=0,
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    pos_h3p_b = torch.stack((pos_h3p, pos_h3p))
    res_broadcast_chrg = calc_h3p.singlepoint(pos_h3p_b, chrg=1.0, spin=0)
    assert res_broadcast_chrg.energy.shape == (2, 3)
    res_broadcast_0d = calc_h3p.singlepoint(
        pos_h3p_b, chrg=torch.tensor(1.0, dtype=DTYPE), spin=0
    )
    torch.testing.assert_close(
        res_broadcast_0d.energy, res_broadcast_chrg.energy, rtol=0, atol=0
    )

    padded_nums, padded_pos = _pad_public_inputs(
        ((1, 1), (1, 1, 1)), (pos_h2, pos_h3p)
    )
    calc_mixed = Calculator(
        padded_nums,
        param_gfn1,
        opts=dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0),
        dtype=DTYPE,
        auto_int_level=False,
    )
    for chrg_input in (
        torch.tensor([0.0, 1.0], dtype=DTYPE),
        torch.tensor([[0.0], [1.0]], dtype=DTYPE),
    ):
        res_mixed = calc_mixed.singlepoint(
            padded_pos, chrg=chrg_input, spin=None
        )
        assert res_mixed.energy.shape == (2, 3)

    with pytest.raises(
        TypeError, match="charge must be a Tensor or Python number"
    ):
        calc_mixed.singlepoint(padded_pos, chrg=(0.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length 2"):
        calc_mixed.singlepoint(padded_pos, chrg=torch.zeros(3, dtype=DTYPE))
    with pytest.raises(
        TypeError, match="spin must be a Tensor or Python number"
    ):
        calc_mixed.singlepoint(padded_pos, spin=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unpaired electrons"):
        calc_h2.singlepoint(
            torch.stack((pos_h2, pos_h2)),
            chrg=torch.tensor([0.0, 0.0], dtype=DTYPE),
            spin=torch.tensor([0.0, 1.0], dtype=DTYPE),
        )

    calc_h2_etemp = Calculator(
        torch.tensor([[1, 1], [1, 1]], dtype=torch.int64),
        param_gfn1,
        opts=dict(
            _SETTINGS,
            method=labels.GFN1_XTB,
            fermi_etemp=300.0,
            mixer="anderson",
            maxiter=30,
            verbosity=0,
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    with pytest.raises(ValueError, match="exceeds the number of orbitals"):
        calc_h2_etemp.singlepoint(
            torch.stack((pos_h2, pos_h2)),
            chrg=torch.tensor([0.0, -7.0], dtype=DTYPE),
            spin=torch.tensor([0.0, 1.0], dtype=DTYPE),
        )


def test_complete_packed_result_adapter_all_fields_and_model_param_gradients() -> (
    None
):
    """Audit all Result fields + multipoles and shared Model parameter gradients."""
    from dataclasses import fields

    from dxtb._src.calculators.result import Result

    param_gfn2 = ParamModule(GFN2_XTB, device=DEVICE, dtype=DTYPE)
    param_gfn2.set_differentiable("element", "C", "gam")
    param_gfn2.set_differentiable("element", "O", "gam")

    compositions = ((1, 1), (8, 1, 1), (6, 1, 1, 1, 1))
    positions = (
        _geometry((1, 1), 0).clone().requires_grad_(True),
        _geometry((8, 1, 1), 0).clone().requires_grad_(True),
        _geometry((6, 1, 1, 1, 1), 0).clone().requires_grad_(True),
    )
    f0 = torch.tensor([0.002, -0.001, 0.0015], dtype=DTYPE, requires_grad=True)
    f2 = torch.tensor([-0.001, 0.002, -0.0005], dtype=DTYPE, requires_grad=True)
    fg0 = (torch.eye(3, dtype=DTYPE) * 0.0004).requires_grad_(True)
    fg2 = (torch.eye(3, dtype=DTYPE) * -0.0003).requires_grad_(True)
    per_lane_fields = (f0, None, f2)
    per_lane_fgs = (fg0, None, fg2)
    field_tensor = torch.stack((f0, torch.zeros(3, dtype=DTYPE), f2))
    fg_tensor = torch.stack((fg0, torch.zeros((3, 3), dtype=DTYPE), fg2))

    padded_nums, padded_pos = _pad_public_inputs(compositions, positions)
    max_atoms = padded_nums.shape[-1]
    calc = Calculator(
        padded_nums,
        param_gfn2,
        opts=dict(
            _SETTINGS,
            **_gfn2_fock_anderson(),
            method=labels.GFN2_XTB,
            fermi_etemp=300.0,
            verbosity=0,
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    packed = calc.singlepoint(
        padded_pos,
        chrg=0.0,
        spin=None,
        field=field_tensor,
        field_grad=fg_tensor,
    )
    systems = calc._active_plan().lane_systems
    serial = tuple(
        sys.singlepoint(pos, 0.0, None, field=f, field_grad=fg)
        for sys, pos, f, fg in zip(
            systems, positions, per_lane_fields, per_lane_fgs
        )
    )

    expected_fields = {
        "energy",
        "scf",
        "classical",
        "fenergy",
        "iterations",
        "charges",
        "density",
        "coefficients",
        "emo",
        "occupation",
        "potential",
        "hamiltonian",
        "overlap",
        "hcore",
        "dipole_integrals",
        "quadrupole_integrals",
        "converged",
        "residual",
    }
    assert {f.name for f in fields(Result)} == expected_fields
    for fname in expected_fields:
        assert getattr(packed, fname) is not None, f"Field {fname} was None"
    assert packed.multipoles is not None
    assert packed.multipoles.dipole is not None
    assert packed.multipoles.quadrupole is not None
    assert packed.charges is not None
    assert packed.charges.dipole is not None
    assert packed.charges.quadrupole is not None
    assert packed.potential is not None
    assert packed.potential.mono is not None
    assert packed.potential.dipole is not None
    assert packed.potential.quadrupole is not None

    max_nao = max(s.ihelp.nao for s in systems)
    for lane, (ref, sys) in enumerate(zip(serial, systems)):
        nat = int(sys.numbers.numel())
        nao = int(sys.ihelp.nao)
        torch.testing.assert_close(
            packed.energy[lane, :nat], ref.energy, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            packed.scf[lane, :nat], ref.scf, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            packed.fenergy[lane, :nat], ref.fenergy, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            packed.charges.mono[lane, :nao],
            ref.charges.mono,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.charges.dipole[lane, :nat],
            ref.charges.dipole,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.charges.quadrupole[lane, :nat],
            ref.charges.quadrupole,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.potential.mono[lane, :nao],
            ref.potential.mono,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.potential.dipole[lane, :nat],
            ref.potential.dipole,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.potential.quadrupole[lane, :nat],
            ref.potential.quadrupole,
            atol=1e-11,
            rtol=1e-11,
        )
        torch.testing.assert_close(
            packed.coefficients[lane, :nao, :nao].abs(),
            ref.coefficients.abs(),
            atol=1e-9,
            rtol=1e-9,
        )
        if nat < max_atoms:
            assert (
                int(torch.count_nonzero(packed.charges.dipole[lane, nat:])) == 0
            )
            assert (
                int(torch.count_nonzero(packed.charges.quadrupole[lane, nat:]))
                == 0
            )
        if nao < max_nao:
            assert (
                int(torch.count_nonzero(packed.coefficients[lane, nao:, :]))
                == 0
            )
            assert (
                int(torch.count_nonzero(packed.coefficients[lane, :, nao:]))
                == 0
            )

    grad_inputs = (
        positions[0],
        positions[1],
        positions[2],
        per_lane_fields[0],
        per_lane_fields[2],
        per_lane_fgs[0],
        per_lane_fgs[2],
        *tuple(p for p in calc.model.par.parameters() if p.requires_grad),
    )
    packed_grads = torch.autograd.grad(
        packed.energy.sum(),
        grad_inputs,
        retain_graph=True,
        allow_unused=True,
    )
    serial_grads = torch.autograd.grad(
        sum(r.energy.sum() for r in serial),
        grad_inputs,
        retain_graph=True,
        allow_unused=True,
    )
    non_zero_param_grads = 0
    for idx, (pg, sg) in enumerate(zip(packed_grads, serial_grads)):
        if sg is None:
            assert pg is None
        else:
            assert pg is not None
            torch.testing.assert_close(pg, sg, atol=1e-9, rtol=1e-9)
            if idx >= 7 and float(pg.abs().max()) > 0.0:
                non_zero_param_grads += 1
    assert non_zero_param_grads > 0


def test_option_ownership_and_side_effects_contract(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify public write_*/cuda_sync_in_scf execution vs unknown kwargs."""
    from dxtb._src.calculators.types import energy as energy_mod
    from dxtb._src.timing import timer

    compositions = ((1, 1), (8, 1, 1))
    source_positions = tuple(_geometry(nums, 0) for nums in compositions)
    public_numbers, public_positions = _pad_public_inputs(
        compositions, source_positions
    )
    param_gfn1 = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    opts = dict(_SETTINGS, method=labels.GFN1_XTB, verbosity=0)
    calc = Calculator(public_numbers, param_gfn1, opts=opts, dtype=DTYPE)

    explicit_paths = {
        "write_overlap": tmp_path / "ovlp_cand.pt",
        "write_dipole": tmp_path / "dip_cand.pt",
        "write_quadrupole": tmp_path / "quad_cand.pt",
        "write_hcore": tmp_path / "hcore_cand.pt",
    }
    res_cand = calc.singlepoint(
        public_positions,
        **explicit_paths,
    )
    for key, attr in (
        ("write_overlap", "overlap"),
        ("write_dipole", "dipole_integrals"),
        ("write_quadrupole", "quadrupole_integrals"),
        ("write_hcore", "hcore"),
    ):
        saved = torch.load(explicit_paths[key], weights_only=True)
        expected = getattr(res_cand, attr)
        assert expected is not None
        torch.testing.assert_close(saved, expected, atol=0.0, rtol=0.0)

    dir_default = tmp_path / "default_paths"
    dir_default.mkdir()
    monkeypatch.chdir(dir_default)
    calc.singlepoint(
        public_positions,
        write_overlap=True,
        write_dipole=True,
        write_quadrupole=True,
        write_hcore=True,
    )
    for fname in (
        "overlappytorch.pt",
        "dipolepytorch.pt",
        "quadrupolepytorch.pt",
        "gfn1hamiltonian.pt",
    ):
        assert (dir_default / fname).exists()

    observed_sync: list[bool] = []
    orig_eval = energy_mod.evaluate_batch_singlepoint

    def spy_eval(*args, **kwargs):
        observed_sync.append(bool(timer.cuda_sync))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(energy_mod, "evaluate_batch_singlepoint", spy_eval)
    old_sync = timer.cuda_sync
    timer.cuda_sync = False
    try:
        calc.singlepoint(public_positions, cuda_sync_in_scf=True)
        assert observed_sync and all(observed_sync)
        assert timer.cuda_sync is False
    finally:
        timer.cuda_sync = old_sync

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        calc.singlepoint(public_positions, unknown_public_kw=1)


def test_classical_display_key_collision_resolution() -> None:
    """Result.get_energies() never collides on pre-suffixed classical labels."""
    from dxtb._src.calculators.result import Result

    e1 = torch.tensor([0.1, 0.2], dtype=DTYPE)
    e2 = torch.tensor([0.3, 0.4], dtype=DTYPE)
    e3 = torch.tensor([0.5, 0.6], dtype=DTYPE)
    e4 = torch.tensor([0.7, 0.8], dtype=DTYPE)
    classical_entries = (
        ("Custom", e1),
        ("Custom", e2),
        ("Custom (1)", e3),
        ("Custom (2)", e4),
    )
    total = e1 + e2 + e3 + e4
    res = Result.snapshot(
        energy=total,
        scf=torch.zeros_like(total),
        classical=classical_entries,
        fenergy=torch.zeros_like(total),
        iterations=torch.tensor(0, dtype=torch.int64),
    )
    energies = res.get_energies()
    sub = energies["Classical"]["sub"]
    assert isinstance(sub, dict)
    assert len(sub) == 4
    assert list(sub.keys()) == [
        "Custom (1)",
        "Custom (2)",
        "Custom (1) (1)",
        "Custom (2) (1)",
    ]
    assert [v["value"] for v in sub.values()] == pytest.approx(
        [0.3, 0.7, 1.1, 1.5], abs=1e-15
    )
    assert sum(v["value"] for v in sub.values()) == pytest.approx(
        energies["Classical"]["value"], abs=1e-15
    )
    assert res.classical == classical_entries

    # Reverse order: singleton "Custom (1)" precedes duplicate "Custom"
    classical_rev = (
        ("Custom (1)", e3),
        ("Custom", e1),
        ("Custom", e2),
    )
    res_rev = Result.snapshot(
        energy=e1 + e2 + e3,
        scf=torch.zeros_like(e1),
        classical=classical_rev,
        fenergy=torch.zeros_like(e1),
        iterations=torch.tensor(0, dtype=torch.int64),
    )
    sub_rev = res_rev.get_energies()["Classical"]["sub"]
    assert len(sub_rev) == 3
    assert list(sub_rev.keys()) == [
        "Custom (1)",
        "Custom (2)",
        "Custom (3)",
    ]
    assert [v["value"] for v in sub_rev.values()] == pytest.approx(
        [1.1, 0.3, 0.7], abs=1e-15
    )
    assert sum(v["value"] for v in sub_rev.values()) == pytest.approx(
        res_rev.get_energies()["Classical"]["value"], abs=1e-15
    )


def test_failure_precedence_six_stages() -> None:
    """Verify the failure precedence order when multiple errors coexist."""
    from tad_mctc.exceptions import DtypeError

    from dxtb._src.typing.exceptions import SCFConvergenceError

    param_gfn1 = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    pos_h2 = _geometry((1, 1), 0)

    calc_stage4 = Calculator(
        torch.tensor([[1, 1]], dtype=torch.int64),
        param_gfn1,
        opts=dict(
            _SETTINGS,
            method=labels.GFN1_XTB,
            int_level=labels.INTLEVEL_OVERLAP,
            maxiter=1,
            x_atol=1e-14,
            x_atol_max=1e-14,
            force_convergence=True,
            verbosity=0,
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )

    bad_pos_dtype = pos_h2.unsqueeze(0).to(torch.float32)
    valid_field = torch.tensor([0.01, 0.0, 0.0], dtype=DTYPE)

    with pytest.raises(TypeError, match="store_"):
        calc_stage4.singlepoint(
            bad_pos_dtype, field=valid_field, store_overlap=True
        )
    with pytest.raises(DtypeError, match="Dtype mismatch"):
        calc_stage4.singlepoint(bad_pos_dtype, field=valid_field)
    with pytest.raises(RuntimeError, match="dipole integrals"):
        calc_stage4.singlepoint(pos_h2.unsqueeze(0), field=valid_field)
    with pytest.raises(NotImplementedError, match="Core Hamiltonian missing"):
        calc_stage4.singlepoint(pos_h2.unsqueeze(0))

    calc_stage56 = Calculator(
        torch.tensor([[8, 1, 1]], dtype=torch.int64),
        param_gfn1,
        opts=dict(
            _SETTINGS,
            method=labels.GFN1_XTB,
            int_level=labels.INTLEVEL_HCORE,
            maxiter=1,
            x_atol=1e-14,
            x_atol_max=1e-14,
            force_convergence=True,
            verbosity=0,
        ),
        dtype=DTYPE,
        auto_int_level=False,
    )
    pos_h2o = _geometry((8, 1, 1), 0)
    with pytest.raises(SCFConvergenceError):
        calc_stage56.singlepoint(pos_h2o.unsqueeze(0))
