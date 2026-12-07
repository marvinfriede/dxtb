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
"""Unified ``Node`` SCF loop controller and ``solve_scf_problem`` tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.func import jacfwd, jacrev, jvp, vmap

from dxtb import GFN1_XTB, labels
from dxtb._src.param import ParamModule
from dxtb._src.scf import (
    Charges,
    SCFProblem,
    SCFSolverSettings,
    SCFStep,
    SCFVariable,
    setup_solver_settings,
    solve_scf_problem,
)
from dxtb._src.scf.solver import _solve_map

from ..utils import scf_options
from .samples import samples
from .test_map import (
    _assert_directional_fd,
    _assert_tensor_equal,
    _prepare_case,
)


def _step(mapped: torch.Tensor, driving: torch.Tensor) -> SCFStep:
    """Build a synthetic ``SCFStep`` for controller transform tests."""
    return SCFStep(
        mapped_x=mapped,
        charges=Charges(mono=mapped),
        hamiltonian=driving,
        density=driving,
        emo=driving,
        coefficients=driving,
        occupation=driving,
        orbital_energy=driving,
    )


def _solve_charge(guess: torch.Tensor, inputs, settings: SCFSolverSettings):
    """Solve ``SCFVariable.CHARGE`` using ``LinearConverger``."""
    return solve_scf_problem(
        guess, SCFProblem(inputs, SCFVariable.CHARGE), settings
    )


def _run_simple_solver(
    *,
    maxiter: int,
    mix_guess: bool,
    x_atol: float,
    x_atol_max: float,
    extra_options: dict[str, object] | None = None,
) -> SimpleNamespace:
    """Run a charge-space linear-mixing SCF configuration."""
    options: dict[str, object] = {
        **scf_options("linear", "charge"),
        "maxiter": maxiter,
        "mix_guess": mix_guess,
        "x_atol": x_atol,
        "x_atol_max": x_atol_max,
    }
    if extra_options is not None:
        options.update(extra_options)

    functional = _prepare_case(GFN1_XTB, scf_options=options)
    actual = _solve_charge(
        functional.x,
        functional.inputs,
        setup_solver_settings(
            functional.system.config.scf, functional.positions.dtype
        ),
    )
    if functional.inputs.fermi_settings is None:
        assert torch.count_nonzero(actual.fenergy) == 0

    return SimpleNamespace(functional=functional, actual=actual)


@pytest.mark.parametrize("etemp", [0.0, 300.0])
@pytest.mark.parametrize("maxiter", [0, 1, 2])
@pytest.mark.parametrize("mix_guess", [False, True])
def test_simple_solver_budget_matrix(
    etemp: float, maxiter: int, mix_guess: bool
) -> None:
    """Verify raw-map counts and outputs for finite iteration budgets."""
    comparison = _run_simple_solver(
        maxiter=maxiter,
        mix_guess=mix_guess,
        x_atol=1.0e-30,
        x_atol_max=1.0e-30,
        extra_options={"fermi_etemp": etemp},
    )
    assert comparison.actual.converged.item() is False
    assert int(comparison.actual.iterations) == maxiter + 1


def test_simple_solver_initial_mix_is_not_convergence_tested() -> None:
    """The initial raw map seeds mix_guess but is not a root candidate."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            **scf_options("linear", "charge"),
            "maxiter": 4,
            "mix_guess": True,
            "x_atol": 1.0e6,
            "x_atol_max": 1.0e6,
        },
    )
    result = _solve_charge(
        case.x, case.inputs, SCFSolverSettings(4, True, 0.2, 1.0e6, 1.0e6)
    )
    assert int(result.iterations) > 1


@pytest.mark.parametrize("etemp", [0.0, 300.0])
def test_simple_solver_converges(etemp: float) -> None:
    """Normal linear mixing converges before the iteration budget."""
    comparison = _run_simple_solver(
        maxiter=100,
        mix_guess=True,
        x_atol=1.0e-4,
        x_atol_max=1.0e-5,
        extra_options={"fermi_etemp": etemp},
    )
    assert comparison.actual.converged.item() is True
    assert int(comparison.actual.iterations) < 101


@pytest.mark.parametrize(
    "partition", [labels.FERMI_PARTITION_EQUAL, labels.FERMI_PARTITION_ATOMIC]
)
def test_finite_temperature_partitions_and_atomic_vmap(partition: int) -> None:
    """Both Fermi entropy partitions produce finite atom-resolved free energy."""
    comparison = _run_simple_solver(
        maxiter=3,
        mix_guess=True,
        x_atol=1.0e-20,
        x_atol_max=1.0e-20,
        extra_options={"fermi_etemp": 300.0, "fermi_partition": partition},
    )
    assert (
        comparison.actual.fenergy.shape
        == comparison.functional.system.numbers.shape
    )
    assert torch.isfinite(comparison.actual.fenergy).all()

    if partition == labels.FERMI_PARTITION_ATOMIC:
        case = comparison.functional
        settings = setup_solver_settings(
            case.system.config.scf, case.positions.dtype
        )

        def free_energy(guess: torch.Tensor) -> torch.Tensor:
            return _solve_charge(guess, case.inputs, settings).fenergy.sum()

        leaf = case.x.clone().requires_grad_(True)
        gradient = torch.autograd.grad(free_energy(leaf), leaf)[0]
        assert (
            torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
        )
        guesses = torch.stack((case.x, case.x + 1.0e-3, case.x - 1.0e-3))
        _assert_tensor_equal(
            vmap(free_energy)(guesses),
            torch.stack([free_energy(g) for g in guesses]),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_solver_settings_tolerance_resolution_and_validation(
    dtype: torch.dtype,
) -> None:
    """Effective tolerances clamp to dtype resolution floor and validate budgets."""
    case = _prepare_case(
        GFN1_XTB, scf_options={**scf_options("linear", "charge")}
    )
    config = replace(case.system.config.scf, x_atol=1.0e-9, x_atol_max=1.0e-11)
    settings = setup_solver_settings(config, dtype)
    res = float(torch.finfo(dtype).resolution)
    assert settings.x_atol == (
        res * 50 if res > config.x_atol else config.x_atol
    )
    assert settings.x_atol_max == (
        res * 50 if res > config.x_atol_max else config.x_atol_max
    )
    with pytest.raises(ValueError, match="maxiter >= 0"):
        setup_solver_settings(replace(config, maxiter=-1), torch.float64)

    with pytest.raises(ValueError, match="maxiter >= 0"):
        SCFSolverSettings(-1, True, 0.4, 1.0e-6, 1.0e-6)


def test_affine_solver_reverse_jvp_jacfwd_and_vmap() -> None:
    """The unified loop controller is transform-consistent on a smooth affine map."""
    settings = SCFSolverSettings(5, True, 0.4, 0.0, 0.0)
    slope = torch.tensor(0.3, dtype=torch.float64)
    offset = torch.tensor(0.7, dtype=torch.float64)

    def solve_fn(initial: torch.Tensor) -> torch.Tensor:
        def affine(x: torch.Tensor) -> SCFStep:
            return _step(slope * x + offset, x)

        return _solve_map(initial, settings, affine).step.mapped_x.sum()

    initial = torch.tensor([[0.15]], dtype=torch.float64)
    direction = torch.ones_like(initial)
    value, tangent = jvp(solve_fn, (initial,), (direction,))
    leaf = initial.clone().requires_grad_(True)
    reverse = torch.autograd.grad(solve_fn(leaf), leaf)[0]
    forward = jacfwd(solve_fn)(initial)
    _assert_tensor_equal(tangent, torch.sum(reverse * direction))
    _assert_tensor_equal(forward, reverse)
    assert torch.isfinite(value)

    guesses = torch.tensor([[[0.1]], [[0.4]], [[0.8]]], dtype=torch.float64)
    _assert_tensor_equal(
        vmap(solve_fn)(guesses),
        torch.stack([solve_fn(item) for item in guesses]),
    )


@pytest.mark.parametrize("etemp", [0.0, 300.0])
def test_solver_position_parameter_field_and_charge_gradients(
    etemp: float,
) -> None:
    """Geometry, ParamModule, field, and fractional-charge AD stay connected."""
    positions = (
        samples["H2O"]["positions"]
        .to(device="cpu", dtype=torch.float64)
        .clone()
        .requires_grad_(True)
    )
    options = {
        **scf_options("linear", "charge"),
        "maxiter": 2,
        "mix_guess": True,
        "x_atol": 1.0e-30,
        "x_atol_max": 1.0e-30,
        "fermi_etemp": etemp,
    }
    case = _prepare_case(GFN1_XTB, positions=positions, scf_options=options)
    settings = setup_solver_settings(case.system.config.scf, positions.dtype)
    res = _solve_charge(case.x, case.inputs, settings)
    total = (res.energy + res.fenergy).sum()
    pos_grad = torch.autograd.grad(total, positions, create_graph=True)[0]
    hess_proj = torch.autograd.grad(pos_grad.square().sum(), positions)[0]
    assert torch.isfinite(pos_grad).all() and torch.isfinite(hess_proj).all()

    def total_at_positions(val: torch.Tensor) -> torch.Tensor:
        c = _prepare_case(GFN1_XTB, positions=val, scf_options=options)
        r = _solve_charge(
            c.x, c.inputs, setup_solver_settings(c.system.config.scf, val.dtype)
        )
        return (r.energy + r.fenergy).sum()

    _assert_directional_fd(total_at_positions, positions, pos_grad)

    par = ParamModule(GFN1_XTB, device="cpu", dtype=torch.float64)
    leaf = par.get("element.O.levels")
    leaf.requires_grad_(True)
    p_case = _prepare_case(GFN1_XTB, par=par, scf_options=options)
    p_res = _solve_charge(
        p_case.x,
        p_case.inputs,
        setup_solver_settings(p_case.system.config.scf, torch.float64),
    )
    p_grad = torch.autograd.grad((p_res.energy + p_res.fenergy).sum(), leaf)[0]
    assert torch.isfinite(p_grad).all() and torch.count_nonzero(p_grad) > 0

    field = torch.tensor(
        [0.001, -0.0007, 0.0004], dtype=torch.float64, requires_grad=True
    )
    f_case = _prepare_case(GFN1_XTB, field=field, scf_options=options)
    f_res = _solve_charge(
        f_case.x,
        f_case.inputs,
        setup_solver_settings(f_case.system.config.scf, torch.float64),
    )
    f_grad = torch.autograd.grad((f_res.energy + f_res.fenergy).sum(), field)[0]
    assert torch.isfinite(f_grad).all() and torch.count_nonzero(f_grad) > 0


def test_fractional_charge_and_third_order_field_derivatives() -> None:
    """Fractional charge and 1st..3rd field derivatives propagate cleanly."""
    charge = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    options = {
        **scf_options("linear", "charge"),
        "maxiter": 2,
        "mix_guess": True,
        "fermi_etemp": 1000.0,
    }
    case = _prepare_case(GFN1_XTB, charge=charge, scf_options=options)
    settings = setup_solver_settings(
        case.system.config.scf, case.positions.dtype
    )
    res = _solve_charge(case.x, case.inputs, settings)
    grad = torch.autograd.grad((res.energy + res.fenergy).sum(), charge)[0]
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0

    field0 = torch.tensor([0.002, -0.001, 0.0015], dtype=torch.float64)
    direction = torch.tensor([0.6, -0.3, 0.7], dtype=torch.float64)

    def eval_outcomes(alpha: torch.Tensor) -> torch.Tensor:
        c = _prepare_case(
            GFN1_XTB,
            sample_name="H2",
            field=field0 + alpha * direction,
            scf_options={
                **scf_options("linear", "charge"),
                "maxiter": 3,
                "mix_guess": True,
            },
        )
        r = _solve_charge(
            c.x,
            c.inputs,
            setup_solver_settings(c.system.config.scf, torch.float64),
        )
        return torch.cat(
            (
                (r.energy + r.fenergy).sum().unsqueeze(0),
                r.charges.mono.reshape(-1),
                r.residual.reshape(-1),
            )
        )

    z0 = torch.zeros((), dtype=torch.float64)
    d1 = jacfwd(eval_outcomes)(z0)
    d2 = jacfwd(jacrev(eval_outcomes))(z0)
    d3 = jacfwd(jacfwd(jacrev(eval_outcomes)))(z0)
    assert (
        torch.isfinite(d1).all()
        and torch.isfinite(d2).all()
        and torch.isfinite(d3).all()
    )


def test_solver_has_no_mutable_mixer_or_tensor_control_flow() -> None:
    """The unified loop controller avoids mutable mixer state and host .item()."""
    text = (
        Path(__file__).parents[2] / "src/dxtb/_src/scf/solver.py"
    ).read_text()
    for forbidden in (
        "Mixer",
        "Anderson(",
        "Broyden(",
        "self._x_old",
        "self._delta",
        "iter_step",
        ".reset(",
        ".cull(",
        ".item(",
        ".tolist(",
        "torch.autograd.Function",
    ):
        assert forbidden not in text
