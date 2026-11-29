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
"""Finite-temperature spectral response and primal fast-path tests."""

from __future__ import annotations

import torch
from torch.func import jvp

from dxtb import GFN1_XTB, GFN2_XTB
from dxtb._src.scf import SCFProblem, SCFVariable
from dxtb._src.scf.broyden import BroydenConverger
from dxtb._src.scf.data import unpack_charges
from dxtb._src.scf.map import fock_initial_guess, potential_initial_guess
from dxtb._src.scf.solver import SCFSolverSettings, _solve_map
from dxtb._src.scf.spectral import fermi_density_matrix
from dxtb._src.wavefunction.filling import _get_fermi_occupation_core_state

from .test_map import _prepare_case


def _small_active_case(
    variable: SCFVariable,
    *,
    dtype: torch.dtype = torch.float64,
) -> tuple[SCFProblem, torch.Tensor]:
    """Build a fractional-charge active-smearing H2 map in one variable."""
    case = _prepare_case(
        GFN1_XTB,
        sample_name="H2",
        charge=0.35,
        dtype=dtype,
        scf_options={"fermi_etemp": 5000.0},
    )
    assert (
        case.inputs.fermi_settings is not None
        and case.inputs.fermi_settings.smear
    )
    charges = unpack_charges(case.x, case.inputs.charge_layout)
    if variable is SCFVariable.CHARGE:
        return SCFProblem(case.inputs, variable), case.x
    if variable is SCFVariable.POTENTIAL:
        guess, layout = potential_initial_guess(charges, case.inputs)
        return SCFProblem(case.inputs, variable, layout), guess
    return SCFProblem(case.inputs, variable), fock_initial_guess(
        charges, case.inputs
    )


def test_orbital_commutator_misses_diagonal_thermal_response() -> None:
    """Diagonal thermal occupations respond while the orbital commutator vanishes."""
    dtype = torch.float64
    hamiltonian = torch.diag(torch.tensor([-0.2, 0.2, 0.5], dtype=dtype))
    nel = torch.tensor([[1.0, 1.0]], dtype=dtype)
    kt = torch.tensor(0.5, dtype=dtype)
    energies = (
        torch.linalg.eigvalsh(hamiltonian)
        .reshape(1, 1, 3)
        .expand(1, 2, 3)
        .clone()
    )
    state = _get_fermi_occupation_core_state(nel, energies, kt, maxiter=100)

    def density_fn(value: torch.Tensor) -> torch.Tensor:
        return fermi_density_matrix(value, nel, kt, state)

    direction = torch.diag(torch.tensor([1.0, -0.5, -0.5], dtype=dtype))
    density, density_tangent = jvp(density_fn, (hamiltonian,), (direction,))
    orbital_gradient = hamiltonian @ density - density @ hamiltonian

    assert torch.linalg.matrix_norm(orbital_gradient) == 0.0
    assert torch.linalg.matrix_norm(density_tangent) > 1.0e-2
    torch.testing.assert_close(
        torch.diagonal(density_tangent, dim1=-2, dim2=-1).sum(),
        torch.zeros((), dtype=dtype),
        atol=2.0e-13,
        rtol=0.0,
    )
    step = torch.tensor(1.0e-5, dtype=dtype)
    fd = (
        density_fn(hamiltonian + step * direction)
        - density_fn(hamiltonian - step * direction)
    ) / (2.0 * step)
    torch.testing.assert_close(density_tangent, fd, atol=2.0e-8, rtol=2.0e-7)


def test_active_smearing_map_jvp_preserves_electron_count() -> None:
    """The full physical map includes thermal response at fixed electron number."""
    problem, x = _small_active_case(SCFVariable.FOCK)
    overlap = problem.inputs.integrals.overlap
    direction = torch.diag(
        torch.linspace(-0.5, 0.75, x.shape[-1], dtype=x.dtype)
    )

    def density_from_fock(value: torch.Tensor) -> torch.Tensor:
        return problem.map(value).density

    density, density_tangent = jvp(density_from_fock, (x,), (direction,))
    electron_count = torch.einsum("ij,ji->", density, overlap)
    electron_count_tangent = torch.einsum("ij,ji->", density_tangent, overlap)

    torch.testing.assert_close(
        electron_count, problem.inputs.nel.sum(), atol=2.0e-10, rtol=0.0
    )
    torch.testing.assert_close(
        electron_count_tangent,
        torch.zeros_like(electron_count_tangent),
        atol=3.0e-10,
        rtol=0.0,
    )


def test_detached_primal_fast_path_produces_finite_step() -> None:
    """The 1-eigh primal fast path matches smooth Fermi density to machine precision."""
    problem, x = _small_active_case(SCFVariable.CHARGE)
    primal_problem = SCFProblem(problem.inputs, SCFVariable.CHARGE, primal=True)
    with torch.no_grad():
        result = primal_problem.map(x)
        ref = problem.map(x)

    assert torch.isfinite(result.density).all()
    assert torch.isfinite(result.mapped_x).all()
    torch.testing.assert_close(
        result.density, ref.density, atol=1e-12, rtol=1e-12
    )


def test_no2_active_smearing_broyden_converges() -> None:
    """Thermal open-shell NO2 converges cleanly with potential-space Broyden."""
    case = _prepare_case(
        GFN2_XTB,
        sample_name="NO2",
        spin=1.0,
        dtype=torch.float64,
        scf_options={"fermi_etemp": 2000.0},
    )
    assert (
        case.inputs.fermi_settings is not None
        and case.inputs.fermi_settings.smear
    )
    charges = unpack_charges(case.x, case.inputs.charge_layout)
    guess, layout = potential_initial_guess(charges, case.inputs)
    problem = SCFProblem(
        case.inputs, SCFVariable.POTENTIAL, layout, primal=True
    )
    outcome = _solve_map(
        guess,
        SCFSolverSettings(100, False, 0.5, 1.0e-7, 1.0e-7),
        problem.map,
        problem=problem,
        method=BroydenConverger(),
    )
    assert bool(outcome.converged)
