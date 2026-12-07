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
"""Physical problem definition and iterate projections for SCF."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from tad_mctc.typing import Tensor

from dxtb._src.components.interactions import MultipoleLayout, Potential

from .data import (
    SCFInputs,
    SCFStep,
    mask_multipole_vector,
)
from .map import (
    evaluate_hamiltonian,
    evaluate_potential,
    fock_map,
    materialize_primal_step,
    potential_from_charges,
    potential_map,
    primal_map_raw,
    scf_map,
)

__all__ = ["SCFDifferentiation", "SCFProblem", "SCFVariable"]


class SCFDifferentiation(str, Enum):
    r"""
    Derivative policy for SCF calculations.

    The SCF solves the fixed-point problem :math:`x^* = G(x^*, \theta)` for the
    iterate :math:`x` (charges, potential, or Fock matrix); :math:`\theta`
    collects the inputs (positions, fields, parameters). The two policies
    differ in what they differentiate.
    """

    IMPLICIT = "implicit"
    r"""
    Differentiate the converged root. By the implicit function theorem,

    .. math::

        \dfrac{\mathrm{d}x^*}{\mathrm{d}\theta}
        = (I - J)^{-1} \dfrac{\partial G}{\partial \theta} ,
        \qquad
        J = \dfrac{\partial G}{\partial x}\bigg|_{x^*} ,

    solved by a Krylov method at the root to the response tolerances
    (``response_rtol``, ``response_atol``). The derivative does not depend on
    the guess or on the solver history.
    """

    UNROLLED = "unrolled"
    r"""
    Differentiate through the :math:`K` iterations
    :math:`x_{k+1} = G(x_k, \theta)` that ran. The tangent obeys
    :math:`\dot{x}_{k+1} = J \dot{x}_k + \partial G / \partial \theta`, so
    from a guess that does not depend on :math:`\theta`

    .. math::

        \dfrac{\mathrm{d}x_K}{\mathrm{d}\theta}
        = \sum_{k=0}^{K-1} J^k \, \dfrac{\partial G}{\partial \theta}
        = \left(I - J^K\right) (I - J)^{-1}
          \dfrac{\partial G}{\partial \theta} .

    This misses the implicit response by
    :math:`J^K (I - J)^{-1} \, \partial G / \partial \theta`, an error of
    order :math:`\rho(J)^K`. Damping and Anderson acceleration change the
    iteration map and the rate, not the fact that the derivative converges
    only as the iterations continue.

    The loop stops when the residual :math:`\lVert G(x_K) - x_K \rVert` is
    small. That residual starts from the error of the guess,
    :math:`\lVert x_0 - x^* \rVert`, while the tangent starts from zero, so
    a good guess stops the loop before the tangent has converged, and the
    remaining error is not reported. A guess that already is the solution
    (H2 at zero field, by symmetry) stops after two iterations, and the
    unrolled polarizability of H2 is then 1.4 % too small.

    First derivatives are unaffected to first order: the energy is
    stationary in :math:`x`, so the error of :math:`\mathrm{d}E /
    \mathrm{d}\theta` scales with the primal error
    :math:`\lVert x_K - x^* \rVert`. Second and third derivatives (Hessian,
    polarizability, dipole and polarizability derivatives,
    hyperpolarizability) depend on :math:`\mathrm{d}x_K / \mathrm{d}\theta`
    and carry the truncation error. The property methods of the
    :class:`~dxtb.Calculator` and the ``System`` therefore evaluate them at
    the converged root (the fixed-:math:`\tilde{P}` route of
    :mod:`dxtb._src.calculators.properties.functional`) whenever that route
    is available, also for this policy. That route needs a converged root:
    if the SCF does not converge within ``maxiter``, these methods raise
    :class:`~dxtb._src.exceptions.SCFConvergenceError` instead of returning
    the derivative of the truncated trajectory. Derivatives taken directly
    through ``System.singlepoint`` stay unrolled.

    Finite differences of an unrolled calculation approach the implicit
    derivative, not the unrolled one: the displaced calculations take a
    different number of iterations.
    """


class SCFVariable(str, Enum):
    """Working fixed-point iterate variable of an SCF solve."""

    CHARGE = "charge"
    POTENTIAL = "potential"
    FOCK = "fock"


@dataclass(frozen=True, eq=False)
class SCFProblem:
    """Stateless fixed-point map and residual projectors for one ``SCFVariable``."""

    inputs: SCFInputs
    variable: SCFVariable
    potential_layout: MultipoleLayout | None = None
    primal: bool = False

    def __post_init__(self) -> None:
        if (
            self.variable is SCFVariable.POTENTIAL
            and self.potential_layout is None
        ):
            raise ValueError("Potential SCF requires a MultipoleLayout.")

        if (
            self.variable is not SCFVariable.POTENTIAL
            and self.potential_layout is not None
        ):
            raise ValueError(
                "potential_layout is only valid for potential variable."
            )

    def map(self, x: Tensor) -> SCFStep:
        """Evaluate one SCF fixed-point map step at iterate ``x``."""
        kw = (
            {"primal": True, "include_fermi_state": False}
            if self.primal
            else {}
        )
        if self.variable is SCFVariable.CHARGE:
            return scf_map(x, self.inputs, **kw)

        if self.variable is SCFVariable.POTENTIAL:
            assert self.potential_layout is not None
            return potential_map(x, self.inputs, self.potential_layout, **kw)

        if self.variable is SCFVariable.FOCK:
            return fock_map(x, self.inputs, **kw)

        raise ValueError(f"Unsupported SCF variable {self.variable!r}.")

    def map_primal(self, x: Tensor) -> tuple[Tensor, tuple[object, ...]]:
        """Evaluate one detached primal step without ``Node`` allocations."""
        return primal_map_raw(
            x, self.inputs, self.variable.value, self.potential_layout
        )

    def materialize_primal(self, raw: tuple[object, ...]) -> SCFStep:
        """Build the final ``SCFStep`` from a ``map_primal`` raw tuple."""
        return materialize_primal_step(raw, self.inputs)

    def project_state(self, x: Tensor) -> Tensor:
        """Project inactive AO entries on Fock iterates; identity for 1D multipoles."""
        if self.variable is not SCFVariable.FOCK:
            return x

        if self.inputs.all_orbitals_active and x.device.type == "cpu":
            return x

        om = self.inputs.orbital_mask
        return torch.where(
            om[..., :, None] & om[..., None, :], x, self.inputs.integrals.hcore
        )

    def project_residual(self, delta: Tensor) -> Tensor:
        """Zero inactive orbital/atom entries of a raw residual ``delta``."""
        om = self.inputs.orbital_mask
        if self.variable is SCFVariable.FOCK:
            if self.inputs.all_orbitals_active and delta.device.type == "cpu":
                return delta

            return torch.where(om[..., :, None] & om[..., None, :], delta, 0.0)

        if (
            self.inputs.all_orbitals_active
            and self.inputs.all_atoms_active
            and delta.device.type == "cpu"
        ):
            return delta

        layout = (
            self.inputs.charge_layout
            if self.variable is SCFVariable.CHARGE
            else self.potential_layout
        )
        assert layout is not None
        return mask_multipole_vector(
            delta,
            layout,
            orbital_mask=om,
            atom_mask=self.inputs.numbers != 0,
        )

    def finalize_step(self, step: SCFStep) -> tuple[SCFStep, Potential]:
        """Evaluate the final electronic state and potential from ``step``."""
        if self.variable is SCFVariable.POTENTIAL:
            assert self.potential_layout is not None
            final = evaluate_potential(
                Potential.unpack(step.mapped_x, self.potential_layout),
                self.inputs,
                primal=self.primal,
            )
        elif self.variable is SCFVariable.FOCK:
            final = evaluate_hamiltonian(
                step.mapped_x, self.inputs, primal=self.primal
            )
        elif (
            self.primal
            and step.fermi_state is None
            and self.inputs.fermi_settings is not None
            and self.inputs.fermi_settings.smear
        ):
            final = evaluate_hamiltonian(
                step.hamiltonian, self.inputs, primal=True
            )
        else:
            final = step

        return final, potential_from_charges(final.charges, self.inputs)
