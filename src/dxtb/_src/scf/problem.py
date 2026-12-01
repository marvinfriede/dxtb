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

from dxtb._src.components.interactions import MultipoleLayout, Potential
from dxtb._src.typing import Tensor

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
    """Derivative policy for SCF calculations."""

    IMPLICIT = "implicit"
    UNROLLED = "unrolled"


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
