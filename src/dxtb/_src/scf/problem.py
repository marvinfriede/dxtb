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

from dxtb._src.components.interactions import Potential
from dxtb._src.typing import Tensor

from .data import (
    PotentialLayout,
    SCFInputs,
    SCFStep,
    mask_packed_rows,
    restore_layout_padding,
    unpack_potential,
)
from .map import (
    evaluate_hamiltonian,
    evaluate_potential,
    fock_map,
    potential_from_charges,
    potential_map,
    scf_map,
)

__all__ = ["SCFProblem", "SCFVariable"]


class SCFVariable(str, Enum):
    """Working fixed-point iterate variable of an SCF solve."""

    CHARGE = "charge"
    POTENTIAL = "potential"
    FOCK = "fock"


@dataclass(frozen=True, eq=False)
class SCFProblem:
    """Stateless fixed-point map and padding projectors for one ``SCFVariable``."""

    inputs: SCFInputs
    variable: SCFVariable
    potential_layout: PotentialLayout | None = None
    primal: bool = False

    def __post_init__(self) -> None:
        if (
            self.variable is SCFVariable.POTENTIAL
            and self.potential_layout is None
        ):
            raise ValueError("Potential SCF requires a PotentialLayout.")
        if (
            self.variable is not SCFVariable.POTENTIAL
            and self.potential_layout is not None
        ):
            raise ValueError(
                "PotentialLayout is only valid for potential variable."
            )

    def map(self, x: Tensor) -> SCFStep:
        """Evaluate one SCF fixed-point map step at iterate ``x``."""
        kw = {"primal": True} if self.primal else {}
        if self.variable is SCFVariable.CHARGE:
            return scf_map(x, self.inputs, **kw)
        if self.variable is SCFVariable.POTENTIAL:
            assert self.potential_layout is not None
            return potential_map(x, self.inputs, self.potential_layout, **kw)
        if self.variable is SCFVariable.FOCK:
            return fock_map(x, self.inputs, **kw)
        raise ValueError(f"Unsupported SCF variable {self.variable!r}.")

    def project_state(self, x: Tensor) -> Tensor:
        """Restore canonical padding values on a working iterate ``x``."""
        if self.variable is SCFVariable.CHARGE:
            return restore_layout_padding(
                x, self.inputs.charge_layout.shapes, "charge"
            )
        if self.variable is SCFVariable.POTENTIAL:
            assert self.potential_layout is not None
            return restore_layout_padding(
                x, self.potential_layout.shapes, "potential"
            )
        om = self.inputs.orbital_mask
        return torch.where(
            om[..., :, None] & om[..., None, :], x, self.inputs.integrals.hcore
        )

    def project_residual(self, delta: Tensor) -> Tensor:
        """Zero inactive orbital/atom padding entries of a raw residual ``delta``."""
        om = self.inputs.orbital_mask
        if self.variable is SCFVariable.FOCK:
            return torch.where(om[..., :, None] & om[..., None, :], delta, 0.0)
        shapes = (
            self.inputs.charge_layout.shapes
            if self.variable is SCFVariable.CHARGE
            else self.potential_layout.shapes  # type: ignore[union-attr]
        )
        kind = "charge" if self.variable is SCFVariable.CHARGE else "potential"
        return mask_packed_rows(
            delta,
            shapes,
            orbital_mask=om,
            atom_mask=self.inputs.numbers != 0,
            kind=kind,
        )

    def finalize_step(self, step: SCFStep) -> tuple[SCFStep, Potential]:
        """Evaluate the final electronic state and potential from ``step``."""
        if self.variable is SCFVariable.POTENTIAL:
            assert self.potential_layout is not None
            final = evaluate_potential(
                unpack_potential(step.mapped_x, self.potential_layout),
                self.inputs,
                primal=self.primal,
            )
        elif self.variable is SCFVariable.FOCK:
            final = evaluate_hamiltonian(
                step.mapped_x, self.inputs, primal=self.primal
            )
        else:
            final = step
        return final, potential_from_charges(final.charges, self.inputs)
