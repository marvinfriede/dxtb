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
"""
Isotropic Electrostatics: Class
===============================

This module implements the isotropic electrostatics class. The
:class:`dxtb.components.IES` class is constructed similar to the
:class:`dxtb.components.Halogen` class.

The isotropic electrostatics (IES) is the electrostatic energy of atomic
charges from the electronegativity equilibration (EEQ) model, which depend on
the coordination numbers. The numbers-dependent data is gathered once into an
:class:`IESSetup` (:func:`setup_ies`); :func:`ies_energy` then solves the EEQ
model for given positions and total charge.
"""

from __future__ import annotations

from functools import partial

from tad_mctc import Structure
from tad_mctc.convert import any_to_tensor
from tad_mctc.ncoord import CNModel, erf_count
from tad_mctc.tree import Node, child, context
from tad_multicharge.model.base import SolveMode
from tad_multicharge.model.eeq import EEQModel

from dxtb import IndexHelper
from dxtb._src.components.base import numbers_to_tensors
from dxtb._src.typing import Any, Tensor, override
from dxtb._src.utils.tensors import structure_charge

from ..base import Classical

__all__ = [
    "IES",
    "IESSetup",
    "LABEL_IES",
    "ies_energy",
    "setup_ies",
]


LABEL_IES = "IES"
"""Label for the :class:`.IES` component, coinciding with the class name."""


class IESSetup(Node):
    """
    Numbers-dependent data of the isotropic electrostatics.

    It only becomes useful if ``numbers`` remain unchanged and ``positions``
    vary, i.e., during geometry optimization.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    eeq: EEQModel = child()
    """
    Electronegativity equilibration model. Solving it builds all
    geometry-dependent values locally and leaves the model unchanged.
    """

    rcov: Tensor = child()
    """Covalent radii of all elements (indexed by atomic number)."""

    cutoff: float = context()
    """Real space cutoff of the coordination number."""

    cn_max: Tensor = child()
    """Maximum coordination number."""

    cn_kcn: Tensor = child()
    """Steepness of the error-function counting function."""


def setup_ies(ies: IES, numbers: Tensor) -> IESSetup:
    """
    Gather the numbers-dependent data for the energy calculation.

    The setup owns copies of all parameters, so later changes to the
    component do not change it.

    Parameters
    ----------
    ies : IES
        Isotropic electrostatics.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).

    Returns
    -------
    IESSetup
        Setup for the isotropic electrostatics.
    """
    eeq = EEQModel(
        chi=ies.chi.clone(),
        kcn=ies.eeq_kcn.clone(),
        eta=ies.eta.clone(),
        rad=ies.rad.clone(),
    )
    return IESSetup(
        numbers=numbers,
        eeq=eeq,
        rcov=ies.rcov.clone(),
        # A Python float: the coordination number applies it as a hard mask.
        cutoff=float(ies.cutoff),
        cn_max=ies.cn_max.clone(),
        cn_kcn=ies.cn_kcn.clone(),
    )


def ies_energy(
    setup: IESSetup,
    positions: Tensor,
    charge: Tensor | float | int,
    *,
    solve_mode: SolveMode = "schur",
) -> Tensor:
    """
    Calculate the isotropic electrostatics energy using the EEQ model.

    Parameters
    ----------
    setup : IESSetup
        Numbers-dependent data of the isotropic electrostatics.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    charge : Tensor | float | int
        Total charge of the system.
    solve_mode : SolveMode, optional
        Linear solver backend for the EEQ model. Defaults to ``"schur"``.

    Returns
    -------
    Tensor
        Atomwise isotropic electrostatics energy (shape: ``(..., nat)``).
    """
    total_charge = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )

    # The setup may hold one structure for several geometries (e.g., the
    # conformers of a molecule), so the numbers follow the positions' shape.
    numbers = setup.numbers.expand(positions.shape[:-1])
    structure = Structure(
        numbers=numbers,
        positions=positions,
        charge=structure_charge(total_charge, numbers),
    )

    # coordination numbers with the error-function counting function
    cn_model = CNModel(
        count=partial(erf_count, kcn=setup.cn_kcn),
        cutoff=setup.cutoff,
        cn_max=setup.cn_max,
        rcov=setup.rcov,
    )
    cn = cn_model(structure)

    # EEQ charges and their electrostatic energy (only the energy is needed)
    _charges, energy = setup.eeq.solve(
        structure, cn, return_energy=True, solve_mode=solve_mode
    )
    return energy


class IES(Classical):
    """
    Representation of the isotropic electrostatics (IES) component in a
    tight-binding model.
    """

    chi: Tensor = child()
    """Element-resolved electronegativity lookup table."""

    eeq_kcn: Tensor = child()
    """Element-resolved coordination-number dependence."""

    eta: Tensor = child()
    """Element-resolved chemical hardness."""

    rad: Tensor = child()
    """Element-resolved Gaussian charge width."""

    rcov: Tensor = child()
    """D3 covalent-radius lookup table from tad-mctc."""

    cutoff: Tensor = child()
    """Coordination-number real-space cutoff."""

    cn_max: Tensor = child()
    """Smooth coordination-number cap."""

    cn_kcn: Tensor = child()
    """Steepness of the erf counting function."""

    def _normalize(self) -> dict[str, Any]:
        # scalar parameters may be given as Python numbers
        return {
            **super()._normalize(),
            **numbers_to_tensors(
                self, ("cutoff", "cn_max", "cn_kcn"), self.chi
            ),
        }

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **_: Any
    ) -> IESSetup:
        """
        Store variables that are independent of the atomic positions.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper | None
            Helper class for indexing (not used).

        Returns
        -------
        IESSetup
            Setup for the isotropic electrostatics.
        """
        return setup_ies(self, numbers)

    @override
    def get_energy(
        self,
        positions: Tensor,
        cache: IESSetup,
        charge: Tensor | float | int | None = None,
        *,
        solve_mode: SolveMode = "schur",
        **_: Any,
    ) -> Tensor:
        """
        Calculate the isotropic electrostatics energy using the EEQ model.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : IESSetup
            Setup for the isotropic electrostatics.
        charge : Tensor | float | int | None
            Total molecular charge. Required; ``None`` raises.
        solve_mode : SolveMode, optional
            Linear solver backend for the EEQ model. Defaults to ``"schur"``.

        Returns
        -------
        Tensor
            Atomwise isotropic electrostatics energy (shape: ``(..., nat)``).
        """
        if not isinstance(cache, IESSetup):
            raise TypeError(f"Cache in {self.label} is not of type 'IESSetup'.")
        if charge is None:
            raise ValueError("Total molecular charge is required for IES.")
        return ies_energy(cache, positions, charge, solve_mode=solve_mode)
