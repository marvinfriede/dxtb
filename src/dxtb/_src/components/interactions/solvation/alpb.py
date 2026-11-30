# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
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
Analytical linearized Poisson-Boltzmann model
=============================================

This module implements implicit solvation models of the generalized Born type.

Example
-------
.. code-block:: python

    import torch
    from dxtb.components.solvation import GeneralizedBorn

    numbers = torch.tensor([14, 1, 1, 1, 1])
    positions = torch.tensor([
        [+0.00000000000000, -0.00000000000000, +0.00000000000000],
        [+1.61768389755830, +1.61768389755830, -1.61768389755830],
        [-1.61768389755830, -1.61768389755830, -1.61768389755830],
        [+1.61768389755830, -1.61768389755830, +1.61768389755830],
        [-1.61768389755830, +1.61768389755830, +1.61768389755830],
    ])
    charges = torch.tensor([
        -8.41282505804719e-2,
        2.10320626451180e-2,
        2.10320626451178e-2,
        2.10320626451179e-2,
        2.10320626451179e-2,
    ])

    # Initialize the GeneralizedBorn model with a solvent dielectric constant
    gb = GeneralizedBorn.create(numbers, torch.tensor(78.9), kernel="still")

    # Build cache and use it for energy calculation
    cache = gb.get_cache(numbers=numbers, positions=positions)
    energy = gb.get_monopole_atom_energy(cache, charges)

    total_energy = energy.sum(-1)
    print(total_energy)  # Output: tensor(-5.0762e-05)

"""

from __future__ import annotations

import torch
from tad_mctc import storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import any_to_tensor
from tad_mctc.data import VDW_D3
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.typing import (
    DD,
    Any,
    Tensor,
    TensorOrTensors,
    get_default_dtype,
    override,
)
from dxtb._src.typing.exceptions import DeviceError
from dxtb._src.utils.tensors import normalize_device

from ..base import Interaction, InteractionCache
from .born import get_born_radii

alpha = 0.571412
"""Constant of the analytical linearized Poisson-Boltzmann (ALPB) model."""

DEFAULT_KERNEL = "p16"
DEFAULT_ALPB = True
DEFAULT_BORN_SCALE = 1.0
DEFAULT_BORN_OFFSET = 0.0

__all__ = [
    "GeneralizedBorn",
    "GeneralizedBornSetup",
    "LABEL_GENERALIZED_BORN",
    "build_generalized_born_cache",
    "new_solvation",
    "setup_generalized_born",
]

LABEL_GENERALIZED_BORN = "GeneralizedBorn"
"""Label for the :class:`.GeneralizedBorn` interaction."""


def p16_kernel(r1: Tensor, ab: Tensor) -> Tensor:
    """
    Evaluate P16 interaction kernel: 1 / (R + √ab / (1 + ζR/(16·√ab))¹⁶)

    Parameters
    ----------
    r1 : Tensor
        Distance between all atom pairs
    ab : Tensor
        Product of Born radii

    Returns
    -------
    Tensor
        Interaction kernel between all atom pairs
    """

    ab = torch.sqrt(ab)
    arg = torch.pow(ab / (ab + r1 * 1.028 / 16), 16)

    return 1.0 / (r1 + ab * arg)


def still_kernel(r1: Tensor, ab: Tensor) -> Tensor:
    """
    Evaluate Still interaction kernel: 1 / √(R² + ab · exp[R²/(4·ab)])

    Parameters
    ----------
    r1 : Tensor
        Distance between all atom pairs
    ab : Tensor
        Product of Born radii

    Returns
    -------
    Tensor
        Interaction kernel between all atom pairs
    """

    r2 = torch.pow(r1, 2)
    arg = torch.exp(-0.25 * r2 / ab)

    return 1.0 / torch.sqrt(r2 + ab * arg)


born_kernel = {"p16": p16_kernel, "still": still_kernel}


def get_adet(positions: Tensor, rad: Tensor) -> Tensor:
    """
    Calculate electrostatic shape function based on the moments of inertia
    of solid spheres.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    rad : Tensor
        Radii of all atoms.

    Returns
    -------
    Tensor
        Electrostatic shape function.
    """

    # volume-weighted center (padding atoms have zero radius and volume)
    vol = torch.pow(rad, 3)
    center = (positions * vol.unsqueeze(-1)).sum(-2) / vol.sum(-1, keepdim=True)

    displ = positions - center.unsqueeze(-2)
    diag = torch.pow(displ, 2).sum(-1) + 2 * torch.pow(rad, 2) / 5
    inertia = (
        vol.unsqueeze(-1).unsqueeze(-2)
        * (
            -displ.unsqueeze(-1) * displ.unsqueeze(-2)
            + torch.diag_embed(diag.unsqueeze(-1).expand(*positions.shape))
        )
    ).sum(-3)

    adet = (
        +inertia[..., 0, 0] * inertia[..., 1, 1] * inertia[..., 2, 2]
        - inertia[..., 0, 0] * inertia[..., 1, 2] * inertia[..., 2, 1]
        - inertia[..., 0, 1] * inertia[..., 1, 0] * inertia[..., 2, 2]
        + inertia[..., 0, 1] * inertia[..., 1, 2] * inertia[..., 2, 0]
        + inertia[..., 0, 2] * inertia[..., 1, 0] * inertia[..., 2, 1]
        - inertia[..., 0, 2] * inertia[..., 1, 1] * inertia[..., 2, 0]
    )

    return torch.sqrt(5 * torch.pow(adet, 1 / 3) / (2 * vol.sum(-1)))


class GeneralizedBornCache(InteractionCache):
    """
    Restart data for the generalized Born solvation model.
    """

    mat: Tensor = child()
    """Interaction matrix of the dielectric continuum (shape: ``(..., nat, nat)``)."""


class GeneralizedBornSetup(Node):
    """Numbers-dependent data of the generalized Born solvation model."""

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    kernel: str = context()
    """Interaction kernel (``"p16"`` or ``"still"``)."""

    alpbet: Tensor = child()
    """Finite dielectric constant correction (zero without ALPB)."""

    keps: Tensor = child()
    """Dielectric function."""

    rvdw: Tensor = child()
    """Van der Waals radii of all atoms for the Born radii integration."""

    born_scale: Tensor = child()
    """Scaling factor of the Born radii."""

    born_offset: Tensor = child()
    """Offset of the Born radii."""

    cutoff: Tensor = child()
    """Real space cutoff of the Born radii integration."""

    descreening: Tensor = child()
    """
    Dielectric descreening parameters of all atoms for the Born radii
    integration (shape: ``(..., nat)``).
    """

    obc: Tensor = child()
    """Onufriev-Bashford-Case parameters of the Born radii integration."""

    apply_alpb_shape_correction: bool = context()
    """Whether the ALPB shape correction is added."""


def setup_generalized_born(
    component: GeneralizedBorn, numbers: Tensor
) -> GeneralizedBornSetup:
    """
    Gather the numbers-dependent data for the solvation model.

    Parameters
    ----------
    component : GeneralizedBorn
        Generalized Born solvation model.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).

    Returns
    -------
    GeneralizedBornSetup
        Setup for the solvation model.
    """
    dd = component.dd

    def as_tensor(value: Tensor | float) -> Tensor:
        # own copy on the setup's device and dtype (keeping autograd edges)
        if isinstance(value, Tensor):
            return value.to(**dd).clone()
        return torch.tensor(value, **dd)

    return GeneralizedBornSetup(
        numbers=numbers.clone(),
        kernel=component.kernel,
        alpbet=component.alpbet.clone(),
        keps=component.keps.clone(),
        rvdw=component.rvdw.clone(),
        born_scale=as_tensor(component.born_scale),
        born_offset=as_tensor(component.born_offset),
        # parameters of the Born radii integration (defaults of tblite)
        cutoff=torch.tensor(66.0, **dd),
        descreening=torch.full(numbers.shape, 0.8, **dd),
        obc=torch.tensor([1.0, 0.8, 4.85], **dd),
        apply_alpb_shape_correction=bool(component.alpbet > 0),
    )


def build_generalized_born_cache(
    setup: GeneralizedBornSetup, positions: Tensor
) -> GeneralizedBornCache:
    """
    Build the solvation cache, i.e., the Coulomb-like interaction matrix of
    the dielectric continuum, for given positions.

    Parameters
    ----------
    setup : GeneralizedBornSetup
        Setup for the solvation model.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    GeneralizedBornCache
        Cache for the solvation model.
    """
    born = get_born_radii(
        setup.numbers,
        positions,
        rvdw=setup.rvdw,
        cutoff=setup.cutoff,
        born_scale=setup.born_scale,
        born_offset=setup.born_offset,
        descreening=setup.descreening,
        obc=setup.obc,
    )
    # pairs of real atoms (including the diagonal, i.e., the self-energy);
    # all other pairs get a small dummy value to avoid divisions by zero
    eps = positions.new_tensor(torch.finfo(positions.dtype).eps)
    mask = real_pairs(setup.numbers, mask_diagonal=False)
    dist = torch.where(mask, storch.cdist(positions, p=2), eps)
    ab = torch.where(mask, born.unsqueeze(-1) * born.unsqueeze(-2), eps)
    mat = setup.keps * born_kernel[setup.kernel](dist, ab)

    # ALPB: shape correction for a finite dielectric constant
    if setup.apply_alpb_shape_correction:
        adet = get_adet(positions, setup.rvdw)
        correction = (
            setup.keps * setup.alpbet * adet.unsqueeze(-1).unsqueeze(-2)
        )
        mat = mat + correction

    return GeneralizedBornCache(mat=mat)


class GeneralizedBorn(Interaction):
    """
    Implicit solvation model for describing the interaction with a dielectric continuum.
    """

    kernel: str = context()
    """Interaction kernel."""

    alpbet: Tensor = child()
    """Finite dielectric constant correction."""

    keps: Tensor = child()
    """Dielectric function."""

    rvdw: Tensor = child()
    """Van der Waals radii of all atoms for the Born radii integration."""

    born_scale: Tensor | float = child(keep_dtype=True)
    """Scaling factor of the Born radii."""

    born_offset: Tensor | float = child(keep_dtype=True)
    """Offset of the Born radii."""

    @classmethod
    def create(
        cls,
        numbers: Tensor,
        dielectric_constant: Tensor | float | int,
        alpb: bool = DEFAULT_ALPB,
        kernel: str | None = None,
        born_scale: float | Tensor = DEFAULT_BORN_SCALE,
        born_offset: float | Tensor = DEFAULT_BORN_OFFSET,
        rvdw: Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> GeneralizedBorn:
        """
        Create the solvation model for ``numbers`` in a solvent with the
        given dielectric constant.
        """
        dd: DD = {
            "device": numbers.device if device is None else device,
            "dtype": get_default_dtype() if dtype is None else dtype,
        }
        eps = any_to_tensor(dielectric_constant, **dd)
        alpbet = alpha / eps if alpb else torch.tensor(0.0, **dd)
        return cls(
            kernel=(
                kernel if kernel is not None else ("p16" if alpb else "still")
            ),
            alpbet=alpbet,
            keps=(1 / eps - 1) / (1 + alpbet),
            rvdw=any_to_tensor(
                VDW_D3(**dd)[numbers] if rvdw is None else rvdw, **dd
            ),
            born_scale=born_scale,
            born_offset=born_offset,
        )

    # pylint: disable=unused-argument
    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> GeneralizedBornCache:
        """
        Create restart data for individual interactions.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

        Returns
        -------
        GeneralizedBornCache
            Cache object for the solvation model.

        Note
        ----
        If the :class:`.GeneralizedBorn` interaction is evaluated
        within the :class:`dxtb.components.InteractionList`, the
        :class:`dxtb.IndexHelper` will be passed as an argument, too. Hence,
        it is necessary to absorb the ``positions`` in the signature of the
        function.
        """
        if numbers is None:
            raise ValueError("Atomic numbers are required for cache.")
        if positions is None:
            raise ValueError("Atomic positions are required for cache.")

        return self.build_cache(self.get_setup(numbers, ihelp), positions)

    @override
    def get_setup(
        self, numbers: Tensor, ihelp: IndexHelper | None = None
    ) -> GeneralizedBornSetup:
        """
        Build the solvation setup, i.e., the data that depends only on the
        atomic numbers.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper | None, optional
            Index mapping for the basis set. Not used.

        Returns
        -------
        GeneralizedBornSetup
            Setup of the interaction.
        """
        return setup_generalized_born(self, numbers)

    @override
    def build_cache(
        self,
        setup: GeneralizedBornSetup,
        positions: Tensor | None,
        *,
        energy_only: bool = False,
    ) -> GeneralizedBornCache:
        """
        Build the Born radii and the Born matrix for one geometry.

        Parameters
        ----------
        setup : GeneralizedBornSetup
            Setup from :meth:`get_setup`.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        energy_only : bool, optional
            Not used; the cache is the same for energies and potentials.
            Defaults to ``False``.

        Returns
        -------
        GeneralizedBornCache
            Cache object for the solvation model.

        Raises
        ------
        ValueError
            No positions are given.
        """
        if positions is None:
            raise ValueError(
                "Positions are required for the GeneralizedBorn cache."
            )
        return build_generalized_born_cache(setup, positions)

    @override
    def get_monopole_atom_energy(
        self, cache: GeneralizedBornCache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the atom-resolved solvation energy.

        Parameters
        ----------
        cache : GeneralizedBornCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved solvation energy.
        """
        return 0.5 * qat * self.get_monopole_atom_potential(cache, qat)

    @override
    def get_monopole_atom_potential(
        self,
        cache: GeneralizedBornCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Calculate the atom-resolved solvation potential.

        Parameters
        ----------
        cache : GeneralizedBornCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved solvation potential.
        """
        return (cache.mat @ qat.unsqueeze(-1)).squeeze(-1)

    # TODO: Implement gradient before using solvation in SCF
    def get_atom_gradient(
        self,
        charges: Tensor,
        positions: Tensor,
        cache: GeneralizedBornCache,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        raise NotImplementedError("Solvation gradient not implemented")


def new_solvation(
    numbers: Tensor,
    par: Param | ParamModule,
    dielectric_constant: Tensor | float | int = 80.3,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> GeneralizedBorn | None:
    """
    Create new instance of the generalized Born solvation model.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
    par : Param | ParamModule
        Parametrization of an extended tight-binding (xTB) Method.

    Returns
    -------
    GeneralizedBorn | None
        Instance of the `GeneralizedBorn` class or ``None`` if no solvation model
        is used.
    """
    par = as_param_module(par, device=device, dtype=dtype)
    dd: DD = {"device": device, "dtype": dtype or par.dtype}

    if "solvation" not in par or par.is_none("solvation"):
        return None

    if par.is_none("solvation.alpb") or par.is_false("solvation.alpb"):
        return None

    if device is not None:
        if normalize_device(device) != numbers.device:
            raise DeviceError(
                f"Passed device ({device}) and device of electric field "
                f"({numbers.device}) do not match."
            )

    return GeneralizedBorn.create(
        numbers,
        dielectric_constant=any_to_tensor(dielectric_constant, **dd),
        alpb=par.get("solvation.alpb.alpb"),
        kernel=(
            None
            if par.is_none("solvation.alpb.kernel")
            else par.get("solvation.alpb.kernel")
        ),
        born_scale=par.get("solvation.alpb.born_scale"),
        born_offset=par.get("solvation.alpb.born_offset"),
        **dd,
    )
