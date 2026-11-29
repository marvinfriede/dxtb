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
Dispersion: D3
==============

The DFT-D3 dispersion model.

The numbers-dependent data is gathered once into a :class:`DispersionD3Setup`
(:func:`setup_dispersion_d3`); :func:`dispersion_d3_energy` then evaluates the
energy for given positions with the D3 functions of :mod:`tad_dftd`.
"""

from __future__ import annotations

import tad_dftd as d3
import torch
from tad_mctc.data import radii
from tad_mctc.ncoord import exp_count
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper
from dxtb._src.typing import Any, CountingFunction, Tensor, override

from .base import Dispersion

__all__ = [
    "LABEL_DISPERSIOND3",
    "DispersionD3",
    "DispersionD3Setup",
    "dispersion_d3_energy",
    "setup_dispersion_d3",
]

# dxtb's D3 cutoffs from before the move to tad_dftd, whose defaults differ
# (40 bohr for the coordination number, 60/40 bohr for two-/three-body).
_DXTB_D3_CN_CUTOFF = 25.0
_DXTB_D3_DISPERSION_CUTOFF = 50.0


LABEL_DISPERSIOND3 = "DispersionD3"
"""Label for the :class:`.DispersionD3` component, coinciding with the class name."""


class DispersionD3Setup(Node):
    """
    Numbers-dependent data of the D3 dispersion.

    The dispersion parameters (a1, a2, ...) are given in the constructor of
    the component and copied into the setup.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    param: dict[str, Tensor] = child()
    """Dispersion parameters."""

    ref: d3.reference.Reference = child()
    """Reference C6 coefficients and coordination numbers."""

    rcov: Tensor = child()
    """Covalent radii of all atoms (shape: ``(..., nat)``)."""

    rvdw: Tensor = child()
    """Van der Waals radii of all atom pairs (shape: ``(..., nat, nat)``)."""

    r4r2: Tensor = child()
    """Expectation values r4/r2 of all atoms (shape: ``(..., nat)``)."""

    cutoff: Tensor = child()
    """Real space cutoff of the coordination number."""

    counting_function: CountingFunction = context()
    """Counting function of the coordination number."""

    weighting_function: d3.typing.WeightingFunction = context()
    """Weighting function of the reference C6 coefficients."""

    damping_function: d3.typing.DampingFunction = context()
    """Damping function of the dispersion energy."""


def setup_dispersion_d3(
    dispersion: DispersionD3, numbers: Tensor, **kwargs: Any
) -> DispersionD3Setup:
    """
    Gather the numbers-dependent data for the energy calculation.

    Parameters
    ----------
    dispersion : DispersionD3
        D3 dispersion component.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    **kwargs : Any
        Optional replacements of the defaults: ``ref`` (reference C6
        coefficients), ``rcov``, ``rvdw``, ``r4r2``, ``cutoff`` (of the
        coordination number), ``counting_function``, ``weighting_function``,
        and ``damping_function``.

    Returns
    -------
    DispersionD3Setup
        Setup for the D3 dispersion.
    """
    dd = dispersion.dd

    ref = kwargs.pop("ref", None)
    if ref is None:
        ref = d3.reference.Reference.load(**dd)

    rcov = kwargs.pop("rcov", None)
    if rcov is None:
        rcov = radii.COV_D3(**dd)[numbers]

    rvdw = kwargs.pop("rvdw", None)
    if rvdw is None:
        rvdw = radii.VDW_PAIRWISE(**dd)[
            numbers.unsqueeze(-1), numbers.unsqueeze(-2)
        ]

    r4r2 = kwargs.pop("r4r2", None)
    if r4r2 is None:
        r4r2 = d3.data.R4R2(**dd)[numbers]

    cutoff = kwargs.pop("cutoff", None)
    if cutoff is None:
        cutoff = torch.tensor(_DXTB_D3_CN_CUTOFF, **dd)

    counting_function = kwargs.pop("counting_function", exp_count)
    weighting_function = kwargs.pop(
        "weighting_function", d3.model.gaussian_weight
    )
    damping_function = kwargs.pop(
        "damping_function", d3.damping.rational_damping
    )

    return DispersionD3Setup(
        numbers=numbers,
        param={key: value.clone() for key, value in dispersion.param.items()},
        ref=ref.to(**dd),
        rcov=rcov.to(**dd),
        rvdw=rvdw.to(**dd),
        r4r2=r4r2.to(**dd),
        cutoff=cutoff.to(**dd),
        counting_function=counting_function,
        weighting_function=weighting_function,
        damping_function=damping_function,
    )


def dispersion_d3_energy(setup: DispersionD3Setup, positions: Tensor) -> Tensor:
    """
    Calculate the atomwise D3 dispersion energy.

    Parameters
    ----------
    setup : DispersionD3Setup
        Numbers-dependent data of the D3 dispersion.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Atomwise D3 dispersion energy (shape: ``(..., nat)``).
    """
    # The numbers get the batch dimensions of the positions by adding zeros.
    # Under vmap, this also gives them the mapped axis, which the vmap rule of
    # the atomic C6 coefficients requires (`expand` would not).
    numbers = setup.numbers + torch.zeros_like(
        positions[..., 0], dtype=setup.numbers.dtype
    )

    cn = d3.ncoord.coordination_number(
        numbers,
        positions,
        counting_function=setup.counting_function,
        rcov=setup.rcov,
        cutoff=setup.cutoff,
    )

    # C6 coefficients from the CN-weighted reference coefficients
    weights = d3.model.weight_references(
        numbers, cn, setup.ref, setup.weighting_function
    )
    c6 = d3.model.atomic_c6(numbers, weights, setup.ref)

    return d3.disp.dispersion(
        numbers,
        positions,
        setup.param,
        c6,
        setup.rvdw,
        setup.r4r2,
        setup.damping_function,
        cutoff=d3.Cutoff(
            disp2=_DXTB_D3_DISPERSION_CUTOFF,
            disp3=_DXTB_D3_DISPERSION_CUTOFF,
        ),
    )


class DispersionD3(Dispersion):
    """
    Representation of the DFT-D3(BJ) dispersion correction
    (:class:`.DispersionD3`).
    """

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **kwargs: Any
    ) -> DispersionD3Setup:
        """
        Obtain cache for storage of settings.

        Settings can be passed as ``kwargs``; see :func:`setup_dispersion_d3`
        for the available options.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper | None, optional
            Helper class for indexing (not used).

        Returns
        -------
        DispersionD3Setup
            Setup for the D3 dispersion.
        """
        return setup_dispersion_d3(self, numbers, **kwargs)

    @override
    def get_energy(
        self, positions: Tensor, cache: DispersionD3Setup, **kwargs: Any
    ) -> Tensor:
        """
        Get D3 dispersion energy.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : DispersionD3Setup
            Setup for the D3 dispersion.

        Returns
        -------
        Tensor
            Atom-resolved D3 dispersion energy.
        """
        if not isinstance(cache, DispersionD3Setup):
            raise TypeError(
                f"Cache in {self.label} is not of type 'DispersionD3Setup'."
            )
        return dispersion_d3_energy(cache, positions)
