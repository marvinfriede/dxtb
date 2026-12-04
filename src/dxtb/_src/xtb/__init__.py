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
xTB Hamiltonians
================

Core Hamiltonians (``H0``) and model builders for GFN0-xTB, GFN1-xTB, and
GFN2-xTB, following the layout of tblite: :mod:`.h0` holds the shared H0 data
and the extended-Hueckel Hamiltonian, and :mod:`.gfn0`, :mod:`.gfn1`, and
:mod:`.gfn2` the method-specific parts. Each H0 setup builds its own core
Hamiltonian (:meth:`.H0Setup.hcore`). This module selects the H0 setup of the
method and assembles the components of a parametrization.
"""

from __future__ import annotations

from collections.abc import Collection

import torch
from tad_mctc.typing import DD, Tensor

from dxtb import IndexHelper
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.components.interactions.dispersion import new_d4sc
from dxtb._src.constants import defaults
from dxtb._src.param import ParamModule

from .gfn0 import (
    GFN0H0Setup,
    _setup_gfn0_h0,
    gather_gfn0_hscale,
    get_gfn0_cn_model,
    get_gfn0_coordination_number,
    get_gfn0_eeq_charges,
    get_gfn0_selfenergy,
    setup_gfn0_h0,
)
from .gfn1 import _setup_gfn1_h0, gather_gfn1_hscale, setup_gfn1_h0
from .gfn2 import _setup_gfn2_h0, gather_gfn2_hscale, setup_gfn2_h0
from .h0 import (
    H0Setup,
    _validate_h0_inputs,
    get_method,
    setup_refocc,
)

__all__ = [
    "GFN0H0Setup",
    "H0Setup",
    "assemble_xtb_components",
    "gather_gfn0_hscale",
    "gather_gfn1_hscale",
    "gather_gfn2_hscale",
    "get_gfn0_cn_model",
    "get_gfn0_coordination_number",
    "get_gfn0_eeq_charges",
    "get_gfn0_selfenergy",
    "get_method",
    "setup_gfn0_h0",
    "setup_gfn1_h0",
    "setup_gfn2_h0",
    "setup_h0",
    "setup_refocc",
]


_SETUP_H0 = {
    "gfn0": _setup_gfn0_h0,
    "gfn1": _setup_gfn1_h0,
    "gfn2": _setup_gfn2_h0,
}
"""H0 setup of each xTB method."""


def setup_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> H0Setup:
    """
    Gather all composition-dependent data needed to build H0.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Differentiable xTB parametrization module.
    ihelp : IndexHelper
        Helper class for indexing.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.

    Returns
    -------
    H0Setup
        Composition-dependent H0 container for the method specified in ``par``.
    """
    dd, method = _validate_h0_inputs(
        None, numbers, par, ihelp, device=device, dtype=dtype
    )
    factory = _SETUP_H0.get(method)
    if factory is None:
        raise ValueError(
            f"Unsupported Hamiltonian type: {par.meta.name}"  # type: ignore[union-attr]
        )
    return factory(numbers, par, ihelp, dd)


def assemble_xtb_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """
    Build the built-in classical and interaction components for ``par``.

    Every factory returns ``None`` if the parametrization has no parameters
    for its component. Hence, the parametrization alone selects the
    components, e.g., GFN1-xTB gives the halogen bond correction, dispersion,
    and repulsion, and ES2 and ES3. This also covers custom and hybrid
    parametrizations.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Differentiable xTB parametrization module.
    exclude : Collection[str], optional
        Component names to omit (``"hal"``, ``"ies"``, ``"disp"``, ``"rep"``,
        ``"srb"``, ``"es2"``, ``"aes2"``, ``"es3"``, ``"d4sc"``, or ``"all"``).
        ``"disp"`` also omits the self-consistent D4 dispersion. Defaults to
        ``()``.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    tuple[tuple[Classical, ...], tuple[Interaction, ...]]
        Instantiated classical and self-consistent interaction components.
    """
    exc = set(exclude)

    def use(*names: str) -> bool:
        return not exc.intersection(("all", *names))

    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    classicals = (
        _cls.new_halogen(uniq, par, **dd) if use("hal") else None,
        _cls.new_ies(numbers, par, **dd) if use("ies") else None,
        (
            _cls.new_dispersion(numbers, par, charge=c0, **dd)
            if use("disp")
            else None
        ),
        _cls.new_repulsion(uniq, par, **dd) if use("rep") else None,
        _cls.new_srb(uniq, par, **dd) if use("srb") else None,
    )
    interactions = (
        _coul.new_es2(uniq, par, **dd) if use("es2") else None,
        _coul.new_aes2(uniq, par, **dd) if use("aes2") else None,
        _coul.new_es3(uniq, par, **dd) if use("es3") else None,
        new_d4sc(numbers, par, **dd) if use("d4sc", "disp") else None,
    )
    return (
        tuple(c for c in classicals if c is not None),
        tuple(i for i in interactions if i is not None),
    )
