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

Core Hamiltonians (``H0``) and per-method component/model builders for
GFN0-xTB, GFN1-xTB, and GFN2-xTB.
"""

from __future__ import annotations

from collections.abc import Collection

import torch
from tad_mctc.typing import DD, Tensor

from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.components.interactions.dispersion import new_d4sc
from dxtb._src.constants import defaults
from dxtb._src.param import ParamModule

from .gfn0 import (
    build_gfn0_hcore,
    gather_gfn0_hscale,
    get_gfn0_cn_model,
    get_gfn0_coordination_number,
    get_gfn0_eeq_charges,
    get_gfn0_selfenergy,
    gfn0_components,
    new_gfn0_model,
    setup_gfn0_h0,
)
from .gfn1 import (
    gather_gfn1_hscale,
    gfn1_components,
    new_gfn1_model,
    setup_gfn1_h0,
)
from .gfn2 import (
    gather_gfn2_hscale,
    gfn2_components,
    new_gfn2_model,
    setup_gfn2_h0,
)
from .h0 import (
    H0Setup,
    build_eht_hcore,
    build_hcore,
    build_hcore_raw,
    gather_hscale,
    get_occupation,
    resolve_cn_cutoff,
    setup_h0,
)

__all__ = [
    "H0Setup",
    "assemble_xtb_components",
    "build_eht_hcore",
    "build_gfn0_hcore",
    "build_hcore",
    "build_hcore_raw",
    "gather_gfn0_hscale",
    "gather_gfn1_hscale",
    "gather_gfn2_hscale",
    "gather_hscale",
    "get_gfn0_cn_model",
    "get_gfn0_coordination_number",
    "get_gfn0_eeq_charges",
    "get_gfn0_selfenergy",
    "get_occupation",
    "gfn0_components",
    "gfn1_components",
    "gfn2_components",
    "new_gfn0_model",
    "new_gfn1_model",
    "new_gfn2_model",
    "resolve_cn_cutoff",
    "setup_gfn0_h0",
    "setup_gfn1_h0",
    "setup_gfn2_h0",
    "setup_h0",
]


def assemble_xtb_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """
    Build built-in classical and interaction components for ``par``.

    Dispatches to the dedicated GFN0/GFN1/GFN2 component builders when ``par``
    has standard method blocks, and falls back to generic active-block assembly
    for custom or hybrid parametrizations.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Differentiable xTB parametrization module.
    exclude : Collection[str], optional
        Component names to omit (e.g. ``"disp"``, ``"rep"``, ``"es2"``).
        Defaults to ``()``.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    tuple[tuple[Classical, ...], tuple[Interaction, ...]]
        Instantiated classical and self-consistent interaction components.
    """
    mname = (
        par.meta.name.casefold().replace("-xtb", "")
        if par.meta is not None and par.meta.name is not None
        else None
    )
    no_d4sc = par.is_none("dispersion.d4") or par.is_false("dispersion.d4.sc")
    if (
        mname == "gfn0"
        and no_d4sc
        and all(
            par.is_none(b)
            for b in ("charge", "thirdorder", "multipole", "halogen")
        )
    ):
        return gfn0_components(numbers, par, exclude=exclude, dd=dd)
    if (
        mname == "gfn1"
        and no_d4sc
        and all(par.is_none(b) for b in ("eeq", "multipole", "short_range"))
    ):
        return gfn1_components(numbers, par, exclude=exclude, dd=dd)
    if mname == "gfn2" and all(
        par.is_none(b) for b in ("eeq", "halogen", "short_range")
    ):
        return gfn2_components(numbers, par, exclude=exclude, dd=dd)

    exc = set(exclude)
    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    raw_cls = (
        None if {"all", "hal"} & exc else _cls.new_halogen(uniq, par, **dd),
        None if {"all", "ies"} & exc else _cls.new_ies(numbers, par, **dd),
        (
            None
            if {"all", "disp"} & exc
            else _cls.new_dispersion(numbers, par, charge=c0, **dd)
        ),
        None if {"all", "rep"} & exc else _cls.new_repulsion(uniq, par, **dd),
        None if {"all", "srb"} & exc else _cls.new_srb(uniq, par, **dd),
    )
    raw_int = (
        None if {"all", "es2"} & exc else _coul.new_es2(uniq, par, **dd),
        None if {"all", "aes2"} & exc else _coul.new_aes2(uniq, par, **dd),
        None if {"all", "es3"} & exc else _coul.new_es3(uniq, par, **dd),
        (
            None
            if {"all", "d4sc", "disp"} & exc
            else new_d4sc(numbers, par, **dd)
        ),
    )
    return (
        tuple(c for c in raw_cls if c is not None),
        tuple(i for i in raw_int if i is not None),
    )
