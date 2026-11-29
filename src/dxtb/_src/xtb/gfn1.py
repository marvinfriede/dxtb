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
"""GFN1-xTB H0 specification and model builders."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc.ncoord import CNModel, cn_d3
from tad_mctc.typing import DD, Tensor

from dxtb import IndexHelper, labels
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.constants import defaults
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb.config import Config, ConfigSCF

from .h0 import (
    _UNSET,
    ANGULAR_LABELS,
    PAD,
    H0Setup,
    _gather_common_h0,
    _resolve_h0_inputs,
)

if TYPE_CHECKING:
    from dxtb._src.calculators.model import Model

__all__ = [
    "gather_gfn1_hscale",
    "gfn1_components",
    "new_gfn1_model",
    "setup_gfn1_h0",
]


def gather_gfn1_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    """Build GFN1 shell-pair off-site scaling factor ``hscale``."""
    del unique
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    kpol = par.get("hamiltonian.xtb.kpol").to(**dd)

    kii: list[Tensor] = []
    for i, label in enumerate(angular_labels):
        if valence[i] == 0:
            kii.append(kpol)
        elif f"{label}{label}" in shell:
            kii.append(shell[f"{label}{label}"].param.view(-1)[0].to(**dd))
        else:
            kii.append(torch.tensor(1.0, **dd))

    result = torch.empty((len(angular), len(angular)), **dd)
    for i in range(len(angular)):
        for j in range(i + 1):
            if valence[i] == 1 and valence[j] == 1:
                key1 = f"{angular_labels[i]}{angular_labels[j]}"
                key2 = f"{angular_labels[j]}{angular_labels[i]}"
                if key1 in shell:
                    value = shell[key1].param.view(-1)[0].to(**dd)
                elif key2 in shell:
                    value = shell[key2].param.view(-1)[0].to(**dd)
                else:
                    value = (kii[i] + kii[j]) / 2.0
            else:
                value = (kii[i] + kii[j]) / 2.0
            result[i, j] = value
            result[j, i] = value
    return result


def setup_gfn1_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """Gather composition-dependent GFN1-xTB H0 data."""
    _, dd = _resolve_h0_inputs(
        numbers,
        par,
        ihelp,
        device=device,
        dtype=dtype,
        expected_method="gfn1",
    )
    common = _gather_common_h0(numbers, par, ihelp, dd=dd, element_pad=PAD)
    hscale = gather_gfn1_hscale(
        common["unique"], ihelp, common["valence"], par, dd
    )
    cn_fn = cn_d3 if cn is _UNSET else cn
    if isinstance(cn_fn, CNModel):
        cn_fn = cn_fn.to(**dd)
    return H0Setup(
        method="gfn1",
        ihelp=ihelp,
        hscale=hscale,
        cn=cn_fn,
        **common,
    )


def gfn1_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """Instantiate built-in classical and interaction components for GFN1-xTB."""
    exc = set(exclude)
    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    raw_cls = (
        None if {"all", "hal"} & exc else _cls.new_halogen(uniq, par, **dd),
        (
            None
            if {"all", "disp"} & exc
            else _cls.new_dispersion(numbers, par, charge=c0, **dd)
        ),
        None if {"all", "rep"} & exc else _cls.new_repulsion(uniq, par, **dd),
    )
    raw_int = (
        None if {"all", "es2"} & exc else _coul.new_es2(uniq, par, **dd),
        None if {"all", "es3"} & exc else _coul.new_es3(uniq, par, **dd),
    )
    return (
        tuple(c for c in raw_cls if c is not None),
        tuple(i for i in raw_int if i is not None),
    )


def new_gfn1_model(
    *,
    par: Param | ParamModule | None = None,
    config: Config | None = None,
    classical: tuple[Classical, ...] = (),
    interaction: tuple[Interaction, ...] = (),
    auto_int_level: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Model:
    """Create a GFN1-xTB :class:`~dxtb._src.calculators.model.Model`."""
    from dxtb import GFN1_XTB
    from dxtb._src.calculators.model import Model

    pm = as_param_module(
        GFN1_XTB if par is None else par, device=device, dtype=dtype
    )
    cfg = (
        Config(scf=ConfigSCF(method=labels.GFN1_XTB))
        if config is None
        else config
    )
    return Model(
        par=pm,
        config=cfg,
        classical=classical,
        interaction=interaction,
        auto_int_level=auto_int_level,
    )
