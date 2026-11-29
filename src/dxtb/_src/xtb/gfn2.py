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
"""GFN2-xTB H0 specification and model builders."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc import storch
from tad_mctc.ncoord import CNModel, cn_gfn2
from tad_mctc.typing import DD, Tensor

from dxtb import IndexHelper, labels
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.components.interactions.dispersion import new_d4sc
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
    "gather_gfn2_hscale",
    "gfn2_components",
    "new_gfn2_model",
    "setup_gfn2_h0",
]


def gather_gfn2_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    """Build GFN2 shell-pair off-site scaling weighted by Slater exponents."""
    del valence
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

    zeta = par.get_elem_param(unique, "slater", pad_val=PAD).to(**dd)
    zi, zj = zeta.unsqueeze(-1), zeta.unsqueeze(-2)
    zmat = storch.safe_pow(
        2 * storch.safe_divide(storch.safe_sqrt(zi * zj), zi + zj), wexp
    )

    result = torch.ones((len(angular), len(angular)), **dd)
    for i, label_i in enumerate(angular_labels):
        for j, label_j in enumerate(angular_labels):
            key1, key2 = f"{label_i}{label_j}", f"{label_j}{label_i}"
            if key1 in shell:
                value = shell[key1].param.view(-1)[0].to(**dd)
            elif key2 in shell:
                value = shell[key2].param.view(-1)[0].to(**dd)
            elif PAD not in (label_i, label_j):
                key_ii, key_jj = f"{label_i}{label_i}", f"{label_j}{label_j}"
                if key_ii not in shell or key_jj not in shell:
                    raise KeyError(
                        f"GFN2 Core Hamiltonian: missing shell parameters '{key_ii}'/'{key_jj}'."
                    )
                value = 0.5 * (
                    shell[key_ii].param.view(-1)[0].to(**dd)
                    + shell[key_jj].param.view(-1)[0].to(**dd)
                )
            else:
                value = torch.tensor(1.0, **dd)
            result[i, j] = value * zmat[i, j]
    return result


def setup_gfn2_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """Gather composition-dependent GFN2-xTB H0 data."""
    _, dd = _resolve_h0_inputs(
        numbers,
        par,
        ihelp,
        device=device,
        dtype=dtype,
        expected_method="gfn2",
    )
    common = _gather_common_h0(
        numbers, par, ihelp, dd=dd, element_pad=PAD, all_valence=True
    )
    hscale = gather_gfn2_hscale(
        common["unique"], ihelp, common["valence"], par, dd
    )
    cn_fn = cn_gfn2 if cn is _UNSET else cn
    if isinstance(cn_fn, CNModel):
        cn_fn = cn_fn.to(**dd)
    return H0Setup(
        method="gfn2",
        ihelp=ihelp,
        hscale=hscale,
        cn=cn_fn,
        **common,
    )


def gfn2_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """Instantiate built-in classical and interaction components for GFN2-xTB."""
    exc = set(exclude)
    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    raw_cls = (
        (
            None
            if {"all", "disp"} & exc
            else _cls.new_dispersion(numbers, par, charge=c0, **dd)
        ),
        None if {"all", "rep"} & exc else _cls.new_repulsion(uniq, par, **dd),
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


def new_gfn2_model(
    *,
    par: Param | ParamModule | None = None,
    config: Config | None = None,
    classical: tuple[Classical, ...] = (),
    interaction: tuple[Interaction, ...] = (),
    auto_int_level: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Model:
    """Create a GFN2-xTB :class:`~dxtb._src.calculators.model.Model`."""
    from dxtb import GFN2_XTB
    from dxtb._src.calculators.model import Model

    pm = as_param_module(
        GFN2_XTB if par is None else par, device=device, dtype=dtype
    )
    cfg = (
        Config(scf=ConfigSCF(method=labels.GFN2_XTB))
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
