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
"""GFN0-xTB H0 specification, core Hamiltonian, and model builders."""

from __future__ import annotations

from collections.abc import Collection
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc import Structure, storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import any_to_tensor, symmetrize
from tad_mctc.data import radii
from tad_mctc.ncoord import CNModel, erf_count
from tad_mctc.typing import DD, Tensor
from tad_mctc.units import EV2AU
from tad_multicharge.model.base import SolveMode
from tad_multicharge.model.eeq import EEQModel

from dxtb import IndexHelper, labels
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.constants import defaults
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.utils.tensors import structure_charge
from dxtb.config import Config, ConfigSCF

from .h0 import (
    _UNSET,
    ANGULAR_LABELS,
    PAD,
    H0Setup,
    _gather_common_h0,
    _resolve_h0_inputs,
    resolve_cn_cutoff,
)

if TYPE_CHECKING:
    from dxtb._src.calculators.model import Model

__all__ = [
    "build_gfn0_hcore",
    "gather_gfn0_hscale",
    "get_gfn0_cn_model",
    "get_gfn0_coordination_number",
    "get_gfn0_eeq_charges",
    "get_gfn0_selfenergy",
    "gfn0_components",
    "new_gfn0_model",
    "setup_gfn0_h0",
]


def gather_gfn0_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    """Build GFN0 shell-pair off-site scaling weighted by Slater exponents."""
    del valence
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

    zeta = par.get_elem_param(unique, "slater", pad_val=1).to(**dd)
    zi, zj = zeta.unsqueeze(-1), zeta.unsqueeze(-2)
    zweight = storch.safe_pow(
        2.0 * storch.safe_divide(storch.safe_sqrt(zi * zj), zi + zj), wexp
    )

    result = torch.ones((len(angular), len(angular)), **dd)
    for i, label_i in enumerate(angular_labels):
        for j, label_j in enumerate(angular_labels):
            key1, key2 = f"{label_i}{label_j}", f"{label_j}{label_i}"
            if key1 in shell:
                value = par.get(f"hamiltonian.xtb.shell.{key1}").to(**dd)
            elif key2 in shell:
                value = par.get(f"hamiltonian.xtb.shell.{key2}").to(**dd)
            elif PAD in (label_i, label_j):
                value = torch.tensor(1.0, **dd)
            else:
                raise KeyError(
                    f"GFN0 Hamiltonian: missing shell pair '{key1}'."
                )
            result[i, j] = value
    return result * zweight


def setup_gfn0_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """Gather composition-dependent GFN0-xTB H0 data and main EEQ model."""
    del cn
    _, dd = _resolve_h0_inputs(
        numbers,
        par,
        ihelp,
        device=device,
        dtype=dtype,
        expected_method="gfn0",
    )
    if par.is_none("eeq"):
        raise RuntimeError("GFN0 Hamiltonian requires EEQ parameters.")
    if par.get("eeq.cn") != "erf":
        raise ValueError("GFN0 Hamiltonian only supports erf CN.")

    common = _gather_common_h0(numbers, par, ihelp, dd=dd, element_pad=0)
    unique = common["unique"]
    valence = common["valence"]
    hscale = gather_gfn0_hscale(unique, ihelp, valence, par, dd)

    elements = (
        torch.arange(
            int(numbers.max().item()) + 1,
            dtype=numbers.dtype,
            device=numbers.device,
        )
        if numbers.numel()
        else torch.arange(1, dtype=numbers.dtype, device=numbers.device)
    )
    eeq = EEQModel(
        chi=par.get_elem_param(elements, "eeq_chi", pad_val=0).to(**dd),
        kcn=par.get_elem_param(elements, "eeq_kcn", pad_val=0).to(**dd),
        eta=par.get_elem_param(elements, "eeq_eta", pad_val=0).to(**dd),
        rad=par.get_elem_param(elements, "eeq_rad", pad_val=0).to(**dd),
    )

    return H0Setup(
        method="gfn0",
        ihelp=ihelp,
        hscale=hscale,
        cn=None,
        kq=par.get_elem_param(unique, "kq", pad_val=0).to(**dd) * EV2AU,
        kqat=par.get_elem_param(unique, "kqat", pad_val=0).to(**dd) * EV2AU,
        h0rad=par.get_elem_param(unique, "h0rad", pad_val=1).to(**dd),
        kdiff=par.get("hamiltonian.xtb.kdiff").to(**dd).clone(),
        enshell=par.get("hamiltonian.xtb.enshell").to(**dd).clone(),
        enscale4=par.get("hamiltonian.xtb.enscale4").to(**dd).clone(),
        eeq_model=eeq,
        cn_radii=radii.COV_D3(**dd).clone(),
        cn_cutoff=resolve_cn_cutoff(par.get("eeq.cutoff")),
        cn_max=par.get("eeq.cn_max").to(**dd).clone(),
        cn_kcn=par.get("eeq.kcn").to(**dd).clone(),
        **common,
    )


def get_gfn0_cn_model(setup: H0Setup) -> CNModel:
    """Construct the capped erf coordination-number model from ``setup``."""
    assert setup.cn_radii is not None and setup.cn_cutoff is not None
    assert setup.cn_max is not None and setup.cn_kcn is not None
    cutoff = (
        setup.cn_cutoff
        if isinstance(setup.cn_cutoff, float)
        else resolve_cn_cutoff(setup.cn_cutoff)
    )
    assert cutoff is not None
    return CNModel(
        count=partial(erf_count, kcn=setup.cn_kcn),
        cutoff=cutoff,
        cn_max=setup.cn_max,
        rcov=setup.cn_radii,
    )


def get_gfn0_coordination_number(setup: H0Setup, positions: Tensor) -> Tensor:
    """Evaluate capped GFN0 coordination numbers at ``positions``."""
    cn_model = get_gfn0_cn_model(setup)
    numbers = setup.numbers.expand(positions.shape[:-1])
    return cn_model(Structure(numbers=numbers, positions=positions))


def get_gfn0_eeq_charges(
    setup: H0Setup,
    positions: Tensor,
    charge: Tensor | float | int,
    cn: Tensor,
    *,
    solve_mode: SolveMode = "schur",
) -> Tensor:
    """Solve the coordinate-local main GFN0 EEQ model."""
    assert setup.eeq_model is not None
    total_charge = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )
    numbers = setup.numbers.expand(positions.shape[:-1])
    structure = Structure(
        numbers=numbers,
        positions=positions,
        charge=structure_charge(total_charge, numbers),
    )
    charges = setup.eeq_model.solve(structure, cn, solve_mode=solve_mode)
    assert isinstance(charges, Tensor)
    return charges


def get_gfn0_selfenergy(
    setup: H0Setup,
    cn: Tensor,
    charges: Tensor,
    *,
    ihelp: IndexHelper | None = None,
) -> Tensor:
    """Return environment-shifted GFN0 self-energies for every atom shell."""
    ih = setup.ihelp if ihelp is None else ihelp
    eps0 = ih.spread_ushell_to_shell(setup.selfenergy)
    kcn = ih.spread_ushell_to_shell(setup.kcn)
    kq = ih.spread_ushell_to_shell(setup.kq)
    shell_cn = ih.spread_atom_to_shell(cn)
    shell_q = ih.spread_atom_to_shell(charges)
    kqat = ih.spread_uspecies_to_atom(setup.kqat)
    shell_q2 = ih.spread_atom_to_shell(kqat * charges**2)
    return eps0 - kcn * shell_cn - kq * shell_q - shell_q2


def build_gfn0_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor | None = None,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the charge- and EEQ-dependent GFN0-xTB core Hamiltonian."""
    if charge is None:
        raise ValueError("Total molecular charge is required for GFN0 H0.")
    assert setup.enshell is not None and setup.enscale4 is not None
    assert setup.h0rad is not None and setup.kdiff is not None
    ih = setup.ihelp if ihelp is None else ihelp

    cn = get_gfn0_coordination_number(setup, positions)
    charges = get_gfn0_eeq_charges(setup, positions, charge, cn)
    selfenergy = get_gfn0_selfenergy(setup, cn, charges, ihelp=ih)

    atom_pairs = real_pairs(setup.numbers, mask_diagonal=True)
    shell_pairs = ih.spread_atom_to_shell(atom_pairs, dim=(-2, -1))
    zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

    distances = storch.cdist(positions, positions, p=2)
    h0rad = ih.spread_uspecies_to_atom(setup.h0rad)
    reduced = storch.safe_divide(
        distances, h0rad.unsqueeze(-1) + h0rad.unsqueeze(-2)
    )
    root_reduced = ih.spread_atom_to_shell(
        torch.where(atom_pairs, storch.safe_sqrt(reduced), zero),
        dim=(-2, -1),
    )
    shpoly = ih.spread_ushell_to_shell(setup.shpoly)
    distance_scale = (1.0 + shpoly.unsqueeze(-1) * root_reduced) * (
        1.0 + shpoly.unsqueeze(-2) * root_reduced
    )

    angular = ih.unique_angular.clamp(min=0)
    shell_en = setup.enshell[angular]
    enscale = 0.005 * (shell_en.unsqueeze(-1) + shell_en.unsqueeze(-2))
    enscale = ih.spread_ushell_to_shell(enscale, dim=(-2, -1))
    en = ih.spread_uspecies_to_shell(setup.en)
    den2 = (en.unsqueeze(-1) - en.unsqueeze(-2)) ** 2
    enpoly = 1.0 + enscale * den2 + setup.enscale4 * enscale * den2**2

    kpair = ih.spread_uspecies_to_shell(setup.kpair, dim=(-2, -1))
    hscale = ih.spread_ushell_to_shell(setup.hscale, dim=(-2, -1))
    scale = hscale * kpair * enpoly

    valence = ih.spread_ushell_to_shell(setup.valence)
    both_valence = valence.unsqueeze(-1) & valence.unsqueeze(-2)
    one_nonvalence = valence.unsqueeze(-1) ^ valence.unsqueeze(-2)
    scale = torch.where(
        both_valence,
        scale,
        torch.where(one_nonvalence, scale * setup.kdiff, zero),
    )

    average = 0.5 * (selfenergy.unsqueeze(-1) + selfenergy.unsqueeze(-2))
    shell_h0 = torch.where(shell_pairs, distance_scale * scale * average, zero)
    h0 = ih.spread_shell_to_orbital(shell_h0, dim=(-2, -1))
    if overlap is not None:
        h0 = h0 * overlap

    diagonal = ih.spread_shell_to_orbital(selfenergy)
    h0 = symmetrize(h0, force=True) + torch.diag_embed(diagonal)
    return h0, setup.refocc


def gfn0_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """Instantiate built-in classical and interaction components for GFN0-xTB."""
    exc = set(exclude)
    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    raw_cls = (
        None if {"all", "ies"} & exc else _cls.new_ies(numbers, par, **dd),
        (
            None
            if {"all", "disp"} & exc
            else _cls.new_dispersion(numbers, par, charge=c0, **dd)
        ),
        None if {"all", "rep"} & exc else _cls.new_repulsion(uniq, par, **dd),
        None if {"all", "srb"} & exc else _cls.new_srb(uniq, par, **dd),
    )
    return tuple(c for c in raw_cls if c is not None), ()


def new_gfn0_model(
    *,
    par: Param | ParamModule | None = None,
    config: Config | None = None,
    classical: tuple[Classical, ...] = (),
    interaction: tuple[Interaction, ...] = (),
    auto_int_level: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Model:
    """Create a GFN0-xTB :class:`~dxtb._src.calculators.model.Model`."""
    from dxtb import GFN0_XTB
    from dxtb._src.calculators.model import Model

    pm = as_param_module(
        GFN0_XTB if par is None else par, device=device, dtype=dtype
    )
    cfg = (
        Config(scf=ConfigSCF(method=labels.GFN0_XTB))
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
