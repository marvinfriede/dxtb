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
"""Shared H0 PyTree container, EHT core-Hamiltonian builder, and dispatchers."""

from __future__ import annotations

from typing import Any, Callable

import torch
from tad_mctc import Structure, storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import symmetrize
from tad_mctc.data.radii import ATOMIC_RADII
from tad_mctc.ncoord import CNModel
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import DD, Tensor
from tad_mctc.units import EV2AU
from tad_multicharge.model.eeq import EEQModel

from dxtb import IndexHelper
from dxtb._src.param import ParamModule
from dxtb._src.utils.tensors import normalize_device

__all__ = [
    "ANGULAR_LABELS",
    "H0Setup",
    "PAD",
    "build_eht_hcore",
    "build_hcore",
    "build_hcore_raw",
    "gather_hscale",
    "get_occupation",
    "resolve_cn_cutoff",
    "setup_h0",
]

PAD = -1
_UNSET = object()
ANGULAR_LABELS: dict[int, str] = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}


def resolve_cn_cutoff(cutoff: Tensor | float | int | None) -> float | None:
    """Resolve an optional coordination-number cutoff to a static Python float."""
    if cutoff is None:
        return None
    if isinstance(cutoff, Tensor):
        if cutoff.ndim != 0 and cutoff.numel() != 1:
            raise ValueError(
                "H0 coordination-number cutoff must be a scalar value."
            )
        return float(cutoff.detach())
    if isinstance(cutoff, (int, float)) and not isinstance(cutoff, bool):
        return float(cutoff)
    raise TypeError(
        "H0 coordination-number cutoff must be a scalar float or Tensor, "
        f"got {type(cutoff).__name__}."
    )


class H0Setup(Node):
    """Immutable PyTree H0 container gathered from one composition and parametrization."""

    method: str = context()
    cn_cutoff: float | None = context(default=None)

    numbers: Tensor = child(keep_dtype=True)
    unique: Tensor = child(keep_dtype=True)
    ihelp: IndexHelper = child(keep_dtype=True)
    hscale: Tensor = child()
    kcn: Tensor = child()
    kpair: Tensor = child()
    refocc: Tensor = child()
    selfenergy: Tensor = child()
    shpoly: Tensor = child()
    valence: Tensor = child(keep_dtype=True)
    en: Tensor = child()
    enscale: Tensor = child()
    rad: Tensor = child()
    cn: CNModel | Callable[[Tensor, Tensor], Tensor] | None = child(
        default=None
    )
    kq: Tensor | None = child(default=None)
    kqat: Tensor | None = child(default=None)
    h0rad: Tensor | None = child(default=None)
    kdiff: Tensor | None = child(default=None)
    enshell: Tensor | None = child(default=None)
    enscale4: Tensor | None = child(default=None)
    eeq_model: EEQModel | None = child(default=None)
    cn_radii: Tensor | None = child(default=None)
    cn_max: Tensor | None = child(default=None)
    cn_kcn: Tensor | None = child(default=None)

    def _normalize(self) -> dict[str, object]:
        cutoff = resolve_cn_cutoff(self.cn_cutoff)
        return {} if cutoff == self.cn_cutoff else {"cn_cutoff": cutoff}


def get_occupation(
    setup: H0Setup,
    *,
    ihelp: IndexHelper | None = None,
) -> Tensor:
    """Return reference occupation numbers distributed across atomic orbitals."""
    ih = setup.ihelp if ihelp is None else ihelp
    refocc = ih.spread_ushell_to_orbital(setup.refocc)
    orb_per_shell = ih.spread_shell_to_orbital(ih.orbitals_per_shell)
    zero = torch.zeros((), device=setup.refocc.device, dtype=setup.refocc.dtype)
    return torch.where(orb_per_shell != 0, refocc / orb_per_shell, zero)


def _resolve_h0_inputs(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    expected_method: str | None = None,
) -> tuple[str, DD]:
    """Validate H0 setup inputs and resolve method name and target ``dd``."""
    target_device = normalize_device(
        numbers.device if device is None else device
    )
    if (
        normalize_device(numbers.device) != target_device
        or normalize_device(ihelp.device) != target_device
    ):
        raise ValueError("All input tensors must be on the same device")
    if not isinstance(par, ParamModule):
        raise TypeError(
            f"setup_h0 requires a ParamModule instance, got {type(par).__name__}."
        )
    if par.is_none("meta.name"):
        raise ValueError("The parametrization must specify a method name.")
    assert par.meta is not None and par.meta.name is not None
    name = par.meta.name.casefold().replace("-xtb", "")
    if name not in ("gfn0", "gfn1", "gfn2"):
        raise ValueError(f"Unsupported Hamiltonian type: {par.meta.name}")
    if expected_method is not None and name != expected_method:
        raise ValueError(
            f"Expected {expected_method.upper()}-xTB parametrization, got {par.meta.name}."
        )
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    assert target_device is not None
    dd: DD = {
        "device": target_device,
        "dtype": par.dtype if dtype is None else dtype,
    }
    return name, dd


def _gather_common_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    dd: DD,
    element_pad: int = PAD,
    all_valence: bool = False,
) -> dict[str, Tensor]:
    """Gather element and pair H0 tables shared across GFN0/GFN1/GFN2."""
    unique = torch.unique(numbers)
    target_device = dd["device"]

    rad = ATOMIC_RADII(**dd)[unique].clone()
    en = par.get_elem_param(unique, "en", pad_val=PAD).to(**dd)
    enscale = (
        torch.tensor(0.0, **dd)
        if par.is_none("hamiltonian.xtb.enscale")
        else par.get("hamiltonian.xtb.enscale").to(**dd).clone()
    )
    valence = (
        torch.ones(
            len(ihelp.unique_angular), device=target_device, dtype=torch.bool
        )
        if all_valence
        else par.get_elem_valence(unique, pad_val=PAD).to(device=target_device)
    )
    kcn = par.get_elem_param(unique, "kcn", pad_val=element_pad).to(**dd)
    selfenergy = par.get_elem_param(unique, "levels", pad_val=element_pad).to(
        **dd
    )
    shpoly = par.get_elem_param(unique, "shpoly", pad_val=PAD).to(**dd)
    refocc = par.get_elem_param(unique, "refocc", pad_val=PAD).to(**dd)

    # Extract atomic numbers individually so setup works under GradTrackingTensor.
    kpair = par.get_pair_param([int(num) for num in unique]).to(**dd)

    return {
        "numbers": numbers.clone(),
        "unique": unique.clone(),
        "rad": rad,
        "en": en.clone(),
        "enscale": enscale,
        "valence": valence.clone(),
        "kcn": kcn * EV2AU,
        "selfenergy": selfenergy * EV2AU,
        "shpoly": shpoly.clone(),
        "refocc": refocc.clone(),
        "kpair": kpair,
    }


def gather_hscale(
    method: str,
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    """Dispatch shell-pair off-site scaling ``hscale`` to the per-method builder."""
    if method == "gfn0":
        from .gfn0 import gather_gfn0_hscale

        return gather_gfn0_hscale(unique, ihelp, valence, par, dd)
    if method == "gfn1":
        from .gfn1 import gather_gfn1_hscale

        return gather_gfn1_hscale(unique, ihelp, valence, par, dd)
    if method == "gfn2":
        from .gfn2 import gather_gfn2_hscale

        return gather_gfn2_hscale(unique, ihelp, valence, par, dd)
    raise ValueError(f"Unsupported H0 method '{method}'.")


def setup_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """Gather all composition-dependent data needed to build H0."""
    name, dd = _resolve_h0_inputs(
        numbers, par, ihelp, device=device, dtype=dtype
    )
    if name == "gfn0":
        from .gfn0 import setup_gfn0_h0

        return setup_gfn0_h0(
            numbers, par, ihelp, device=dd["device"], dtype=dd["dtype"], cn=cn
        )
    if name == "gfn1":
        from .gfn1 import setup_gfn1_h0

        return setup_gfn1_h0(
            numbers, par, ihelp, device=dd["device"], dtype=dd["dtype"], cn=cn
        )
    from .gfn2 import setup_gfn2_h0

    return setup_gfn2_h0(
        numbers, par, ihelp, device=dd["device"], dtype=dd["dtype"], cn=cn
    )


def build_eht_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the shared GFN1/GFN2 extended-Hueckel H0 matrix and reference occupations."""
    ih = setup.ihelp if ihelp is None else ihelp
    atom_mask = real_pairs(setup.numbers, mask_diagonal=True)
    shell_mask = real_pairs(
        ih.spread_atom_to_shell(setup.numbers), mask_diagonal=False
    )
    shell_diagonal = ih.spread_atom_to_shell(atom_mask, dim=(-2, -1))
    zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

    if setup.cn is None:
        cn = torch.zeros_like(
            setup.numbers, device=positions.device, dtype=positions.dtype
        )
    elif isinstance(setup.cn, CNModel):
        cn = setup.cn(
            Structure(
                numbers=setup.numbers.expand(positions.shape[:-1]),
                positions=positions,
            )
        )
    else:
        cn = setup.cn(setup.numbers, positions)

    kcn = ih.spread_ushell_to_shell(setup.kcn)
    selfenergy = ih.spread_ushell_to_shell(
        setup.selfenergy
    ) - kcn * ih.spread_atom_to_shell(cn)

    distances = storch.cdist(positions, positions, p=2)
    rad = ih.spread_uspecies_to_atom(setup.rad)
    rr = storch.safe_divide(distances, rad.unsqueeze(-1) + rad.unsqueeze(-2))
    rr_shell = ih.spread_atom_to_shell(
        torch.where(atom_mask, storch.safe_sqrt(rr), zero), (-2, -1)
    )

    shpoly = ih.spread_ushell_to_shell(setup.shpoly)
    var_pi = (1.0 + shpoly.unsqueeze(-1) * rr_shell) * (
        1.0 + shpoly.unsqueeze(-2) * rr_shell
    )

    en = ih.spread_uspecies_to_shell(setup.en)
    var_x = torch.where(
        shell_diagonal,
        1.0
        + setup.enscale * torch.pow(en.unsqueeze(-1) - en.unsqueeze(-2), 2.0),
        zero,
    )

    kpair = ih.spread_uspecies_to_shell(setup.kpair, dim=(-2, -1))
    hscale = ih.spread_ushell_to_shell(setup.hscale, dim=(-2, -1))
    valence = ih.spread_ushell_to_shell(setup.valence)
    var_k = torch.where(
        valence.unsqueeze(-1) * valence.unsqueeze(-2),
        hscale * kpair * var_x,
        hscale,
    )

    var_h = torch.where(
        shell_mask,
        0.5 * (selfenergy.unsqueeze(-1) + selfenergy.unsqueeze(-2)),
        zero,
    )
    hcore = ih.spread_shell_to_orbital(
        torch.where(shell_diagonal, var_pi * var_k * var_h, var_h),
        dim=(-2, -1),
    )
    if overlap is not None:
        hcore = hcore * overlap
    return symmetrize(hcore, force=True), setup.refocc


def build_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the overlap-weighted H0 matrix and return reference occupations."""
    if setup.method == "gfn0":
        from .gfn0 import build_gfn0_hcore

        return build_gfn0_hcore(
            setup, positions, overlap, charge=charge, ihelp=ihelp
        )
    return build_eht_hcore(setup, positions, overlap, ihelp=ihelp)


def build_hcore_raw(
    setup: H0Setup,
    positions: Tensor,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the pre-overlap H0 matrix and return reference occupations."""
    if setup.method == "gfn0":
        from .gfn0 import build_gfn0_hcore

        return build_gfn0_hcore(
            setup, positions, None, charge=charge, ihelp=ihelp
        )
    return build_eht_hcore(setup, positions, None, ihelp=ihelp)
