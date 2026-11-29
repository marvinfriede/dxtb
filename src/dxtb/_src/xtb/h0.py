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
"""Composition-dependent H0 data and pure core-Hamiltonian builders."""

from __future__ import annotations

from functools import partial
from typing import Callable

import torch
from tad_mctc import Structure, storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import any_to_tensor, symmetrize
from tad_mctc.data import radii
from tad_mctc.data.radii import ATOMIC_RADII
from tad_mctc.ncoord import CNModel, cn_d3, cn_gfn2, erf_count
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import Tensor
from tad_mctc.units import EV2AU
from tad_multicharge.model.eeq import EEQModel

from dxtb import IndexHelper
from dxtb._src.param import ParamModule
from dxtb._src.utils.tensors import normalize_device, structure_charge

__all__ = [
    "H0Setup",
    "build_hcore",
    "build_hcore_raw",
    "gather_hscale",
    "setup_h0",
]

PAD = -1


def _resolve_cn_cutoff(cutoff: Tensor | float | int | None) -> float | None:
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
    """Immutable PyTree-compatible H0 data gathered from one composition and parametrization."""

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
        cutoff = _resolve_cn_cutoff(self.cn_cutoff)
        return {} if cutoff == self.cn_cutoff else {"cn_cutoff": cutoff}


def gather_hscale(
    method: str,
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: dict,
) -> Tensor:
    """Obtain the shell-pair off-site scaling factor for the Hamiltonian."""
    angular = ihelp.unique_angular
    labels = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}
    angular_labels = [labels.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")

    if method == "gfn1":
        kpol = par.get("hamiltonian.xtb.kpol").to(**dd)

        # precompute kii values outside loop (slightly faster)
        kii: list[Tensor] = []
        for i, label in enumerate(angular_labels):
            # For non-valence shells, use kpol
            if valence[i] == 0:
                kii.append(kpol)
            elif f"{label}{label}" in shell:
                # Use view(-1)[0] to keep the value as a tensor.
                kii.append(shell[f"{label}{label}"].param.view(-1)[0].to(**dd))
            else:
                kii.append(torch.tensor(1.0, **dd))

        result = torch.empty((len(angular), len(angular)), **dd)
        for i in range(len(angular)):
            for j in range(i + 1):
                # only if both belong to the valence shell,
                # we will read from the parametrization
                if valence[i] == 1 and valence[j] == 1:
                    # check both "sp" and "ps"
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

                # Assign symmetrically.
                result[i, j] = value
                result[j, i] = value
        return result

    if method == "gfn2":
        wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

        # ----------------------
        # Eq.37: Y(z^A_l, z^B_m)
        # ----------------------
        zeta = par.get_elem_param(unique, "slater", pad_val=PAD).to(**dd)
        zi, zj = zeta.unsqueeze(-1), zeta.unsqueeze(-2)
        zmat = storch.safe_pow(
            2 * storch.safe_divide(storch.safe_sqrt(zi * zj), zi + zj), wexp
        )

        result = torch.ones((len(angular), len(angular)), **dd)
        for i, label_i in enumerate(angular_labels):
            for j, label_j in enumerate(angular_labels):
                key1, key2 = f"{label_i}{label_j}", f"{label_j}{label_i}"

                # Since the parametrization only contains "sp" (not "ps"),
                # we need to check both.
                # For some reason, the parametrization does not contain "sp"
                # or "ps", although the value is calculated from "ss" and "pp",
                # and hence, always the same. The paper, however, specifically
                # mentions this.
                # tblite: xtb/gfn2.f90::new_gfn2_h0spec
                if key1 in shell:
                    value = shell[key1].param.view(-1)[0].to(**dd)
                elif key2 in shell:
                    value = shell[key2].param.view(-1)[0].to(**dd)
                elif PAD not in (label_i, label_j):
                    key_ii, key_jj = (
                        f"{label_i}{label_i}",
                        f"{label_j}{label_j}",
                    )
                    if key_ii not in shell or key_jj not in shell:
                        raise KeyError(
                            f"GFN2 Core Hamiltonian: missing shell parameters '{key_ii}'/'{key_jj}'."
                        )
                    value = 0.5 * (
                        shell[key_ii].param.view(-1)[0].to(**dd)
                        + shell[key_jj].param.view(-1)[0].to(**dd)
                    )
                else:
                    value = torch.tensor(1.0, **dd)  # dummy for padding
                result[i, j] = value * zmat[i, j]
        return result

    if method == "gfn0":
        wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

        # --------------------------------------------
        # Eq.10 (GFN0) / Eq.37 (GFN2): Y(z^A_l, z^B_m)
        # --------------------------------------------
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

    raise ValueError(f"Unsupported H0 method '{method}'.")


def setup_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: CNModel | Callable[[Tensor, Tensor], Tensor] | None = None,
) -> H0Setup:
    """Gather all composition-dependent data needed to build H0."""
    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    if numbers.device != target_device or ihelp.device != target_device:
        raise ValueError("All input tensors must be on the same device")
    if not isinstance(par, ParamModule):
        raise TypeError(
            f"setup_h0 requires a ParamModule instance, got {type(par).__name__}."
        )
    if par.is_none("meta.name"):
        raise ValueError("The parametrization must specify a method name.")
    assert par.meta is not None
    name = par.meta.name.casefold().replace("-xtb", "")
    if name not in ("gfn0", "gfn1", "gfn2"):
        raise ValueError(f"Unsupported Hamiltonian type: {par.meta.name}")
    dd = {
        "device": target_device,
        "dtype": par.dtype if dtype is None else dtype,
    }
    unique = torch.unique(numbers)
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    # Initialize Hamiltonian parameters

    # atom-resolved parameters
    rad = ATOMIC_RADII(**dd)[unique].clone()
    en = par.get_elem_param(unique, "en", pad_val=PAD).to(**dd)
    enscale = (
        torch.tensor(0.0, **dd)
        if par.is_none("hamiltonian.xtb.enscale")
        else par.get("hamiltonian.xtb.enscale").to(**dd).clone()
    )

    # shell-resolved element parameters
    if name == "gfn2":
        valence = torch.ones(
            len(ihelp.unique_angular), device=target_device, dtype=torch.bool
        )
    else:
        valence = par.get_elem_valence(unique, pad_val=PAD).to(
            device=target_device
        )
    element_pad = 0 if name == "gfn0" else PAD
    kcn = par.get_elem_param(unique, "kcn", pad_val=element_pad).to(**dd)
    selfenergy = par.get_elem_param(unique, "levels", pad_val=element_pad).to(
        **dd
    )
    shpoly = par.get_elem_param(unique, "shpoly", pad_val=PAD).to(**dd)
    refocc = par.get_elem_param(unique, "refocc", pad_val=PAD).to(**dd)

    # shell-pair-resolved pair parameters
    hscale = gather_hscale(name, unique, ihelp, valence, par, dd)
    # Tensor.tolist() requires storage and fails for the GradTrackingTensor
    # produced when Model.setup runs inside torch.func.grad (notably on older
    # supported PyTorch versions). Atomic numbers are structural integer
    # inputs, so extract their scalar values individually for the pair lookup.
    kpair = par.get_pair_param([int(number) for number in unique]).to(**dd)

    # unit conversion (dxtb keeps H0 in Hartree; parameter tables are in eV)
    selfenergy = selfenergy * EV2AU
    kcn = kcn * EV2AU

    cn_function = cn
    if name == "gfn1" and cn_function is None:
        cn_function = cn_d3
    if name == "gfn2" and cn_function is None:
        cn_function = cn_gfn2
    if isinstance(cn_function, CNModel):
        cn_function = cn_function.to(**dd)

    extras: dict[str, object] = {}
    if name == "gfn0":
        if par.is_none("eeq"):
            raise RuntimeError("GFN0 Hamiltonian requires EEQ parameters.")
        if par.get("eeq.cn") != "erf":
            raise ValueError("GFN0 Hamiltonian only supports erf CN.")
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
        extras = {
            # The standalone reference keeps H0 in eV and converts its
            # electronic energy afterwards. dxtb keeps H0 in Hartree, so
            # convert every energy-like H0 table with tad-mctc's canonical
            # conversion here.
            "kq": par.get_elem_param(unique, "kq", pad_val=0).to(**dd) * EV2AU,
            "kqat": par.get_elem_param(unique, "kqat", pad_val=0).to(**dd)
            * EV2AU,
            "h0rad": par.get_elem_param(unique, "h0rad", pad_val=1).to(**dd),
            "kdiff": par.get("hamiltonian.xtb.kdiff").to(**dd).clone(),
            "enshell": par.get("hamiltonian.xtb.enshell").to(**dd).clone(),
            "enscale4": par.get("hamiltonian.xtb.enscale4").to(**dd).clone(),
            "eeq_model": eeq,
            "cn_radii": radii.COV_D3(**dd).clone(),
            "cn_cutoff": _resolve_cn_cutoff(par.get("eeq.cutoff")),
            "cn_max": par.get("eeq.cn_max").to(**dd).clone(),
            "cn_kcn": par.get("eeq.kcn").to(**dd).clone(),
        }
        cn_function = None

    return H0Setup(
        method=name,
        numbers=numbers.clone(),
        unique=unique.clone(),
        ihelp=ihelp,
        hscale=hscale,
        kcn=kcn,
        kpair=kpair,
        refocc=refocc.clone(),
        selfenergy=selfenergy,
        shpoly=shpoly.clone(),
        valence=valence.clone(),
        en=en.clone(),
        enscale=enscale,
        rad=rad,
        cn=cn_function,
        **extras,
    )


def build_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the overlap-weighted H0 matrix and return reference occupations."""
    return _build_hcore(setup, positions, overlap, charge, ihelp=ihelp)


def build_hcore_raw(
    setup: H0Setup,
    positions: Tensor,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Build the pre-overlap H0 terms for analytical-force use."""
    return _build_hcore(setup, positions, None, charge, ihelp=ihelp)


def _build_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor | None,
    charge: Tensor | float | int | None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """Implement the shared H0 formula for the true and pre-overlap forms."""
    if ihelp is None:
        ihelp = setup.ihelp
    if setup.method == "gfn0":
        if charge is None:
            raise ValueError("Total molecular charge is required for GFN0 H0.")
        assert setup.cn_radii is not None and setup.cn_cutoff is not None
        assert setup.cn_max is not None and setup.cn_kcn is not None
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
        cutoff = (
            setup.cn_cutoff
            if isinstance(setup.cn_cutoff, float)
            else _resolve_cn_cutoff(setup.cn_cutoff)
        )
        assert cutoff is not None
        cn_model = CNModel(
            count=partial(erf_count, kcn=setup.cn_kcn),
            cutoff=cutoff,
            cn_max=setup.cn_max,
            rcov=setup.cn_radii,
        )
        cn = cn_model(structure)
        charges = setup.eeq_model.solve(structure, cn)
        assert isinstance(charges, Tensor)

        # Environment-shifted self-energies (CN + linear/quadratic EEQ charge)
        eps0 = ihelp.spread_ushell_to_shell(setup.selfenergy)
        kcn = ihelp.spread_ushell_to_shell(setup.kcn)
        kq = ihelp.spread_ushell_to_shell(setup.kq)
        shell_cn = ihelp.spread_atom_to_shell(cn)
        shell_q = ihelp.spread_atom_to_shell(charges)
        kqat = ihelp.spread_uspecies_to_atom(setup.kqat)
        shell_q2 = ihelp.spread_atom_to_shell(kqat * charges**2)
        selfenergy = eps0 - kcn * shell_cn - kq * shell_q - shell_q2

        atom_pairs = real_pairs(setup.numbers, mask_diagonal=True)
        shell_pairs = ihelp.spread_atom_to_shell(atom_pairs, dim=(-2, -1))
        zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

        # Exact GFN0 distance-dependent shell polynomial. The stored shpoly
        # values already contain the reference function's factor of 0.01.
        distances = storch.cdist(positions, positions, p=2)
        h0rad = ihelp.spread_uspecies_to_atom(setup.h0rad)
        reduced = storch.safe_divide(
            distances, h0rad.unsqueeze(-1) + h0rad.unsqueeze(-2)
        )
        root_reduced = ihelp.spread_atom_to_shell(
            torch.where(atom_pairs, storch.safe_sqrt(reduced), zero),
            dim=(-2, -1),
        )
        shpoly = ihelp.spread_ushell_to_shell(setup.shpoly)
        distance_scale = (1.0 + shpoly.unsqueeze(-1) * root_reduced) * (
            1.0 + shpoly.unsqueeze(-2) * root_reduced
        )

        # Shell-dependent quadratic and quartic electronegativity polynomial.
        angular = ihelp.unique_angular.clamp(min=0)
        shell_en = setup.enshell[angular]
        enscale = 0.005 * (shell_en.unsqueeze(-1) + shell_en.unsqueeze(-2))
        enscale = ihelp.spread_ushell_to_shell(enscale, dim=(-2, -1))
        en = ihelp.spread_uspecies_to_shell(setup.en)
        den2 = (en.unsqueeze(-1) - en.unsqueeze(-2)) ** 2
        enpoly = 1.0 + enscale * den2 + setup.enscale4 * enscale * den2**2

        kpair = ihelp.spread_uspecies_to_shell(setup.kpair, dim=(-2, -1))
        hscale = ihelp.spread_ushell_to_shell(setup.hscale, dim=(-2, -1))
        scale = hscale * kpair * enpoly

        valence = ihelp.spread_ushell_to_shell(setup.valence)
        both_valence = valence.unsqueeze(-1) & valence.unsqueeze(-2)
        one_nonvalence = valence.unsqueeze(-1) ^ valence.unsqueeze(-2)
        scale = torch.where(
            both_valence,
            scale,
            torch.where(one_nonvalence, scale * setup.kdiff, zero),
        )

        average = 0.5 * (selfenergy.unsqueeze(-1) + selfenergy.unsqueeze(-2))
        shell_h0 = torch.where(
            shell_pairs, distance_scale * scale * average, zero
        )
        h0 = ihelp.spread_shell_to_orbital(shell_h0, dim=(-2, -1))
        if overlap is not None:
            h0 = h0 * overlap

        # The reference sets only true orbital diagonals on-site. In
        # particular, the duplicate hydrogen s shells have no on-site block.
        diagonal = ihelp.spread_shell_to_orbital(selfenergy)
        h0 = symmetrize(h0, force=True) + torch.diag_embed(diagonal)
        return h0, setup.refocc

    # masks
    atom_mask = real_pairs(setup.numbers, mask_diagonal=True)
    shell_mask = real_pairs(
        ihelp.spread_atom_to_shell(setup.numbers), mask_diagonal=False
    )
    shell_diagonal = ihelp.spread_atom_to_shell(atom_mask, dim=(-2, -1))
    zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

    # ----------------
    # Eq.29: H_(mu,mu)
    # ----------------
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

    kcn = ihelp.spread_ushell_to_shell(setup.kcn)

    # formula differs from paper to be consistent with GFN2 -> "kcn" adapted
    selfenergy = ihelp.spread_ushell_to_shell(
        setup.selfenergy
    ) - kcn * ihelp.spread_atom_to_shell(cn)

    # ----------------------
    # Eq.24: PI(R_AB, l, l')
    # ----------------------
    distances = storch.cdist(positions, positions, p=2)
    rad = ihelp.spread_uspecies_to_atom(setup.rad)

    rr = storch.safe_divide(distances, rad.unsqueeze(-1) + rad.unsqueeze(-2))
    rr_shell = ihelp.spread_atom_to_shell(
        torch.where(atom_mask, storch.safe_sqrt(rr), zero), (-2, -1)
    )

    shpoly = ihelp.spread_ushell_to_shell(setup.shpoly)
    var_pi = (1.0 + shpoly.unsqueeze(-1) * rr_shell) * (
        1.0 + shpoly.unsqueeze(-2) * rr_shell
    )

    # --------------------
    # Eq.28: X(EN_A, EN_B)
    # --------------------
    en = ihelp.spread_uspecies_to_shell(setup.en)
    var_x = torch.where(
        shell_diagonal,
        1.0
        + setup.enscale * torch.pow(en.unsqueeze(-1) - en.unsqueeze(-2), 2.0),
        zero,
    )

    # --------------------
    # Eq.23: K_{AB}^{l,l'}
    # --------------------
    kpair = ihelp.spread_uspecies_to_shell(setup.kpair, dim=(-2, -1))
    hscale = ihelp.spread_ushell_to_shell(setup.hscale, dim=(-2, -1))
    valence = ihelp.spread_ushell_to_shell(setup.valence)

    var_k = torch.where(
        valence.unsqueeze(-1) * valence.unsqueeze(-2),
        hscale * kpair * var_x,
        hscale,
    )

    # ------------
    # Eq.23: H_EHT
    # ------------
    var_h = torch.where(
        shell_mask,
        0.5 * (selfenergy.unsqueeze(-1) + selfenergy.unsqueeze(-2)),
        zero,
    )

    hcore = ihelp.spread_shell_to_orbital(
        torch.where(
            shell_diagonal,
            var_pi * var_k * var_h,  # scale only off-diagonals
            var_h,
        ),
        dim=(-2, -1),
    )

    if overlap is not None:
        hcore = hcore * overlap

    # force symmetry to avoid problems through numerical errors
    return symmetrize(hcore, force=True), setup.refocc
