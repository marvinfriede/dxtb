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
xTB Hamiltonians: Shared H0
===========================

Shared ``H0Setup`` PyTree container and the extended-Hueckel (EHT)
core-Hamiltonian builder of GFN1-xTB and GFN2-xTB. The method-specific parts
(the shell-pair scaling ``hscale``, the coordination number, and the GFN0-xTB
Hamiltonian) live in the per-method modules.

References
----------
- **GFN0-xTB**: P. Pracht, E. Caldeweyher, S. Ehlert, S. Grimme,
  *ChemRxiv*, **2019**. DOI: `10.26434/chemrxiv.8326202.v1
  <https://doi.org/10.26434/chemrxiv.8326202.v1>`__
- **GFN1-xTB**: S. Grimme, C. Bannwarth, P. Shushkov,
  *J. Chem. Theory Comput.*, **2017**, 13, 1989-2009.
  DOI: `10.1021/acs.jctc.7b00118 <https://doi.org/10.1021/acs.jctc.7b00118>`__
- **GFN2-xTB**: C. Bannwarth, S. Ehlert, S. Grimme,
  *J. Chem. Theory Comput.*, **2019**, 15, 1652-1671.
  DOI: `10.1021/acs.jctc.8b01176 <https://doi.org/10.1021/acs.jctc.8b01176>`__
"""

from __future__ import annotations

from typing import Callable

import torch
from tad_mctc import Structure, storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import symmetrize
from tad_mctc.data.radii import ATOMIC_RADII
from tad_mctc.ncoord import CNModel
from tad_mctc.tree import Node, child
from tad_mctc.typing import DD, Tensor
from tad_mctc.units import EV2AU

from dxtb import IndexHelper
from dxtb._src.param import ParamModule
from dxtb._src.utils.tensors import normalize_device

__all__ = [
    "ANGULAR_LABELS",
    "H0Setup",
    "PAD",
    "build_eht_hcore",
    "build_hcore",
    "get_method",
    "get_occupation",
]

PAD = -1
_UNSET = object()
"""Marker for an omitted coordination-number argument (``None`` disables it)."""

ANGULAR_LABELS: dict[int, str] = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}


class H0Setup(Node):
    """
    Immutable PyTree H0 container gathered from one composition and
    parametrization.

    For the core Hamiltonians, no integral driver is needed during evaluation:
    building ``H0`` only requires atomic positions and the optional AO overlap
    matrix (:meth:`hcore`). This setup describes the extended-Hueckel
    Hamiltonian of GFN1-xTB and GFN2-xTB. Methods with another Hamiltonian
    extend it with their own data and override :meth:`hcore`, e.g., GFN0-xTB
    (:class:`~dxtb._src.xtb.gfn0.GFN0H0Setup`).
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers of the atoms in the system (shape: ``(..., nat)``)."""

    unique: Tensor = child(keep_dtype=True)
    """Unique species of the system (shape: ``(nunique,)``)."""

    ihelp: IndexHelper = child(keep_dtype=True)
    """Helper class for indexing between species, atoms, shells, and orbitals."""

    hscale: Tensor = child()
    """Off-site shell-pair scaling factor for the Hamiltonian (shape: ``(nushell, nushell)``)."""

    kcn: Tensor = child()
    """Coordination-number-dependent shift of the self-energy in Hartree (shape: ``(nushell,)``)."""

    kpair: Tensor = child()
    """Element-pair-specific parameters for scaling the Hamiltonian (shape: ``(nunique, nunique)``)."""

    refocc: Tensor = child()
    """Reference shell occupation numbers (shape: ``(nushell,)``)."""

    selfenergy: Tensor = child()
    """Self-energy (atomic level) of each species and shell in Hartree (shape: ``(nushell,)``)."""

    shpoly: Tensor = child()
    """Polynomial parameters for the distance-dependent scaling (shape: ``(nushell,)``)."""

    valence: Tensor = child(keep_dtype=True)
    """
    Whether the shell belongs to the valence shell (shape: ``(nushell,)``).
    Only ``False`` for the polarizing second hydrogen s-function in
    GFN0/GFN1-xTB.
    """

    en: Tensor = child()
    """Pauling electronegativity of each species (shape: ``(nunique,)``)."""

    enscale: Tensor = child()
    """Scalar electronegativity scaling factor."""

    rad: Tensor = child()
    """Van-der-Waals/atomic radius of each species in Bohr (shape: ``(nunique,)``)."""

    cn: CNModel | Callable[[Tensor, Tensor], Tensor] | None = child(
        default=None
    )
    """
    Coordination-number model or callable. ``None`` disables the
    coordination-number shift of the self-energies.
    """

    def hcore(
        self,
        positions: Tensor,
        overlap: Tensor | None,
        charge: Tensor | float | int | None = None,
        *,
        ihelp: IndexHelper | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Build the extended-Hueckel core Hamiltonian (see
        :func:`build_eht_hcore`).

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        overlap : Tensor | None
            AO overlap matrix of shape ``(..., nao, nao)``. If ``None``,
            returns the pre-overlap core Hamiltonian factors without
            multiplying the off-site blocks by :math:`S_{\mu\nu}`.
        charge : Tensor | float | int | None, optional
            Total molecular charge. Not used by the extended-Hueckel
            Hamiltonian. Defaults to ``None``.
        ihelp : IndexHelper | None, optional
            Optional explicit index helper overriding ``setup.ihelp``.

        Returns
        -------
        tuple[Tensor, Tensor]
            Symmetric core Hamiltonian of shape ``(..., nao, nao)`` (in
            Hartree) and unique-shell reference occupations ``refocc``.
        """
        return build_eht_hcore(self, positions, overlap, ihelp=ihelp)


def get_occupation(
    setup: H0Setup,
    *,
    ihelp: IndexHelper | None = None,
) -> Tensor:
    """
    Obtain the reference occupation numbers distributed across atomic orbitals.

    Parameters
    ----------
    setup : H0Setup
        Composition-dependent H0 setup data.
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    Tensor
        Orbital-resolved reference occupation numbers of shape ``(..., nao)``.
    """
    ihelp = setup.ihelp if ihelp is None else ihelp

    refocc = ihelp.spread_ushell_to_orbital(setup.refocc)
    orb_per_shell = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell)
    zero = torch.zeros((), device=setup.refocc.device, dtype=setup.refocc.dtype)

    return torch.where(orb_per_shell != 0, refocc / orb_per_shell, zero)


def get_method(par: ParamModule) -> str:
    """
    Obtain the xTB method of a parametrization.

    Parameters
    ----------
    par : ParamModule
        Differentiable xTB parametrization module.

    Returns
    -------
    str
        Method identifier (``"gfn0"``, ``"gfn1"``, or ``"gfn2"``).

    Raises
    ------
    TypeError
        `par` is not a :class:`~dxtb._src.param.ParamModule`.
    ValueError
        The parametrization has no or an unsupported method name.
    """
    if not isinstance(par, ParamModule):
        raise TypeError(
            "The parametrization must be a ParamModule instance, got "
            f"{type(par).__name__}."
        )
    if par.is_none("meta.name"):
        raise ValueError("The parametrization must specify a method name.")
    assert par.meta is not None and par.meta.name is not None
    name = par.meta.name.casefold().replace("-xtb", "")
    if name not in ("gfn0", "gfn1", "gfn2"):
        raise ValueError(f"Unsupported Hamiltonian type: {par.meta.name}")
    return name


def _validate_h0_inputs(
    method: str,
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> DD:
    """Validate the H0 setup inputs of `method` and resolve the target dd."""
    target_device = normalize_device(
        numbers.device if device is None else device
    )
    if (
        normalize_device(numbers.device) != target_device
        or normalize_device(ihelp.device) != target_device
    ):
        raise ValueError("All input tensors must be on the same device")
    if get_method(par) != method:
        raise ValueError(
            f"Expected {method.upper()}-xTB parametrization, "
            f"got {par.meta.name}."  # type: ignore[union-attr]
        )
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")
    assert target_device is not None
    return {
        "device": target_device,
        "dtype": par.dtype if dtype is None else dtype,
    }


def _shell_pair_param(
    shell: dict, label_i: str, label_j: str, dd: DD
) -> Tensor | None:
    """
    Look up a shell-pair scaling parameter in either order ("sp" or "ps"), as
    the parametrization stores each pair only once.
    """
    for key in (f"{label_i}{label_j}", f"{label_j}{label_i}"):
        if key in shell:
            # view(-1)[0] keeps the value as a tensor
            return shell[key].param.view(-1)[0].to(**dd)
    return None


def _gather_common_h0(
    numbers: Tensor,
    par: ParamModule,
    *,
    dd: DD,
    element_pad: int = PAD,
) -> dict[str, Tensor]:
    """Gather element and pair H0 tables shared across GFN0/GFN1/GFN2."""
    unique = torch.unique(numbers)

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
    valence = par.get_elem_valence(unique, pad_val=PAD).to(device=dd["device"])
    kcn = par.get_elem_param(unique, "kcn", pad_val=element_pad).to(**dd)
    selfenergy = par.get_elem_param(unique, "levels", pad_val=element_pad).to(
        **dd
    )
    shpoly = par.get_elem_param(unique, "shpoly", pad_val=PAD).to(**dd)
    refocc = par.get_elem_param(unique, "refocc", pad_val=PAD).to(**dd)

    # shell-pair-resolved pair parameters
    # Tensor.tolist() requires storage and fails for the GradTrackingTensor
    # produced when Model.setup runs inside torch.func.grad (notably on older
    # supported PyTorch versions). Atomic numbers are structural integer
    # inputs, so extract their scalar values individually for the pair lookup.
    kpair = par.get_pair_param([int(num) for num in unique]).to(**dd)

    # unit conversion (dxtb keeps H0 in Hartree; parameter tables are in eV)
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


def build_eht_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the shared GFN1/GFN2 extended-Hueckel (EHT) core Hamiltonian
    :math:`H^0` and return ``(hcore, refocc)``.

    Implements Eqs. 23, 24, 28, and 29 of the GFN1-xTB paper (S. Grimme,
    C. Bannwarth, P. Shushkov, *J. Chem. Theory Comput.* 2017, 13, 1989-2009),
    with the linear coordination-number self-energy shift adapted to match the
    GFN2-xTB / ``tblite`` convention:

    .. math::

        H_{\mu\mu} &= h_A^l - k_{\mathrm{CN}, l} \, \mathrm{CN}_A \\
        \Pi(R_{AB}, l, l') &=
            \left(1 + k_{\mathrm{poly}, A}^l
            \sqrt{\frac{R_{AB}}{R_{\mathrm{cov}, A} + R_{\mathrm{cov}, B}}}\right)
            \left(1 + k_{\mathrm{poly}, B}^{l'}
            \sqrt{\frac{R_{AB}}{R_{\mathrm{cov}, A} + R_{\mathrm{cov}, B}}}\right) \\
        X(\mathrm{EN}_A, \mathrm{EN}_B) &=
            1 + k_{\mathrm{EN}} (\mathrm{EN}_A - \mathrm{EN}_B)^2 \\
        H_{\mu\nu}^{\mathrm{EHT}} &=
            \frac{1}{2} K_{AB}^{ll'} S_{\mu\nu}
            \left(H_{\mu\mu} + H_{\nu\nu}\right) \Pi(R_{AB}, l, l')
            \quad (\mu \in A_l,\; \nu \in B_{l'},\; A \neq B)

    On-site blocks (:math:`A = B`) omit the distance/pair scaling factors
    :math:`\Pi` and :math:`K_{AB}^{ll'}`.

    Parameters
    ----------
    setup : H0Setup
        Composition-dependent GFN1 or GFN2 H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    overlap : Tensor | None, optional
        AO overlap matrix of shape ``(..., nao, nao)``. If ``None``, returns
        the pre-overlap core Hamiltonian factors without multiplying by
        :math:`S_{\mu\nu}`. Defaults to ``None``.
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    tuple[Tensor, Tensor]
        Symmetric core Hamiltonian of shape ``(..., nao, nao)`` (in Hartree)
        and unique-shell reference occupations ``setup.refocc``.
    """
    ihelp = setup.ihelp if ihelp is None else ihelp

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


def build_hcore(
    setup: H0Setup,
    positions: Tensor,
    overlap: Tensor | None,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the xTB core Hamiltonian :math:`H^0` of the method of ``setup`` and
    return reference shell occupations (shorthand for :meth:`H0Setup.hcore`).

    Parameters
    ----------
    setup : H0Setup
        Composition-dependent H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    overlap : Tensor | None
        AO overlap matrix of shape ``(..., nao, nao)``. If ``None``, returns
        the pre-overlap core Hamiltonian factors without multiplying the
        off-site blocks by :math:`S_{\mu\nu}`.
    charge : Tensor | float | int | None, optional
        Total molecular charge. Required by GFN0-xTB and ignored by
        GFN1-xTB/GFN2-xTB. Defaults to ``None``.
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    tuple[Tensor, Tensor]
        Symmetric core Hamiltonian of shape ``(..., nao, nao)`` (in Hartree)
        and unique-shell reference occupations ``setup.refocc``.
    """
    return setup.hcore(positions, overlap, charge, ihelp=ihelp)
