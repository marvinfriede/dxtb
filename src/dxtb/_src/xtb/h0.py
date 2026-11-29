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

Shared ``H0Setup`` PyTree container, extended-Hueckel (EHT) core-Hamiltonian
builder for GFN1-xTB and GFN2-xTB, and method dispatchers.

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
    """
    Resolve an optional coordination-number cutoff to a static Python float.

    Parameters
    ----------
    cutoff : Tensor | float | int | None
        Scalar cutoff distance (in Bohr) or ``None``.

    Returns
    -------
    float | None
        Resolved Python ``float`` cutoff, or ``None``.
    """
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
    """
    Immutable PyTree H0 container gathered from one composition and
    parametrization.

    For the core Hamiltonians, no integral driver is needed during evaluation:
    building ``H0`` only requires atomic positions, the optional AO overlap
    matrix, and (for GFN0-xTB) the total molecular charge.
    """

    method: str = context()
    """Identifier of the xTB Hamiltonian method (``"gfn0"``, ``"gfn1"``, or ``"gfn2"``)."""

    cn_cutoff: float | None = context(default=None)
    """Static real-space cutoff (in Bohr) for the GFN0 coordination number."""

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
    Only ``False`` for the polarizing second hydrogen s-function in GFN0/GFN1-xTB.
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
    """Coordination-number model or callable."""

    kq: Tensor | None = child(default=None)
    """Linear EEQ-charge shift of the GFN0 self-energy (in Hartree)."""

    kqat: Tensor | None = child(default=None)
    """Quadratic EEQ-charge shift of the GFN0 self-energy (in Hartree)."""

    h0rad: Tensor | None = child(default=None)
    """Element-specific covalent H0 radii for GFN0 distance scaling (in Bohr)."""

    kdiff: Tensor | None = child(default=None)
    """Off-site scaling factor for valence/non-valence shell pairs in GFN0."""

    enshell: Tensor | None = child(default=None)
    """Angular-momentum-dependent electronegativity scaling parameters in GFN0."""

    enscale4: Tensor | None = child(default=None)
    """Quartic electronegativity polynomial scaling factor in GFN0."""

    eeq_model: EEQModel | None = child(default=None)
    """Electronegativity-equilibration (EEQ) charge model for GFN0 H0."""

    cn_radii: Tensor | None = child(default=None)
    """D3 covalent radii used by the capped ``erf`` coordination number in GFN0."""

    cn_max: Tensor | None = child(default=None)
    """Maximum (capping) value of the GFN0 ``erf`` coordination number."""

    cn_kcn: Tensor | None = child(default=None)
    """Steepness parameter ``k_CN`` of the GFN0 ``erf`` counting function."""

    def _normalize(self) -> dict[str, object]:
        cutoff = resolve_cn_cutoff(self.cn_cutoff)
        return {} if cutoff == self.cn_cutoff else {"cn_cutoff": cutoff}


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
            f"Expected {expected_method.upper()}-xTB parametrization, "
            f"got {par.meta.name}."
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


def gather_hscale(
    method: str,
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    """
    Obtain the shell-pair off-site scaling factor ``hscale`` for ``method``.

    Parameters
    ----------
    method : str
        Hamiltonian identifier (``"gfn0"``, ``"gfn1"``, or ``"gfn2"``).
    unique : Tensor
        Unique atomic numbers in the system.
    ihelp : IndexHelper
        Index mapping for the basis set.
    valence : Tensor
        Boolean mask indicating valence shells per unique shell.
    par : ParamModule
        Differentiable xTB parametrization module.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    Tensor
        Shell-pair off-site scaling matrix of shape ``(nushell, nushell)``.
    """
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
    cn : CNModel | Callable | None, optional
        Optional coordination-number model or callable override.

    Returns
    -------
    H0Setup
        Composition-dependent H0 container for the method specified in ``par``.
    """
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
    overlap: Tensor,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Build the overlap-weighted xTB core Hamiltonian :math:`H^0` and return
    reference shell occupations.

    Parameters
    ----------
    setup : H0Setup
        Composition-dependent H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    overlap : Tensor
        AO overlap matrix of shape ``(..., nao, nao)``.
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
    r"""
    Build the pre-overlap xTB core Hamiltonian factors (without multiplying
    off-site blocks by :math:`S_{\mu\nu}`) and return reference occupations.

    Parameters
    ----------
    setup : H0Setup
        Composition-dependent H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    charge : Tensor | float | int | None, optional
        Total molecular charge. Required by GFN0-xTB and ignored by
        GFN1-xTB/GFN2-xTB. Defaults to ``None``.
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    tuple[Tensor, Tensor]
        Symmetric pre-overlap core Hamiltonian of shape ``(..., nao, nao)``
        and unique-shell reference occupations ``setup.refocc``.
    """
    if setup.method == "gfn0":
        from .gfn0 import build_gfn0_hcore

        return build_gfn0_hcore(
            setup, positions, None, charge=charge, ihelp=ihelp
        )
    return build_eht_hcore(setup, positions, None, ihelp=ihelp)
