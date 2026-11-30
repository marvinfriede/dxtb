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
xTB Hamiltonians: GFN0-xTB
==========================

Charge- and EEQ-dependent GFN0-xTB core Hamiltonian, H0 setup, and model
builder.

References
----------
- P. Pracht, E. Caldeweyher, S. Ehlert, S. Grimme, *ChemRxiv*, **2019**.
  DOI: `10.26434/chemrxiv.8326202.v1
  <https://doi.org/10.26434/chemrxiv.8326202.v1>`__
- Standalone reference implementation: `pprcht/gfn0
  <https://github.com/pprcht/gfn0>`__
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
from tad_mctc import Structure, storch
from tad_mctc.batch import real_pairs
from tad_mctc.convert import any_to_tensor, symmetrize
from tad_mctc.data import radii
from tad_mctc.ncoord import CNModel, erf_count
from tad_mctc.tree import child, context
from tad_mctc.typing import DD, Tensor
from tad_mctc.units import EV2AU
from tad_multicharge.model.base import SolveMode
from tad_multicharge.model.eeq import EEQModel

from dxtb import IndexHelper, labels
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.utils.tensors import structure_charge
from dxtb.config import Config, ConfigSCF

from .h0 import (
    ANGULAR_LABELS,
    PAD,
    H0Setup,
    _gather_common_h0,
    _shell_pair_param,
    _validate_h0_inputs,
)

if TYPE_CHECKING:
    from dxtb._src.calculators.model import Model

__all__ = [
    "GFN0H0Setup",
    "build_gfn0_hcore",
    "gather_gfn0_hscale",
    "get_gfn0_cn_model",
    "get_gfn0_coordination_number",
    "get_gfn0_eeq_charges",
    "get_gfn0_selfenergy",
    "new_gfn0_model",
    "setup_gfn0_h0",
]


class GFN0H0Setup(H0Setup):
    """
    H0 setup of GFN0-xTB.

    Besides the shared H0 data, GFN0-xTB needs the parameters of its charge-
    and coordination-number-dependent self-energies, of its distance and
    electronegativity scaling, and the EEQ model for the charges.
    """

    kq: Tensor = child()
    """
    Linear EEQ-charge shift of the self-energy in Hartree
    (shape: ``(nushell,)``).
    """

    kqat: Tensor = child()
    """
    Quadratic EEQ-charge shift of the self-energy in Hartree
    (shape: ``(nunique,)``).
    """

    h0rad: Tensor = child()
    """
    Element-specific covalent H0 radii for the distance scaling in Bohr
    (shape: ``(nunique,)``).
    """

    kdiff: Tensor = child()
    """Off-site scaling factor for valence/non-valence shell pairs (scalar)."""

    enshell: Tensor = child()
    """
    Angular-momentum-dependent electronegativity scaling parameters, indexed
    by the angular momentum of the shell (shape: ``(nl,)``).
    """

    enscale4: Tensor = child()
    """Quartic electronegativity polynomial scaling factor (scalar)."""

    eeq_model: EEQModel = child()
    """Electronegativity-equilibration (EEQ) charge model."""

    cn_radii: Tensor = child()
    """
    D3 covalent radii used by the capped ``erf`` coordination number, indexed
    by atomic number (shape: ``(119,)``).
    """

    cn_cutoff: float = context()
    """Static real-space cutoff (in Bohr) of the coordination number."""

    cn_max: Tensor = child()
    """Maximum (capping) value of the ``erf`` coordination number (scalar)."""

    cn_kcn: Tensor = child()
    """Steepness ``k_CN`` of the ``erf`` counting function (scalar)."""

    def hcore(
        self,
        positions: Tensor,
        overlap: Tensor | None,
        charge: Tensor | float | int | None = None,
        *,
        ihelp: IndexHelper | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Build the GFN0-xTB core Hamiltonian (see :func:`build_gfn0_hcore`).

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        overlap : Tensor | None
            AO overlap matrix of shape ``(..., nao, nao)``. If ``None``,
            returns the pre-overlap core Hamiltonian factors without
            multiplying the off-site blocks by :math:`S_{\mu\nu}`.
        charge : Tensor | float | int | None, optional
            Total molecular charge. Required by the EEQ model of GFN0-xTB.
            Defaults to ``None``.
        ihelp : IndexHelper | None, optional
            Optional explicit index helper overriding ``setup.ihelp``.

        Returns
        -------
        tuple[Tensor, Tensor]
            Symmetric core Hamiltonian of shape ``(..., nao, nao)`` (in
            Hartree) and unique-shell reference occupations ``refocc``.
        """
        return build_gfn0_hcore(self, positions, overlap, charge, ihelp=ihelp)


def gather_gfn0_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    r"""
    Build GFN0 shell-pair off-site scaling weighted by Slater exponents.

    Implements the Slater-exponent weighting factor :math:`Y(\zeta_l^A, \zeta_m^B)`
    from Eq. 10 of Pracht et al., *ChemRxiv* (2019) (analogous to Eq. 37 of
    GFN2-xTB):

    .. math::

        Y(\zeta_l^A, \zeta_m^B) =
            \left(\frac{2\sqrt{\zeta_l^A \zeta_m^B}}
            {\zeta_l^A + \zeta_m^B}\right)^{w_{\mathrm{exp}}}

    Parameters
    ----------
    unique : Tensor
        Unique atomic numbers in the system.
    ihelp : IndexHelper
        Index mapping for the basis set.
    par : ParamModule
        GFN0-xTB parametrization module.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    Tensor
        Shell-pair off-site scaling matrix of shape ``(nushell, nushell)``.
    """
    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

    # --------------------------------------------
    # Eq.10 (GFN0) / Eq.37 (GFN2): Y(z^A_l, z^B_m)
    # --------------------------------------------
    zeta = par.get_elem_param(unique, "slater", pad_val=1).to(**dd)
    zi, zj = zeta.unsqueeze(-1), zeta.unsqueeze(-2)
    zweight = storch.safe_pow(
        2.0 * storch.safe_divide(storch.safe_sqrt(zi * zj), zi + zj), wexp
    )

    # The valence/non-valence pairs are scaled with kdiff in
    # build_gfn0_hcore.
    result = torch.ones((len(angular), len(angular)), **dd)
    for i, label_i in enumerate(angular_labels):
        for j, label_j in enumerate(angular_labels):
            # Check both shell-pair orderings (e.g. "sp" and "ps")
            value = _shell_pair_param(shell, label_i, label_j, dd)
            if value is None and PAD in (label_i, label_j):
                value = torch.tensor(1.0, **dd)  # dummy for padding
            elif value is None:
                raise KeyError(
                    "GFN0 Hamiltonian: missing shell pair "
                    f"'{label_i}{label_j}'."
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
) -> GFN0H0Setup:
    """
    Gather composition-dependent GFN0-xTB H0 data and main EEQ model.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        GFN0-xTB parametrization module.
    ihelp : IndexHelper
        Helper class for indexing.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.

    Returns
    -------
    GFN0H0Setup
        Composition-dependent GFN0-xTB H0 container.
    """
    dd = _validate_h0_inputs(
        "gfn0", numbers, par, ihelp, device=device, dtype=dtype
    )
    if par.is_none("eeq"):
        raise RuntimeError("GFN0 Hamiltonian requires EEQ parameters.")
    if par.get("eeq.cn") != "erf":
        raise ValueError("GFN0 Hamiltonian only supports erf CN.")

    common = _gather_common_h0(numbers, par, dd=dd, element_pad=0)
    unique = common["unique"]
    hscale = gather_gfn0_hscale(unique, ihelp, par, dd)

    # EEQModel indexes parameters directly by atomic number 0..Z_max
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

    # The standalone reference keeps H0 in eV and converts its electronic
    # energy afterwards. dxtb keeps H0 in Hartree, so convert every
    # energy-like H0 table with tad-mctc's canonical conversion here.
    return GFN0H0Setup(
        ihelp=ihelp,
        hscale=hscale,
        # GFN0 evaluates its own capped erf coordination number
        cn=None,
        kq=par.get_elem_param(unique, "kq", pad_val=0).to(**dd) * EV2AU,
        kqat=par.get_elem_param(unique, "kqat", pad_val=0).to(**dd) * EV2AU,
        h0rad=par.get_elem_param(unique, "h0rad", pad_val=1).to(**dd),
        kdiff=par.get("hamiltonian.xtb.kdiff").to(**dd).clone(),
        enshell=par.get("hamiltonian.xtb.enshell").to(**dd).clone(),
        enscale4=par.get("hamiltonian.xtb.enscale4").to(**dd).clone(),
        eeq_model=eeq,
        cn_radii=radii.COV_D3(**dd).clone(),
        # a static Python float: the coordination number applies it as a hard
        # mask
        cn_cutoff=float(par.get("eeq.cutoff").detach()),
        cn_max=par.get("eeq.cn_max").to(**dd).clone(),
        cn_kcn=par.get("eeq.kcn").to(**dd).clone(),
        **common,
    )


def get_gfn0_cn_model(setup: GFN0H0Setup) -> CNModel:
    """
    Construct the capped ``erf`` coordination-number model from ``setup``.

    Parameters
    ----------
    setup : GFN0H0Setup
        GFN0-xTB H0 setup data.

    Returns
    -------
    CNModel
        Configured capped ``erf`` coordination-number model.
    """
    return CNModel(
        count=partial(erf_count, kcn=setup.cn_kcn),
        cutoff=setup.cn_cutoff,
        cn_max=setup.cn_max,
        rcov=setup.cn_radii,
    )


def get_gfn0_coordination_number(
    setup: GFN0H0Setup, positions: Tensor
) -> Tensor:
    """
    Evaluate capped GFN0 coordination numbers at ``positions``.

    Parameters
    ----------
    setup : GFN0H0Setup
        GFN0-xTB H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Capped coordination numbers of shape ``(..., nat)``.
    """
    cn_model = get_gfn0_cn_model(setup)
    numbers = setup.numbers.expand(positions.shape[:-1])
    return cn_model(Structure(numbers=numbers, positions=positions))


def get_gfn0_eeq_charges(
    setup: GFN0H0Setup,
    positions: Tensor,
    charge: Tensor | float | int,
    cn: Tensor,
    *,
    solve_mode: SolveMode = "schur",
) -> Tensor:
    """
    Solve the coordinate-local main GFN0 EEQ model.

    Parameters
    ----------
    setup : GFN0H0Setup
        GFN0-xTB H0 setup data containing ``eeq_model``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    charge : Tensor | float | int
        Total molecular charge.
    cn : Tensor
        Capped coordination numbers of shape ``(..., nat)``.
    solve_mode : SolveMode, optional
        Linear-solver mode forwarded to :meth:`EEQModel.solve`. Defaults to
        ``"schur"``.

    Returns
    -------
    Tensor
        Classical EEQ atomic partial charges of shape ``(..., nat)``.
    """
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
    setup: GFN0H0Setup,
    cn: Tensor,
    charges: Tensor,
    *,
    ihelp: IndexHelper | None = None,
) -> Tensor:
    r"""
    Return environment-shifted GFN0 self-energies for every atom shell.

    In GFN0-xTB (Pracht et al., *ChemRxiv* 2019), shell levels depend on both
    the capped ``erf`` coordination number :math:`\mathrm{CN}_A` and the
    classical EEQ atomic partial charges :math:`q_A^{\mathrm{EEQ}}`:

    .. math::

        H_{A,l} = h_{A,l}^0 - k_{\mathrm{CN}, l} \, \mathrm{CN}_A
                  - k_{q, l} \, q_A^{\mathrm{EEQ}}
                  - k_{q, A}^{(2)} \, (q_A^{\mathrm{EEQ}})^2

    where ``selfenergy``, ``kcn``, ``kq``, and ``kqat`` are stored in Hartree
    with the ``dxtb``/``pprcht/gfn0`` sign convention.

    Parameters
    ----------
    setup : GFN0H0Setup
        GFN0-xTB H0 setup data.
    cn : Tensor
        Atom-resolved coordination numbers of shape ``(..., nat)``.
    charges : Tensor
        Atom-resolved EEQ partial charges of shape ``(..., nat)``.
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    Tensor
        Shell-resolved self-energies in Hartree of shape ``(..., nshell)``.
    """
    ihelp = setup.ihelp if ihelp is None else ihelp

    # Environment-shifted self-energies (CN + linear/quadratic EEQ charge)
    eps0 = ihelp.spread_ushell_to_shell(setup.selfenergy)
    kcn = ihelp.spread_ushell_to_shell(setup.kcn)
    kq = ihelp.spread_ushell_to_shell(setup.kq)
    shell_cn = ihelp.spread_atom_to_shell(cn)
    shell_q = ihelp.spread_atom_to_shell(charges)

    kqat = ihelp.spread_uspecies_to_atom(setup.kqat)
    shell_q2 = ihelp.spread_atom_to_shell(kqat * charges**2)
    return eps0 - kcn * shell_cn - kq * shell_q - shell_q2


def build_gfn0_hcore(
    setup: GFN0H0Setup,
    positions: Tensor,
    overlap: Tensor | None = None,
    charge: Tensor | float | int | None = None,
    *,
    ihelp: IndexHelper | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the charge- and EEQ-dependent GFN0-xTB core Hamiltonian :math:`H^0`
    and return ``(h0, refocc)``.

    Implements the non-self-consistent GFN0-xTB Hamiltonian of Pracht et al.,
    *ChemRxiv* (2019), DOI: `10.26434/chemrxiv.8326202.v1
    <https://doi.org/10.26434/chemrxiv.8326202.v1>`__:

    .. math::

        H_{\mu\nu}^0 = \frac{1}{2} K_{AB}^{ll'} S_{\mu\nu}
            \left(H_{A,l} + H_{B,l'}\right)
            \Pi(R_{AB}, l, l') \, X(\mathrm{EN}_A, \mathrm{EN}_B, l, l')
            \quad (A \neq B), \qquad
        H_{\mu\mu}^0 = H_{A,l}

    with environment-shifted levels :math:`H_{A,l}(\mathrm{CN}_A, q_A^{\mathrm{EEQ}})`
    from :func:`get_gfn0_selfenergy`, Slater-exponent-weighted :math:`K_{AB}^{ll'}`
    (Eq. 10), shell-dependent quadratic/quartic electronegativity polynomial
    :math:`X = 1 + c_{ll'} \Delta\mathrm{EN}_{AB}^2 + k_{\mathrm{EN}}^{(4)} c_{ll'} \Delta\mathrm{EN}_{AB}^4`,
    and ``kdiff`` scaling for valence/non-valence pairs (hydrogen's second
    :math:`s`-shell).

    Parameters
    ----------
    setup : GFN0H0Setup
        Composition-dependent GFN0 H0 setup data.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    overlap : Tensor | None, optional
        AO overlap matrix of shape ``(..., nao, nao)``. If ``None``, off-site
        blocks are returned in pre-overlap form. Defaults to ``None``.
    charge : Tensor | float | int | None, optional
        Total molecular charge (required by GFN0's EEQ model).
    ihelp : IndexHelper | None, optional
        Optional explicit index helper overriding ``setup.ihelp``.

    Returns
    -------
    tuple[Tensor, Tensor]
        Symmetric GFN0 core Hamiltonian of shape ``(..., nao, nao)`` (in
        Hartree) and unique-shell reference occupations ``setup.refocc``.
    """
    if charge is None:
        raise ValueError("Total molecular charge is required for GFN0 H0.")
    ihelp = setup.ihelp if ihelp is None else ihelp

    # ------------------------------------------------------------
    # H_(mu,mu): Environment-shifted self-energies (CN + EEQ q/q^2)
    # ------------------------------------------------------------
    cn = get_gfn0_coordination_number(setup, positions)
    charges = get_gfn0_eeq_charges(setup, positions, charge, cn)
    selfenergy = get_gfn0_selfenergy(setup, cn, charges, ihelp=ihelp)

    # masks
    atom_pairs = real_pairs(setup.numbers, mask_diagonal=True)
    shell_pairs = ihelp.spread_atom_to_shell(atom_pairs, dim=(-2, -1))
    zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

    # -----------------------------------------------------
    # PI(R_AB, l, l'): Distance-dependent shell polynomial
    # -----------------------------------------------------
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

    # ------------------------------------------------------
    # X(EN_A, EN_B, l, l'): Quartic EN polynomial (enscale4)
    # ------------------------------------------------------
    # Shell-dependent quadratic and quartic electronegativity polynomial.
    # 0.005 = 0.5 * 0.01 averages the percent-scaled shell EN factors.
    angular = ihelp.unique_angular.clamp(min=0)
    shell_en = setup.enshell[angular]
    enscale = 0.005 * (shell_en.unsqueeze(-1) + shell_en.unsqueeze(-2))
    enscale = ihelp.spread_ushell_to_shell(enscale, dim=(-2, -1))
    en = ihelp.spread_uspecies_to_shell(setup.en)
    den2 = (en.unsqueeze(-1) - en.unsqueeze(-2)) ** 2
    enpoly = 1.0 + enscale * den2 + setup.enscale4 * enscale * den2**2

    # ------------------------------------------------------
    # K_{AB}^{l,l'}: Off-site shell-pair and valence scaling
    # ------------------------------------------------------
    kpair = ihelp.spread_uspecies_to_shell(setup.kpair, dim=(-2, -1))
    hscale = ihelp.spread_ushell_to_shell(setup.hscale, dim=(-2, -1))
    scale = hscale * kpair * enpoly

    # Scale mixed valence/non-valence shell pairs (duplicate H 2s shell) by
    # kdiff; non-valence/non-valence off-site blocks vanish.
    valence = ihelp.spread_ushell_to_shell(setup.valence)
    both_valence = valence.unsqueeze(-1) & valence.unsqueeze(-2)
    one_nonvalence = valence.unsqueeze(-1) ^ valence.unsqueeze(-2)
    scale = torch.where(
        both_valence,
        scale,
        torch.where(one_nonvalence, scale * setup.kdiff, zero),
    )

    # --------------------------------------------------
    # H_EHT: Off-diagonal overlap-scaled & on-site H_0
    # --------------------------------------------------
    average = 0.5 * (selfenergy.unsqueeze(-1) + selfenergy.unsqueeze(-2))
    shell_h0 = torch.where(shell_pairs, distance_scale * scale * average, zero)
    h0 = ihelp.spread_shell_to_orbital(shell_h0, dim=(-2, -1))
    if overlap is not None:
        h0 = h0 * overlap

    # The reference sets only true orbital diagonals on-site. In
    # particular, the duplicate hydrogen s shells have no on-site block.
    diagonal = ihelp.spread_shell_to_orbital(selfenergy)
    h0 = symmetrize(h0, force=True) + torch.diag_embed(diagonal)
    return h0, setup.refocc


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
    """
    Create a GFN0-xTB :class:`~dxtb._src.calculators.model.Model`.

    Parameters
    ----------
    par : Param | ParamModule | None, optional
        GFN0-xTB parametrization. Defaults to built-in :data:`dxtb.GFN0_XTB`.
    config : Config | None, optional
        Model configuration. Defaults to GFN0-xTB defaults.
    classical : tuple[Classical, ...], optional
        Additional classical components. Defaults to ``()``.
    interaction : tuple[Interaction, ...], optional
        Additional self-consistent interactions. Defaults to ``()``.
    auto_int_level : bool, optional
        Automatically promote integral level to satisfy components.
        Defaults to ``True``.
    device : torch.device | None, optional
        Target device for parameter conversion. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Target dtype for parameter conversion. Defaults to ``None``.

    Returns
    -------
    Model
        Configured GFN0-xTB model.
    """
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
