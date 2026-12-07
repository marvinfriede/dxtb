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
    "UNSET",
    "gather_common_h0",
    "get_method",
    "setup_refocc",
    "shell_pair_param",
    "validate_h0_inputs",
]

PAD = -1
UNSET = object()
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

    ihelp: IndexHelper = child(keep_dtype=True)
    """Helper class for indexing between species, atoms, shells, and orbitals."""

    hscale: Tensor = child()
    """Off-site shell-pair scaling factor for the Hamiltonian (shape: ``(nushell, nushell)``)."""

    kcn: Tensor = child()
    """Coordination-number-dependent shift of the self-energy in Hartree (shape: ``(nushell,)``)."""

    kpair: Tensor = child()
    """Element-pair-specific parameters for scaling the Hamiltonian (shape: ``(nunique, nunique)``)."""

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
    ) -> Tensor:
        r"""
        Build the shared GFN1/GFN2 extended-Hueckel (EHT) core Hamiltonian
        :math:`H^0`.

        Implements Eqs. 23, 24, 28, and 29 of the GFN1-xTB paper (S. Grimme,
        C. Bannwarth, P. Shushkov, *J. Chem. Theory Comput.* 2017, 13,
        1989-2009), with the linear coordination-number self-energy shift
        adapted to match the GFN2-xTB / ``tblite`` convention:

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
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        overlap : Tensor | None
            AO overlap matrix of shape ``(..., nao, nao)``. If ``None``,
            returns the pre-overlap core Hamiltonian factors without
            multiplying the off-site blocks by :math:`S_{\mu\nu}`.
        charge : Tensor | float | int | None, optional
            Total molecular charge. Not used by the extended-Hueckel
            Hamiltonian. Defaults to ``None``.

        Returns
        -------
        Tensor
            Symmetric core Hamiltonian of shape ``(..., nao, nao)`` in
            Hartree.
        """
        # pylint: disable=unused-argument
        ihelp = self.ihelp

        # masks
        atom_mask = real_pairs(self.numbers, mask_diagonal=True)
        shell_mask = real_pairs(
            ihelp.spread_atom_to_shell(self.numbers), mask_diagonal=False
        )
        shell_diagonal = ihelp.spread_atom_to_shell(atom_mask, dim=(-2, -1))
        zero = torch.tensor(0.0, device=positions.device, dtype=positions.dtype)

        # ----------------
        # Eq.29: H_(mu,mu)
        # ----------------
        if self.cn is None:
            cn = torch.zeros_like(
                self.numbers, device=positions.device, dtype=positions.dtype
            )
        elif isinstance(self.cn, CNModel):
            cn = self.cn(Structure(numbers=self.numbers, positions=positions))
        else:
            cn = self.cn(self.numbers, positions)

        kcn = ihelp.spread_ushell_to_shell(self.kcn)

        # formula differs from paper to be consistent with GFN2 -> "kcn" adapted
        selfenergy = ihelp.spread_ushell_to_shell(
            self.selfenergy
        ) - kcn * ihelp.spread_atom_to_shell(cn)

        # ----------------------
        # Eq.24: PI(R_AB, l, l')
        # ----------------------
        distances = storch.cdist(positions, positions, p=2)
        rad = ihelp.spread_uspecies_to_atom(self.rad)

        rr = storch.safe_divide(
            distances, rad.unsqueeze(-1) + rad.unsqueeze(-2)
        )
        rr_shell = ihelp.spread_atom_to_shell(
            torch.where(atom_mask, storch.safe_sqrt(rr), zero), (-2, -1)
        )

        shpoly = ihelp.spread_ushell_to_shell(self.shpoly)
        var_pi = (1.0 + shpoly.unsqueeze(-1) * rr_shell) * (
            1.0 + shpoly.unsqueeze(-2) * rr_shell
        )

        # --------------------
        # Eq.28: X(EN_A, EN_B)
        # --------------------
        en = ihelp.spread_uspecies_to_shell(self.en)
        var_x = torch.where(
            shell_diagonal,
            1.0
            + self.enscale
            * torch.pow(en.unsqueeze(-1) - en.unsqueeze(-2), 2.0),
            zero,
        )

        # --------------------
        # Eq.23: K_{AB}^{l,l'}
        # --------------------
        kpair = ihelp.spread_uspecies_to_shell(self.kpair, dim=(-2, -1))
        hscale = ihelp.spread_ushell_to_shell(self.hscale, dim=(-2, -1))
        valence = ihelp.spread_ushell_to_shell(self.valence)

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
        return symmetrize(hcore, force=True)


def setup_refocc(
    numbers: Tensor,
    par: ParamModule,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Gather unique-shell reference occupation numbers for ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Differentiable xTB parametrization module.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.

    Returns
    -------
    Tensor
        Unique-shell reference occupation numbers of shape ``(nushell,)``.

    Raises
    ------
    TypeError
        ``par`` is not a :class:`~dxtb._src.param.ParamModule`.
    ValueError
        ``numbers`` is not on the target device.
    """
    if not isinstance(par, ParamModule):
        raise TypeError(
            "The parametrization must be a ParamModule instance, got "
            f"{type(par).__name__}."
        )

    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    if numbers.device != target_device:
        raise ValueError("All input tensors must be on the same device")

    dd: DD = {
        "device": target_device,
        "dtype": par.dtype if dtype is None else dtype,
    }
    unique = torch.unique(numbers)
    return par.get_elem_param(unique, "refocc", pad_val=PAD).to(**dd).clone()


def get_method(par: ParamModule) -> str:
    """
    Obtain the normalized xTB method identifier of a parametrization.

    Parameters
    ----------
    par : ParamModule
        Differentiable xTB parametrization module.

    Returns
    -------
    str
        Normalized method identifier (``"gfn0"``, ``"gfn1"``, or ``"gfn2"``).

    Raises
    ------
    TypeError
        ``par`` is not a :class:`~dxtb._src.param.ParamModule`.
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
    name = par.meta.name.casefold().removesuffix("-xtb")
    if name not in ("gfn0", "gfn1", "gfn2"):
        raise ValueError(f"Unsupported Hamiltonian type: {par.meta.name}")

    return name


def validate_h0_inputs(
    method: str,
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> DD:
    """
    Validate the H0 setup inputs of ``method`` and resolve the target dd.

    Parameters
    ----------
    method : str
        Expected method name (``"gfn0"``, ``"gfn1"``, or ``"gfn2"``).
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Parametrization module, which must belong to ``method``.
    ihelp : IndexHelper
        Helper class for indexing, which must live on the target device.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.

    Returns
    -------
    DD
        Target device and dtype.

    Raises
    ------
    ValueError
        If the inputs are on different devices or ``par`` belongs to another
        method.
    RuntimeError
        If the parametrization does not specify a Hamiltonian.
    """
    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    if numbers.device != target_device or ihelp.device != target_device:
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


def shell_pair_param(
    shell: dict, label_i: str, label_j: str, dd: DD
) -> Tensor | None:
    """
    Look up a shell-pair scaling parameter in either order ("sp" or "ps"), as
    the parametrization stores each pair only once.

    Parameters
    ----------
    shell : dict
        Shell-pair parameters of the parametrization
        (``hamiltonian.xtb.shell``), keyed by pair labels such as ``"sp"``.
    label_i : str
        Angular-momentum label of the first shell (see
        :data:`ANGULAR_LABELS`).
    label_j : str
        Angular-momentum label of the second shell.
    dd : DD
        Target device and dtype.

    Returns
    -------
    Tensor | None
        Scalar scaling parameter (shape: ``()``), or ``None`` if the
        parametrization does not contain the pair.
    """
    for key in (f"{label_i}{label_j}", f"{label_j}{label_i}"):
        if key in shell:
            # view(-1)[0] keeps the value as a tensor
            return shell[key].param.view(-1)[0].to(**dd)

    return None


def gather_common_h0(
    numbers: Tensor,
    par: ParamModule,
    *,
    dd: DD,
    element_pad: int = PAD,
) -> dict[str, Tensor]:
    """
    Gather element and pair H0 tables shared across GFN0/GFN1/GFN2.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        Parametrization module.
    dd : DD
        Target device and dtype.
    element_pad : int, optional
        Padding value for the shell-resolved ``kcn`` and self-energy tables.
        Defaults to :data:`PAD`.

    Returns
    -------
    dict[str, Tensor]
        Keyword arguments for :class:`H0Setup`: ``numbers`` (shape:
        ``(..., nat)``), ``rad`` and ``en`` (shape: ``(nunique,)``), the
        scalar ``enscale``, ``valence``, ``kcn``, ``selfenergy``, and
        ``shpoly`` (shape: ``(nushell,)``), and ``kpair`` (shape:
        ``(nunique, nunique)``). Energies are converted from eV to Hartree.
    """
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

    # shell-pair-resolved pair parameters
    # Tensor.tolist() requires storage and fails for the GradTrackingTensor
    # produced when Model.setup runs inside torch.func.grad (notably on older
    # supported PyTorch versions). Atomic numbers are structural integer
    # inputs, so extract their scalar values individually for the pair lookup.
    kpair = par.get_pair_param([int(num) for num in unique]).to(**dd)

    # unit conversion (dxtb keeps H0 in Hartree; parameter tables are in eV)
    return {
        "numbers": numbers.clone(),
        "rad": rad,
        "en": en.clone(),
        "enscale": enscale,
        "valence": valence.clone(),
        "kcn": kcn * EV2AU,
        "selfenergy": selfenergy * EV2AU,
        "shpoly": shpoly.clone(),
        "kpair": kpair,
    }
