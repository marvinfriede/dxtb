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
"""Immutable ``Node`` containers and setup helpers for SCF."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import Tensor
from tad_mctc.units.energy import KELVIN2AU

from dxtb import IndexHelper
from dxtb._src.components.interactions import (
    Charges,
    Interaction,
    MultipoleLayout,
    Potential,
)
from dxtb._src.components.interactions.base import (
    InteractionCache,
    InteractionPotentialPlan,
    build_interaction_potential_plan,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.wavefunction.filling import FermiStatus, _FermiCoreState

from .spectral import (
    _all_true_host,
    _scalar_true_host,
    symmetric_inverse_sqrt,
)

if TYPE_CHECKING:
    from dxtb.config import ConfigSCF

__all__ = [
    "Charges",
    "FermiSettings",
    "InteractionEntry",
    "MultipoleLayout",
    "Potential",
    "SCFInputs",
    "SCFResult",
    "SCFStep",
    "mask_multipole_vector",
    "setup_scf_inputs",
]


class FermiSettings(Node):
    """Immutable Fermi occupation and free-energy settings."""

    kt: Tensor = child()
    smear: bool = context()
    maxiter: int = context()
    threshold: float = context()
    diff_order: int = context()
    partition: int = context()


class InteractionEntry(Node):
    """Paired ``Interaction`` component and its precomputed ``InteractionCache``."""

    component: Interaction = child(keep_dtype=True)
    cache: InteractionCache = child(keep_dtype=True)


class SCFInputs(Node):
    """Immutable PyTree-compatible inputs for one SCF solve."""

    numbers: Tensor = child(keep_dtype=True)
    index: IndexHelper = child(keep_dtype=True)
    integrals: IntegralMatrices = child()
    n0: Tensor = child()
    nel: Tensor = child()
    occupation: Tensor = child()
    interactions: tuple[InteractionEntry, ...] = child(keep_dtype=True)
    charge_layout: MultipoleLayout = context()
    inverse_cholesky: Tensor = child()
    orbital_mask: Tensor = child(keep_dtype=True)
    fermi_settings: FermiSettings | None = child(default=None)
    potential_plan: InteractionPotentialPlan | None = context(default=None)
    all_orbitals_active: bool = context(default=False)
    all_atoms_active: bool = context(default=False)
    inv_chol_finite: bool = context(default=False)


class SCFStep(Node):
    """Single SCF map evaluation and electronic observables."""

    mapped_x: Tensor = child()
    hamiltonian: Tensor = child()
    density: Tensor = child()
    emo: Tensor = child()
    coefficients: Tensor = child()
    occupation: Tensor = child()
    charges: Charges = child()
    orbital_energy: Tensor = child()
    fermi_status: FermiStatus | None = child(default=None, keep_dtype=True)
    fermi_state: _FermiCoreState | None = child(default=None, keep_dtype=True)
    fenergy_trace: Tensor | None = child(default=None)


class SCFResult(Node):
    """Unified output container of an SCF or GFN0 single-step solve."""

    charges: Charges = child()
    coefficients: Tensor = child()
    density: Tensor = child()
    emo: Tensor = child()
    energy: Tensor = child()
    fenergy: Tensor = child()
    hamiltonian: Tensor = child()
    occupation: Tensor = child()
    potential: Potential = child()
    iterations: Tensor = child(keep_dtype=True)
    converged: Tensor = child(keep_dtype=True)
    residual: Tensor = child()
    status: Tensor = child(keep_dtype=True)
    """Failure bitmask (int64, shape: ``()``), see
    :class:`~dxtb._src.scf.status.SCFStatus`."""


def setup_scf_inputs(
    numbers: Tensor,
    integrals: IntegralMatrices,
    n0: Tensor,
    occupation: Tensor,
    nel: Tensor,
    entries: tuple[InteractionEntry, ...],
    ihelp: IndexHelper,
    config: ConfigSCF,
) -> SCFInputs:
    """Compute ``S^{-1/2}`` and build ``SCFInputs`` from validated inputs."""
    assert integrals.hcore is not None and integrals.overlap is not None
    fdt = integrals.hcore.dtype
    nat, nao = int(numbers.shape[-1]), int(n0.shape[-1])

    omask = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell).to(
        torch.bool
    )
    all_orb = _all_true_host(omask)
    all_at = _all_true_host(numbers != 0)
    ovlp = torch.where(
        omask[..., :, None] & omask[..., None, :], integrals.overlap, 0.0
    ) + torch.diag_embed((~omask).to(fdt))
    inv_chol = symmetric_inverse_sqrt(ovlp)
    ic_fin = all_orb and _scalar_true_host(
        torch.isfinite(inv_chol).all(dim=(-1, -2))
    )

    fermi: FermiSettings | None = None
    if config.fermi.etemp > 0.0:
        kt_val = float(config.fermi.etemp) * KELVIN2AU
        eps = torch.finfo(fdt).eps
        dflt_d = (
            fdt != torch.float64
            and config.fermi.diff_order == defaults.FERMI_DIFF_ORDER
        )
        d_ord = (
            min(config.fermi.diff_order, 3)
            if dflt_d
            else int(config.fermi.diff_order)
        )
        thr = (
            min(eps**0.5, 1e5 * eps, 1e-4)
            if config.fermi.thresh is None
            else float(config.fermi.thresh)
        )
        kt_t = integrals.hcore.new_tensor(kt_val)
        fermi = FermiSettings(
            kt=kt_t,
            smear=kt_val >= 3.0e-7,
            maxiter=config.fermi.maxiter,
            threshold=thr,
            diff_order=d_ord,
            partition=config.fermi.partition,
        )

    lay = MultipoleLayout(
        nao=nao,
        nat=nat,
        has_dipole=integrals.dipole is not None,
        has_quadrupole=integrals.quadrupole is not None,
    )
    pot_plan = build_interaction_potential_plan(entries)
    return SCFInputs(
        numbers=numbers,
        index=ihelp,
        integrals=integrals,
        n0=n0,
        nel=nel,
        occupation=occupation,
        interactions=entries,
        charge_layout=lay,
        inverse_cholesky=inv_chol,
        orbital_mask=omask,
        fermi_settings=fermi,
        potential_plan=pot_plan,
        all_orbitals_active=all_orb,
        all_atoms_active=all_at,
        inv_chol_finite=ic_fin,
    )


def mask_multipole_vector(
    vec: Tensor,
    layout: MultipoleLayout,
    *,
    orbital_mask: Tensor,
    atom_mask: Tensor,
) -> Tensor:
    """Zero inactive orbital/atom entries in a packed 1D multipole vector."""
    if vec.ndim < 1 or vec.shape[-1] != layout.size:
        raise ValueError(
            f"Packed multipole shape {tuple(vec.shape)} does not match "
            f"layout size {layout.size}."
        )

    mono = torch.where(orbital_mask, vec[..., : layout.nao], 0.0)
    if not layout.has_dipole and not layout.has_quadrupole:
        return mono

    lead = vec.shape[:-1]
    parts = [mono]
    off = layout.nao
    am = atom_mask.unsqueeze(-1)
    if layout.has_dipole:
        d = vec[..., off : off + 3 * layout.nat].reshape(*lead, layout.nat, 3)
        parts.append(torch.where(am, d, 0.0).reshape(*lead, 3 * layout.nat))
        off += 3 * layout.nat

    if layout.has_quadrupole:
        q = vec[..., off : off + 6 * layout.nat].reshape(*lead, layout.nat, 6)
        parts.append(torch.where(am, q, 0.0).reshape(*lead, 6 * layout.nat))

    return torch.cat(parts, dim=-1)
