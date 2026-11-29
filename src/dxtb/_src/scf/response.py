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
"""System-independent SCF linear- and second-order response kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from dxtb import IndexHelper
from dxtb._src.components.interactions import Charges, Interaction, Potential
from dxtb._src.components.interactions.base import (
    accumulate_interaction_potentials,
)
from dxtb._src.components.interactions.coulomb.multipole import AES2Cache
from dxtb._src.components.interactions.coulomb.secondorder import ES2Cache
from dxtb._src.components.interactions.coulomb.thirdorder import ES3Cache
from dxtb._src.components.interactions.dispersion.d4sc import (
    DispersionD4SCCache,
)
from dxtb._src.components.interactions.field.efield import ElectricFieldCache
from dxtb._src.components.interactions.field.efieldgrad import (
    ElectricFieldGradCache,
)
from dxtb._src.components.interactions.solvation.alpb import (
    GeneralizedBornCache,
)
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import disable_functorch

from .data import InteractionEntry, SCFInputs, SCFStep
from .map import potential_to_hamiltonian

__all__ = [
    "SYM_A",
    "SYM_B",
    "SYM_PAIRS",
    "SecondOrderCPSCF",
    "build_analytic_chi0",
    "build_analytic_hardness_k",
    "daleckii_krein_weights",
    "delta_fock_batch",
    "entries_potential_flat",
    "multipole_dims",
    "pack_multipoles",
    "solve_lu_cpscf",
    "solve_second_order_cpscf",
    "unpack_multipoles_to_charges",
    "unpack_multipoles_to_potential",
]

SYM_PAIRS = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))
SYM_A = (0, 1, 1, 2, 2, 2)
SYM_B = (0, 0, 1, 0, 1, 2)


@dataclass(frozen=True)
class SecondOrderCPSCF:
    """Batched 1st- ``(3, ...)`` and 2nd-order ``(6, ...)`` CPSCF tensors."""

    d1: Tensor
    q1: Tensor
    v1: Tensor
    d2: Tensor
    w2: Tensor
    q2: Tensor
    v2: Tensor
    q1_at: Tensor
    q2_at: Tensor


def multipole_dims(inputs: SCFInputs) -> tuple[int, int, bool, bool]:
    """Return ``(nao, nat, has_dip, has_quad)`` for ``inputs``."""
    ints = inputs.integrals
    return (
        int(inputs.n0.shape[-1]),
        int(inputs.numbers.shape[-1]),
        ints.dipole is not None,
        ints.quadrupole is not None,
    )


def pack_multipoles(
    mono: Tensor, dip: Tensor | None, quad: Tensor | None, inputs: SCFInputs
) -> Tensor:
    """Pack raw unscaled ``(mono, dip, quad)`` multipoles into a 1D vector."""
    nao, nat, has_dip, has_quad = multipole_dims(inputs)
    parts = [mono.reshape(nao)]
    if has_dip:
        parts.append(
            mono.new_zeros((3 * nat,)) if dip is None else dip.reshape(3 * nat)
        )
    if has_quad:
        parts.append(
            mono.new_zeros((6 * nat,))
            if quad is None
            else quad.reshape(6 * nat)
        )
    return torch.cat(parts, dim=0)


def _split_multipoles(
    flat: Tensor, inputs: SCFInputs
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    nao, nat, has_dip, has_quad = multipole_dims(inputs)
    dip = flat[nao : nao + 3 * nat].reshape(nat, 3) if has_dip else None
    off = nao + (3 * nat if has_dip else 0)
    quad = flat[off : off + 6 * nat].reshape(nat, 6) if has_quad else None
    return flat[:nao], dip, quad


def unpack_multipoles_to_charges(q_flat: Tensor, inputs: SCFInputs) -> Charges:
    """Unpack a flat multipole charge vector into ``Charges``."""
    mono, dip, quad = _split_multipoles(q_flat, inputs)
    return Charges(mono=mono, dipole=dip, quad=quad)


def unpack_multipoles_to_potential(
    v_flat: Tensor, inputs: SCFInputs
) -> Potential:
    """Unpack a flat multipole potential vector into ``Potential``."""
    mono, dip, quad = _split_multipoles(v_flat, inputs)
    return Potential(mono=mono, dipole=dip, quad=quad)


def delta_fock_batch(
    v_cols: Tensor,
    mats: IntegralMatrices,
    ihelp: IndexHelper,
    nao: int,
    nat: int,
) -> Tensor:
    """Build ``(k, nao, nao)`` Fock variations from ``(npot, k)`` potentials."""
    k = int(v_cols.shape[1])
    vm = v_cols[:nao].mT
    h = -0.5 * mats.overlap.unsqueeze(0) * (vm.unsqueeze(-1) + vm.unsqueeze(-2))
    off = nao
    for m_int, n_c in ((mats.dipole, 3), (mats.quadrupole, 6)):
        if m_int is None:
            continue
        vp = v_cols[off : off + n_c * nat].mT.reshape(k, nat, n_c)
        off += n_c * nat
        sp = ihelp.spread_atom_to_orbital(vp, dim=-2, extra=True)
        cm = 0.5 * (m_int.unsqueeze(0) * sp.mT.unsqueeze(-2)).sum(dim=-3)
        h = h - (cm + cm.mT)
    return h


def entries_potential_flat(
    q_flat: Tensor,
    *,
    entries: tuple[InteractionEntry, ...],
    inputs: SCFInputs,
) -> Tensor:
    """Evaluate and pack multipole potentials across ``entries`` at ``q_flat``."""
    ch = unpack_multipoles_to_charges(q_flat, inputs)
    pot = accumulate_interaction_potentials(entries, ch, inputs.index)
    assert pot.mono is not None
    return pack_multipoles(pot.mono, pot.dipole, pot.quad, inputs)


def _daleckii_krein_ch(
    emo: Tensor, occ: Tensor, kt: Tensor, smear: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Return per-channel ``(gamma_ch, w_ch, inv_w_sum)`` MO response weights."""
    nao = int(emo.shape[-1])
    de = emo.unsqueeze(-1) - emo.unsqueeze(-2)
    df = occ.unsqueeze(-1) - occ.unsqueeze(-2)
    if not smear:
        far = de.abs().unsqueeze(-3) > 1.0e-11
        safe_de = torch.where(far, de.unsqueeze(-3), 1.0)
        return (
            torch.where(far, df / safe_de, 0.0),
            torch.zeros_like(occ),
            emo.new_zeros(occ.shape[:-1]),
        )

    s_kt = kt.to(device=emo.device, dtype=emo.dtype)
    w_ch = occ * (1.0 - occ) / s_kt
    u = 0.5 * de / s_kt
    near = u.abs() < 1.0e-4
    div = df / torch.where(near, 1.0, de).unsqueeze(-3)
    w_mid = 0.5 * (w_ch.unsqueeze(-1) + w_ch.unsqueeze(-2))
    s_mid = 0.5 * (occ.unsqueeze(-1) + occ.unsqueeze(-2))
    local = -w_mid + ((u * u).unsqueeze(-3) / 3.0) * w_mid * (
        1.0 - 6.0 * s_mid * (1.0 - s_mid)
    )
    w_sum = w_ch.sum(dim=-1)
    ok = w_sum > (4.0 * nao * torch.finfo(emo.dtype).eps / s_kt)
    inv_w_sum = torch.where(ok, 1.0 / torch.where(ok, w_sum, 1.0), 0.0)
    return torch.where(near.unsqueeze(-3), local, div), w_ch, inv_w_sum


def daleckii_krein_weights(
    emo: Tensor, occ: Tensor, kt: Tensor, smear: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute spin-summed ``(gamma_tot, w_ch, inv_w_sum)`` MO response weights.

    Why the midpoint Taylor expansion avoids ``0 / 0`` at MO degeneracies:
    The exact 2nd-order band response kernel in the converged MO basis is the
    Daleckii-Krein divided difference ``Gamma_{c,pq} = (f_{c,p} - f_{c,q}) /
    (eps_p - eps_q)``. When ``|u| = |eps_p - eps_q| / (2 k_B T) < 1e-4`` (e.g.
    3-fold degenerate ``t2`` MOs in ``Td`` ``CH4`` or ``e1g`` MOs in ``D6h``
    benzene), direct division suffers catastrophic cancellation. Expanding
    ``(sigma(m + u) - sigma(m - u)) / (2 u k_B T)`` around the midpoint ``m``
    through ``O(u^4) < 1e-16`` gives a smooth, exact ``C^infinity`` transition
    to ``f'(eps_p) = -f_{c,p}(1 - f_{c,p}) / (k_B T)``. Each spin channel ``c``
    also carries its own canonical chemical-potential conservation weight
    ``w_{c,p} = -f'_{c,p}`` so both closed-shell singlets and open-shell
    doublets/radicals (``CH4+``, ``O2``) conserve ``(n_alpha, n_beta)``.
    """
    gamma_ch, w_ch, inv_w_sum = _daleckii_krein_ch(emo, occ, kt, smear)
    return gamma_ch.sum(dim=-3), w_ch, inv_w_sum


def _atom_orbital_pad_table(
    orb_to_atom: Tensor, nat: int
) -> tuple[Tensor, Tensor]:
    """Build static ``(nat, max_ao_per_atom)`` index and mask tables on host."""
    with disable_functorch():
        dev = orb_to_atom.device
        max_b = int(torch.bincount(orb_to_atom, minlength=nat).max().item())
        idx_tab = torch.zeros((nat, max_b), dtype=torch.int64, device=dev)
        mask_tab = torch.zeros((nat, max_b), dtype=torch.bool, device=dev)
        offsets = [0] * nat
        for orb_i, at_i in enumerate(orb_to_atom.tolist()):
            slot = offsets[at_i]
            idx_tab[at_i, slot] = orb_i
            mask_tab[at_i, slot] = True
            offsets[at_i] = slot + 1
        return idx_tab, mask_tab


def build_analytic_chi0(
    inputs: SCFInputs,
    coeffs: Tensor,
    gamma_tot: Tensor,
    w_ch: Tensor,
    inv_w_sum: Tensor,
) -> Tensor:
    """Assemble bare susceptibility ``chi0 = dq/dV`` via atom-blocked BLAS.

    Grouping orbitals by atom ``(nat, max_ao_per_atom)`` contracts atom-centered
    dipole and quadrupole integrals directly into ``(nat, 3|6, nao, nao)``
    blocks via batched BLAS ``matmul`` without allocating ``O(nao^3)`` 4D
    intermediate tensors.
    """
    ints = inputs.integrals
    nao, nat, has_dip, has_quad = multipole_dims(inputs)
    sc = ints.overlap @ coeffs
    blocks = [
        -0.5
        * (
            sc.unsqueeze(-1) * coeffs.unsqueeze(-2)
            + coeffs.unsqueeze(-1) * sc.unsqueeze(-2)
        )
    ]
    if has_dip or has_quad:
        orb_to_atom = inputs.index._fast_idx_1d("orb_to_at")
        assert orb_to_atom is not None
        idx_tab, mask_tab = _atom_orbital_pad_table(orb_to_atom, nat)
        mask_dt = mask_tab.to(dtype=coeffs.dtype)
        c_at = coeffs.index_select(0, idx_tab.reshape(-1)).reshape(
            nat, idx_tab.shape[1], nao
        ) * mask_dt.unsqueeze(-1)
        for m_int, n_comp in ((ints.dipole, 3), (ints.quadrupole, 6)):
            if m_int is None:
                continue
            t_mp = coeffs.mT.unsqueeze(-3) @ m_int
            t_at = (
                t_mp.index_select(-1, idx_tab.reshape(-1))
                .reshape(n_comp, nao, nat, idx_tab.shape[1])
                .permute(2, 0, 1, 3)
            ) * mask_dt[:, None, None, :]
            tc = t_at @ c_at.unsqueeze(1)
            blocks.append((-0.5 * (tc + tc.mT)).reshape(n_comp * nat, nao, nao))

    m_all = torch.cat(blocks, dim=0)
    m_flat = m_all.reshape(m_all.shape[0], nao * nao)
    chi0 = m_flat @ (m_flat * gamma_tot.reshape(1, nao * nao)).mT
    if inputs.fermi_settings is not None and inputs.fermi_settings.smear:
        mw = torch.diagonal(m_all, dim1=-2, dim2=-1) @ w_ch.mT
        chi0 = chi0 + (mw * inv_w_sum.unsqueeze(0)) @ mw.mT
    return 0.5 * (chi0 + chi0.mT)


def _d4sc_atom_pot(
    qat: Tensor, *, comp: Interaction, cache: DispersionD4SCCache
) -> Tensor:
    return comp.get_monopole_atom_potential(cache, qat)


def build_analytic_hardness_k(inputs: SCFInputs, q_flat: Tensor) -> Tensor:
    """Assemble symmetric interaction kernel ``K = dV/dq = d^2E_int/dq^2``."""
    ihelp = inputs.index
    orb_to_atom = ihelp._fast_idx_1d("orb_to_at")
    orb_to_shell = ihelp._fast_idx_1d("orb_to_sh")
    assert orb_to_atom is not None and orb_to_shell is not None
    nao, nat, has_dip, has_quad = multipole_dims(inputs)
    npot = int(q_flat.shape[0])
    qsh = ihelp.reduce_orbital_to_shell(q_flat[:nao])
    qat = ihelp.reduce_shell_to_atom(qsh)

    k_atom: Tensor | None = None
    k_shell: Tensor | None = None
    k_mat = q_flat.new_zeros((npot, npot))
    other_entries: list[InteractionEntry] = []

    for ent in inputs.interactions:
        c = ent.cache
        if isinstance(c, (ElectricFieldCache, ElectricFieldGradCache)):
            continue
        if isinstance(c, ES2Cache):
            if c.shell_resolved:
                k_shell = c.mat if k_shell is None else (k_shell + c.mat)
            else:
                k_atom = c.mat if k_atom is None else (k_atom + c.mat)
        elif isinstance(c, ES3Cache):
            d3 = torch.diag_embed(
                2.0 * c.hd * (qsh if c.shell_resolved else qat)
            )
            if c.shell_resolved:
                k_shell = d3 if k_shell is None else (k_shell + d3)
            else:
                k_atom = d3 if k_atom is None else (k_atom + d3)
        elif isinstance(c, GeneralizedBornCache):
            gb = 0.5 * (c.mat + c.mat.mT)
            k_atom = gb if k_atom is None else (k_atom + gb)
        elif isinstance(c, DispersionD4SCCache):
            d4_pot_fn = partial(_d4sc_atom_pot, comp=ent.component, cache=c)
            k_d4 = torch.func.jacrev(d4_pot_fn)(qat)
            d4_sym = 0.5 * (k_d4 + k_d4.mT)
            k_atom = d4_sym if k_atom is None else (k_atom + d4_sym)
        elif isinstance(c, AES2Cache) and has_dip and has_quad:
            d1, d2 = nao, nao + 3 * nat
            dd = (
                c.amat_dd_2d
                if c.amat_dd_2d is not None
                else c.amat_dd.movedim(-2, -3)
                .contiguous()
                .reshape(3 * nat, 3 * nat)
            )
            k_od = c.amat_sd.reshape(nat, 3 * nat).index_select(0, orb_to_atom)
            k_oq = c.amat_sq.reshape(nat, 6 * nat).index_select(0, orb_to_atom)
            dk_d = (2.0 * c.dkernel).expand(nat, 3).reshape(3 * nat)
            q_sc = qat.new_tensor([1.0, 2.0, 1.0, 2.0, 2.0, 1.0])
            k_mat[:d1, d1:d2] += k_od
            k_mat[d1:d2, :d1] += k_od.mT
            k_mat[:d1, d2:] += k_oq
            k_mat[d2:, :d1] += k_oq.mT
            k_mat[d1:d2, d1:d2] += 0.5 * (dd + dd.mT) + torch.diag_embed(dk_d)
            k_mat[d2:, d2:] += torch.diag_embed(
                (2.0 * c.qkernel * q_sc).reshape(6 * nat)
            )
        else:
            other_entries.append(ent)

    if k_shell is not None:
        k_mat[:nao, :nao] += k_shell.index_select(0, orb_to_shell).index_select(
            1, orb_to_shell
        )
    if k_atom is not None:
        k_mat[:nao, :nao] += k_atom.index_select(0, orb_to_atom).index_select(
            1, orb_to_atom
        )
    if other_entries:
        other_fn = partial(
            entries_potential_flat, entries=tuple(other_entries), inputs=inputs
        )
        k_mat = k_mat + torch.func.jacrev(other_fn)(q_flat)
    return 0.5 * (k_mat + k_mat.mT)


def solve_lu_cpscf(
    chi0: Tensor,
    k_mat: Tensor,
    rhs_v: Tensor,
    rhs_q: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Solve Schur-complement CPSCF ``(I - K chi0) J_V = rhs_v + K rhs_q``."""
    eye_p = torch.eye(chi0.shape[0], dtype=chi0.dtype, device=chi0.device)
    lhs = eye_p - (k_mat @ chi0)
    rhs = rhs_v if rhs_q is None else (rhs_v + (k_mat @ rhs_q))
    jv = torch.linalg.solve(lhs, rhs)
    jq = (chi0 @ jv) if rhs_q is None else ((chi0 @ jv) + rhs_q)
    return jq, jv, lhs


def _fermi_d1_sorted(xa: Tensor, xb: Tensor, s_kt: Tensor) -> Tensor:
    """Evaluate 1st Fermi divided difference on dimensionless ``xa >= xb``."""
    fa, fb = torch.sigmoid(-xa.clamp(-500.0, 500.0)), torch.sigmoid(
        -xb.clamp(-500.0, 500.0)
    )
    u = 0.5 * (xa - xb)
    near = u.abs() < 1.0e-4
    div = (fa - fb) / torch.where(near, 1.0, (xa - xb) * s_kt)
    w_mid = 0.5 * (fa * (1.0 - fa) + fb * (1.0 - fb)) / s_kt
    s_mid = 0.5 * (fa + fb)
    loc = -w_mid + (u * u / 3.0) * w_mid * (1.0 - 6.0 * s_mid * (1.0 - s_mid))
    return torch.where(near, loc, div)


def _daleckii_krein_triplet_weights(
    emo: Tensor, gamma_ch: Tensor, kt: Tensor, smear: bool, fermi_state: Any
) -> Tensor:
    """Compute degenerate-safe 2nd-order MO divided differences ``Gamma^{(2)}_{c,pqr}``.

    Why sorting ``(x_p, x_r, x_q) -> x_0 <= x_1 <= x_2`` eliminates all ``0/0``
    singularities:
    The 2nd divided difference ``g^{[2]}(eps_p, eps_r, eps_q)`` of the Fermi
    occupation function is totally symmetric in its 3 arguments. After sorting
    ``x_0 <= x_1 <= x_2``, ``x_2 - x_0`` is the maximum pairwise gap: if
    ``x_2 - x_0 < 1e-3``, the Hermite-Genocchi simplex expansion around the
    centroid ``x_m`` evaluates to ``O(1e-15)`` with zero divisions; otherwise
    ``(x_2 - x_0) k_B T`` is bounded away from zero while ``_fermi_d1_sorted``
    handles any degenerate pair ``x_1 == x_0`` or ``x_2 == x_1`` smoothly.
    """
    nao = int(emo.shape[-1])
    if not smear:
        de = emo.unsqueeze(-1) - emo.unsqueeze(-2)
        g_pr, g_rq = gamma_ch.unsqueeze(-1), gamma_ch.unsqueeze(-3)
        de_pq, de_pr = de.unsqueeze(-2).unsqueeze(0), de.unsqueeze(
            -1
        ).unsqueeze(0)
        far_pq, far_pr = de_pq.abs() > 1.0e-11, de_pr.abs() > 1.0e-11
        div_pq = (g_pr - g_rq) / torch.where(far_pq, de_pq, 1.0)
        lim_pq = -g_pr / torch.where(far_pr, de_pr, 1.0)
        return torch.where(far_pq, div_pq, torch.where(far_pr, lim_pq, 0.0))

    assert fermi_state is not None
    s_kt = kt.to(device=emo.device, dtype=emo.dtype)
    mu_ch = (
        fermi_state.chemical_potential_ref
        + fermi_state.chemical_potential_offset
    ).to(device=emo.device, dtype=emo.dtype)
    act_ch = fermi_state.active.to(device=emo.device).squeeze(-1)
    x = (emo.unsqueeze(0) - mu_ch.squeeze(-1).unsqueeze(-1)) / s_kt
    shp = (2, nao, nao, nao)
    x0, x1, x2 = torch.sort(
        torch.stack(
            (
                x[:, :, None, None].expand(shp),
                x[:, None, :, None].expand(shp),
                x[:, None, None, :].expand(shp),
            ),
            dim=-1,
        ),
        dim=-1,
    ).values.unbind(dim=-1)
    span = x2 - x0
    close3 = span < 1.0e-3
    div2 = (
        _fermi_d1_sorted(x2, x1, s_kt) - _fermi_d1_sorted(x1, x0, s_kt)
    ) / torch.where(close3, 1.0, span * s_kt)
    xm = (x0 + x1 + x2) / 3.0
    fm = torch.sigmoid(-xm.clamp(-500.0, 500.0))
    p2 = fm * (1.0 - fm)
    sig2 = p2 * (1.0 - 2.0 * fm)
    var_x = (x0 - xm) ** 2 + (x1 - xm) ** 2 + (x2 - xm) ** 2
    loc2 = (0.5 * sig2 + (1.0 / 48.0) * sig2 * (1.0 - 12.0 * p2) * var_x) / (
        s_kt * s_kt
    )
    return torch.where(
        act_ch[:, None, None, None], torch.where(close3, loc2, div2), 0.0
    )


def _entries_potential_jvp(
    q_flat: Tensor,
    *,
    entries: tuple[InteractionEntry, ...],
    inputs: SCFInputs,
    tangent: Tensor,
) -> Tensor:
    """Directional derivative ``dV(q)[tangent]`` of multipole potentials."""
    pot_fn = partial(entries_potential_flat, entries=entries, inputs=inputs)
    return torch.func.jvp(pot_fn, (q_flat,), (tangent,))[1]


def solve_second_order_cpscf(
    inputs: SCFInputs,
    step: SCFStep,
    pot0: Potential,
    q_flat: Tensor,
    jq_1: Tensor,
    jv_1: Tensor,
    k_mat: Tensor,
    chi0: Tensor,
    lhs: Tensor,
    w_ch: Tensor,
    inv_w_sum: Tensor,
) -> SecondOrderCPSCF:
    """Solve batched 6-pair 2nd-order CPSCF ``lhs V_2 = K eta_q + eta_V``."""
    jvp_1 = [
        partial(
            _entries_potential_jvp,
            entries=inputs.interactions,
            inputs=inputs,
            tangent=jq_1[:, b],
        )
        for b in range(3)
    ]
    eta_v_mat = torch.stack(
        [
            torch.func.jvp(jvp_1[b], (q_flat,), (jq_1[:, a],))[1]
            for a, b in SYM_PAIRS
        ],
        dim=-1,
    )

    with torch.no_grad():
        ints, coeffs = inputs.integrals, step.coefficients
        nao, nat, has_dip, has_quad = multipole_dims(inputs)
        fcfg = inputs.fermi_settings
        smear = fcfg is not None and fcfg.smear
        kt = fcfg.kt if fcfg is not None else coeffs.new_zeros(())
        h0 = potential_to_hamiltonian(
            ints.hcore,
            ints.overlap,
            ints.dipole,
            ints.quadrupole,
            inputs.index,
            pot0,
        )
        inv_s0 = inputs.inverse_cholesky.mT @ inputs.inverse_cholesky

        gamma_ch, _, _ = _daleckii_krein_ch(
            step.emo, step.occupation, kt, smear
        )
        gamma_tot = gamma_ch.sum(dim=-3)
        gamma2_ch = _daleckii_krein_triplet_weights(
            step.emo, gamma_ch, kt, smear, step.fermi_state
        )

        dh1 = delta_fock_batch(jv_1, ints, inputs.index, nao, nat)
        a_mo = coeffs.mT @ dh1 @ coeffs
        if smear:
            mu1 = inv_w_sum.unsqueeze(0) * (
                torch.diagonal(a_mo, dim1=-2, dim2=-1) @ w_ch.mT
            )
            a_eff = a_mo.unsqueeze(1) - torch.diag_embed(
                mu1.unsqueeze(-1).expand(3, 2, nao)
            )
        else:
            a_eff = a_mo.unsqueeze(1).expand(3, 2, nao, nao)
        d1_raw = coeffs @ (gamma_ch.unsqueeze(0) * a_eff).sum(dim=1) @ coeffs.mT
        d1 = 0.5 * (d1_raw + d1_raw.mT)

        idx_a = torch.tensor(SYM_A, device=coeffs.device)
        idx_b = torch.tensor(SYM_B, device=coeffs.device)
        ae_a, ae_b = a_eff.index_select(0, idx_a), a_eff.index_select(0, idx_b)
        sym_ab = ae_a.unsqueeze(-1) * ae_b.unsqueeze(-3) + ae_b.unsqueeze(
            -1
        ) * ae_a.unsqueeze(-3)
        y_ch = (gamma2_ch.unsqueeze(0) * sym_ab).sum(dim=-2)
        if smear:
            mu2 = -inv_w_sum.unsqueeze(0) * torch.diagonal(
                y_ch, dim1=-2, dim2=-1
            ).sum(-1)
            eta_mo = (
                y_ch + torch.diag_embed(w_ch.unsqueeze(0) * mu2.unsqueeze(-1))
            ).sum(dim=1)
        else:
            eta_mo = y_ch.sum(dim=1)
        ed_raw = coeffs @ eta_mo @ coeffs.mT
        eta_d = 0.5 * (ed_raw + ed_raw.mT)

        q_parts = [-(eta_d * ints.overlap.mT.unsqueeze(0)).sum(dim=-1)]
        if has_dip:
            assert ints.dipole is not None
            do = -(eta_d.unsqueeze(1) * ints.dipole.mT.unsqueeze(0)).sum(-1).mT
            q_parts.append(
                inputs.index.reduce_orbital_to_atom(
                    do, extra=True, dim=-2
                ).reshape(6, 3 * nat)
            )
        if has_quad:
            assert ints.quadrupole is not None
            qo = (
                -(eta_d.unsqueeze(1) * ints.quadrupole.mT.unsqueeze(0))
                .sum(-1)
                .mT
            )
            q_parts.append(
                inputs.index.reduce_orbital_to_atom(
                    qo, extra=True, dim=-2
                ).reshape(6, 6 * nat)
            )
        eta_q_mat = torch.cat(q_parts, dim=-1).mT
        v2_mat = torch.linalg.solve(lhs, (k_mat @ eta_q_mat) + eta_v_mat)
        q2_mat = (chi0 @ v2_mat) + eta_q_mat

        dh2 = delta_fock_batch(v2_mat, ints, inputs.index, nao, nat)
        h2_mo = coeffs.mT @ dh2 @ coeffs
        dv_mo = gamma_tot.unsqueeze(0) * h2_mo
        if smear:
            mu_dv = inv_w_sum.unsqueeze(0) * (
                torch.diagonal(h2_mo, dim1=-2, dim2=-1) @ w_ch.mT
            )
            dv_mo = dv_mo + torch.diag_embed(
                (w_ch.unsqueeze(0) * mu_dv.unsqueeze(-1)).sum(dim=1)
            )
        dv_ao = coeffs @ dv_mo @ coeffs.mT
        d2 = eta_d + 0.5 * (dv_ao + dv_ao.mT)
        w2_raw = (
            d2 @ h0
            + d1.index_select(0, idx_a) @ dh1.index_select(0, idx_b)
            + d1.index_select(0, idx_b) @ dh1.index_select(0, idx_a)
            + step.density @ dh2
        ) @ inv_s0
        w2 = 0.5 * (w2_raw + w2_raw.mT)

        q1_at = inputs.index.reduce_orbital_to_atom(
            jq_1[:nao], dim=-2, extra=True
        ).mT
        q2_at = inputs.index.reduce_orbital_to_atom(
            q2_mat[:nao], dim=-2, extra=True
        ).mT
        return SecondOrderCPSCF(
            d1=d1,
            q1=jq_1,
            v1=jv_1,
            d2=d2,
            w2=w2,
            q2=q2_mat,
            v2=v2_mat,
            q1_at=q1_at,
            q2_at=q2_at,
        )
