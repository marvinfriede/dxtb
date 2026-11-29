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
Dispersion: D4 Three-Body Derivatives
=====================================

Exact nuclear Hessian of the three-body (ATM) D4 energy through a sparse
factorization over atom triples, used by
:func:`~dxtb._src.components.classicals.dispersion.d4.dispersion_d4_hessian`.

Plain autograd needs a backward pass per Cartesian coordinate through all
atom triples. The sparse route instead differentiates each triple with
respect to six scalar variables (three squared distances and three C6
coefficients) and assembles the Hessian with the chain rule, which is much
faster and needs far less memory for larger systems.

It applies to a single system with the plain default D4 model and only the
modelled damping parameters; the result is not differentiable itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tad_mctc import storch
from tad_mctc.convert import any_to_tensor
from tad_mctc.ncoord import cn_d4
from tad_mctc.typing import Tensor

from tad_dftd import defaults
from tad_dftd.data import R4R2
from tad_dftd.damping import DampingParam, ZeroThreeBodyD4
from tad_dftd.model.weights import weight_references_d4
from tad_dftd.reference.d4 import load_d4
from tad_dftd.threebody import atm_term

if TYPE_CHECKING:
    from .d4 import DispersionD4Setup

__all__ = ["atm_hessian"]


def atm_hessian(setup: DispersionD4Setup, positions: Tensor) -> Tensor:
    r"""
    Exact nuclear Hessian of a three-body-only (ATM) D4 term via a sparse
    6-coordinate ``(R, CN)`` factorization.

    Mathematical factorization:
    Each ordered atom triple ``t = (i < j < k)`` depends on nuclear positions
    solely through six scalar variables
    ``z_t = (r_ij^2, r_ik^2, r_jk^2, C6_ij, C6_ik, C6_jk)``, while ``C6_ab``
    depends on geometry solely through the ``N`` scalar coordination numbers
    ``CN_a(R)``:

    1. Differentiate all ``binom(N, 3)`` triangles with respect to ``z_t`` in
       decoupled scalar ``autograd.grad`` passes (1 pass for ``g_z = dE_t/dz_t``
       plus 6 column passes for the ``6 x 6`` local Hessian ``M_t = d^2E_t/dz_t^2``),
       reducing triangle differentiation from ``O(3N * N^3)`` to ``O(N^3)``.
    2. Project ``(M_rr, M_rc, M_cc)`` onto pairwise ``(R, R)``, ``(R, CN)``, and
       ``(CN, CN)`` blocks via local ``3 x 3`` / ``3 x 9`` Jacobians ``J_r`` and
       ``J_c``, then contract the ``CN`` chain rule with the ``N x 3N`` matrix
       ``J_CN = dCN/dR`` via dense BLAS GEMMs plus the analytical 2nd-derivative
       term ``sum_a (dE/dCN_a) d^2CN_a/dR^2``.

    Parameters
    ----------
    setup : DispersionD4Setup
        Setup of a single system with the plain default D4 model and no
        parameter that requires a gradient (see
        :func:`~dxtb._src.components.classicals.dispersion.d4._is_standard_atm_only`).
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``). They are not
        differentiated through.

    Returns
    -------
    Tensor
        Nuclear Hessian (shape: ``(nat, 3, nat, 3)``).
    """
    nums = setup.numbers
    nat = nums.shape[0]
    dt, dev = positions.dtype, positions.device

    s9_raw = setup.param.get("s9", defaults.D4_S9)
    if nat < 3 or not bool(s9_raw != 0.0):
        return positions.new_zeros((nat, 3, nat, 3))

    # The derivatives with respect to the triple variables use autograd on
    # detached copies; the result is assembled without a graph.
    with torch.enable_grad():
        pos = positions.detach()
        rcov_tbl = cn_d4.rcov(device=dev, dtype=dt)[nums]
        rcov_sum = rcov_tbl[:, None] + rcov_tbl[None, :]
        en_tbl = cn_d4.en(device=dev, dtype=dt)[nums]
        pw = (
            cn_d4.pair_weight(en_tbl[:, None], en_tbl[None, :])
            if cn_d4.pair_weight is not None
            else 1.0
        )
        cn_cut = float(cn_d4.cutoff)

        pmask = (
            (nums[:, None] > 0)
            & (nums[None, :] > 0)
            & (~torch.eye(nat, dtype=torch.bool, device=dev))
        )
        disp = pos[:, None, :] - pos[None, :, :]
        eye3_d = torch.zeros_like(disp)
        eye3_d[..., 0] = 1.0
        safe_disp = torch.where(pmask[:, :, None], disp, eye3_d)
        r2_0 = (safe_disp * safe_disp).sum(-1)
        r0 = torch.sqrt(r2_0)
        unit_vec = torch.where(
            pmask[:, :, None], safe_disp / r0[:, :, None], 0.0
        )
        active_cn = pmask & (r0 <= cn_cut)

        # Pairwise radial derivatives dc_pair/dr and d^2c_pair/dr^2 of CN_a.
        r_req = r0.detach().requires_grad_(True)
        c_pair = torch.where(active_cn, pw * cn_d4.count(r_req, rcov_sum), 0.0)
        (dc_pair_t,) = torch.autograd.grad(
            c_pair.sum(), r_req, create_graph=True
        )
        d2c_pair = torch.autograd.grad(dc_pair_t.sum(), r_req)[0].detach()
        c_pair = c_pair.detach()
        dc_pair = dc_pair_t.detach()
        cn0 = c_pair.sum(-1)

        # Gaussian reference weights w_a(CN_a) and their 1st/2nd CN derivatives.
        cn_req = cn0.detach().requires_grad_(True)
        model = setup.model
        ref = load_d4(
            qmod=model.qmodel, ga=model.ga, gc=model.gc, device=dev, dtype=dt
        )
        w0_t, dw0_t = weight_references_d4(
            nums,
            cn_req,
            torch.zeros_like(cn_req),
            ref,
            wf=model.wf,
            ga=model.ga,
            gc=model.gc,
            is_srev=False,
            with_dgwdcn=True,
        )
        nref = dw0_t.shape[-1]
        d2w_cols = [
            torch.autograd.grad(
                dw0_t[:, r_idx].sum(),
                cn_req,
                retain_graph=(r_idx < nref - 1),
            )[0]
            for r_idx in range(nref)
        ]
        d2w0 = torch.stack(d2w_cols, dim=-1).detach()
        w0 = w0_t.detach()
        dw0 = dw0_t.detach()

        rc6 = ref.c6[nums.unsqueeze(-1), nums.unsqueeze(-2)].detach()
        c6_0 = (rc6 * w0[:, None, :, None] * w0[None, :, None, :]).sum((-2, -1))
        # d1[a, b] = d(C6_{a,b}) / d(CN_a).
        d1 = (rc6 * dw0[:, None, :, None] * w0[None, :, None, :]).sum((-2, -1))

        combos = torch.combinations(torch.arange(nat, device=dev), r=3)
        ti, tj, tk = combos[:, 0], combos[:, 1], combos[:, 2]
        ntri = ti.numel()

        r4r2_d = R4R2(device=dev, dtype=dt)[nums]
        rd_pair = torch.sqrt(3.0 * r4r2_d[:, None] * r4r2_d[None, :])
        rd_tri = (rd_pair[ti, tj], rd_pair[ti, tk], rd_pair[tj, tk])
        s9 = any_to_tensor(s9_raw, device=dev, dtype=dt).detach()
        alp = any_to_tensor(
            setup.param.get("alp", defaults.D4_ALP), device=dev, dtype=dt
        ).detach()
        a1 = any_to_tensor(
            setup.param.get("a1", defaults.A1), device=dev, dtype=dt
        ).detach()
        a2 = any_to_tensor(
            setup.param.get("a2", defaults.A2), device=dev, dtype=dt
        ).detach()
        dparam = DampingParam(s9=s9, alp=alp, a1=a1, a2=a2)
        damp3 = ZeroThreeBodyD4()
        cut3 = torch.tensor(model.cutoff.disp3, device=dev, dtype=dt)

        # Decoupled 6-variable differentiation across all unique i < j < k triples.
        z_req = (
            torch.stack(
                [
                    r2_0[ti, tj],
                    r2_0[ti, tk],
                    r2_0[tj, tk],
                    c6_0[ti, tj],
                    c6_0[ti, tk],
                    c6_0[tj, tk],
                ],
                dim=-1,
            )
            .detach()
            .requires_grad_(True)
        )
        x1, x2, x3, y1, y2, y3 = z_req.unbind(-1)
        e_tri_sum = (
            atm_term(x1, x2, x3, rd_tri, None, damp3, dparam, cut3, 0.0)
            * storch.safe_sqrt(torch.abs(y1 * y2 * y3))
        ).sum()
        (g_z_t,) = torch.autograd.grad(e_tri_sum, z_req, create_graph=True)
        m_cols = [
            torch.autograd.grad(g_z_t[:, k].sum(), z_req, retain_graph=(k < 5))[
                0
            ]
            for k in range(6)
        ]
        m_z = torch.stack(m_cols, dim=-1).detach()
        g_z = g_z_t.detach()

    with torch.no_grad():
        idx_at = torch.arange(nat, device=dev)
        p_ij = ti * nat + tj
        p_ik = ti * nat + tk
        p_jk = tj * nat + tk
        g_r2 = (
            pos.new_zeros(nat * nat)
            .index_add(0, p_ij, g_z[:, 0])
            .index_add(0, p_ik, g_z[:, 1])
            .index_add(0, p_jk, g_z[:, 2])
            .view(nat, nat)
        )
        g_c6 = (
            pos.new_zeros(nat * nat)
            .index_add(0, p_ij, g_z[:, 3])
            .index_add(0, p_ik, g_z[:, 4])
            .index_add(0, p_jk, g_z[:, 5])
            .view(nat, nat)
        )
        g_r2_sym = g_r2 + g_r2.mT
        g_c6_sym = g_c6 + g_c6.mT

        g_cn = (g_c6_sym * d1).sum(-1)

        # J_CN[a, (b, alpha)] = d(CN_a) / d(R_{b, alpha}), shape (nat, 3 * nat).
        j_cn_3d = -dc_pair[:, :, None] * unit_vec
        j_cn_3d[idx_at, idx_at, :] = (dc_pair[:, :, None] * unit_vec).sum(1)
        j_cn = j_cn_3d.reshape(nat, 3 * nat)

        h_cn_cn = g_c6_sym * (
            rc6 * dw0[:, None, :, None] * dw0[None, :, None, :]
        ).sum((-2, -1))
        d2_diag = (
            g_c6_sym
            * (rc6 * d2w0[:, None, :, None] * w0[None, :, None, :]).sum(
                (-2, -1)
            )
        ).sum(-1)
        h_cn_cn[idx_at, idx_at] += d2_diag

        w_dc = g_cn[:, None] * dc_pair + g_cn[None, :] * dc_pair.mT
        w_d2c = g_cn[:, None] * d2c_pair + g_cn[None, :] * d2c_pair.mT
        eye33 = torch.eye(3, dtype=dt, device=dev)
        uu = unit_vec[:, :, :, None] * unit_vec[:, :, None, :]
        w_over_r = torch.where(pmask, w_dc / r0, 0.0)
        k_ab = (
            w_over_r[:, :, None, None] * (eye33[None, None, :, :] - uu)
            + w_d2c[:, :, None, None] * uu
        )
        h_cn_2nd = -k_ab.permute(0, 2, 1, 3).clone()
        h_cn_2nd[idx_at, :, idx_at, :] += k_ab.sum(1)

        hess = -2.0 * g_r2_sym[:, None, :, None] * eye33[None, :, None, :]
        hess[idx_at, :, idx_at, :] += (
            2.0 * g_r2_sym.sum(-1)[:, None, None] * eye33[None, :, :]
        )

        d_ij = 2.0 * (pos[ti] - pos[tj])
        d_ik = 2.0 * (pos[ti] - pos[tk])
        d_jk = 2.0 * (pos[tj] - pos[tk])
        z3 = torch.zeros_like(d_ij)
        jr = torch.stack(
            [
                torch.cat([d_ij, -d_ij, z3], dim=-1),
                torch.cat([d_ik, z3, -d_ik], dim=-1),
                torch.cat([z3, d_jk, -d_jk], dim=-1),
            ],
            dim=1,
        )
        z1 = torch.zeros(ntri, dtype=dt, device=dev)
        jc = torch.stack(
            [
                torch.stack([d1[ti, tj], d1[tj, ti], z1], dim=-1),
                torch.stack([d1[ti, tk], z1, d1[tk, ti]], dim=-1),
                torch.stack([z1, d1[tj, tk], d1[tk, tj]], dim=-1),
            ],
            dim=1,
        )

        m_rr, m_rc, m_cc = m_z[:, :3, :3], m_z[:, :3, 3:], m_z[:, 3:, 3:]
        atoms_t = (ti, tj, tk)

        h_rr_loc = (
            torch.bmm(jr.mT, torch.bmm(m_rr, jr))
            .view(ntri, 3, 3, 3, 3)
            .permute(0, 1, 3, 2, 4)
        )
        flat_h = pos.new_zeros((nat * nat, 3, 3))
        for a_i in range(3):
            for b_i in range(3):
                flat_h.index_add_(
                    0,
                    atoms_t[a_i] * nat + atoms_t[b_i],
                    h_rr_loc[:, a_i, b_i],
                )
        hess = hess + flat_h.view(nat, nat, 3, 3).permute(0, 2, 1, 3)

        h_cc_loc = torch.bmm(jc.mT, torch.bmm(m_cc, jc))
        flat_cc = h_cn_cn.view(nat * nat)
        for a_i in range(3):
            for b_i in range(3):
                flat_cc.index_add_(
                    0,
                    atoms_t[a_i] * nat + atoms_t[b_i],
                    h_cc_loc[:, a_i, b_i],
                )

        h_rc_loc = torch.bmm(jr.mT, torch.bmm(m_rc, jc)).view(ntri, 3, 3, 3)
        h_r_cn = pos.new_zeros((nat * nat, 3))
        for a_i in range(3):
            for b_i in range(3):
                h_r_cn.index_add_(
                    0,
                    atoms_t[a_i] * nat + atoms_t[b_i],
                    h_rc_loc[:, a_i, :, b_i],
                )
        h_r_cn_mat = (
            h_r_cn.view(nat, nat, 3).permute(0, 2, 1).reshape(3 * nat, nat)
        )

        cross = h_r_cn_mat @ j_cn
        gn_cn = cross + cross.mT + j_cn.mT @ (h_cn_cn @ j_cn)
        return hess + gn_cn.view(nat, 3, nat, 3) + h_cn_2nd
