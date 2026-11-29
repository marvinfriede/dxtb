# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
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
Dispersion: D4
==============

DFT-D4 dispersion model.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from tad_mctc import storch
from tad_mctc.autograd import is_functorch_tensor
from tad_mctc.convert import any_to_tensor
from tad_mctc.data import radii
from tad_mctc.ncoord import cn_d4, erf_count
from tad_mctc.tools import is_compiling
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import CountingFunction, Tensor, override

from dxtb import IndexHelper
from dxtb._src.scf.guess import get_eeq_guess
from dxtb._src.utils.tensors import (
    disable_functorch,
    unwrap_functorch_tensor,
)
from tad_dftd.damping import DampingParam, ZeroThreeBodyD4
from tad_dftd.threebody import atm_term

from . import _d4_adapter as d4
from ._d4_adapter import Damping
from .base import Dispersion

__all__ = [
    "LABEL_DISPERSIOND4",
    "DispersionD4",
    "DispersionD4Setup",
    "dispersion_d4_energy",
    "dispersion_d4_hessian",
    "setup_dispersion_d4",
]

LABEL_DISPERSIOND4 = "DispersionD4"


class DispersionD4Setup(Node):
    """Numbers-only values required by one classical D4 evaluation."""

    numbers: Tensor = child(keep_dtype=True)
    param: d4.Param = child()
    model: d4.model.D4Model = child()
    rcov: Tensor = child()
    r4r2: Tensor = child()
    cutoff: d4.Cutoff = child()
    counting_function: CountingFunction = context()
    damping_function: Damping = context()
    ref_charges: str = context()


def _copy_model(
    model: d4.model.D4Model, numbers: Tensor, dd: dict[str, Any]
) -> d4.model.D4Model:
    """Copy an external D4 model without changing caller-owned state."""
    return d4.model.D4Model.create(
        numbers,
        ga=model.ga,
        gc=model.gc,
        wf=model.wf.to(**dd).clone(),
        ref_charges=model.ref_charges,
        rc6=model.rc6.to(**dd).clone(),
        **dd,
    )


def setup_dispersion_d4(
    dispersion: DispersionD4,
    numbers: Tensor,
    **kwargs: Any,
) -> DispersionD4Setup:
    """Resolve element-only D4 data from an exact or extension component."""
    dd = {"device": dispersion.device, "dtype": dispersion.dtype}

    model = kwargs.pop("model", None)
    if model is not None and not isinstance(model, d4.model.D4Model):
        raise TypeError("D4: Model is not of type 'd4.model.D4Model'.")
    if model is None:
        model = d4.model.D4Model.create(
            numbers, ref_charges=dispersion.ref_charges, **dd
        )
    elif type(model) is not d4.model.D4Model:
        # Keep a caller's D4Model subclass for direct component calls.
        # Model.setup never accepts or stores a custom D4Model.
        model = model.type(dd["dtype"]).to(dd["device"])
    else:
        model = _copy_model(model, numbers, dd)

    rcov = kwargs.pop("rcov", None)
    if rcov is not None and not isinstance(rcov, Tensor):
        raise TypeError("D4: 'rcov' is not of type 'Tensor'.")
    if rcov is None:
        rcov = radii.COV_D3(**dd)[numbers]
    else:
        rcov = rcov.to(**dd).clone()

    r4r2 = kwargs.pop("r4r2", None)
    if r4r2 is not None and not isinstance(r4r2, Tensor):
        raise TypeError("D4: 'r4r2' is not of type 'Tensor'.")
    if r4r2 is None:
        r4r2 = d4.data.R4R2(**dd)[numbers]
    else:
        r4r2 = r4r2.to(**dd).clone()

    cutoff = kwargs.pop("cutoff", None)
    if cutoff is not None and not isinstance(cutoff, d4.Cutoff):
        raise TypeError("D4: 'cutoff' is not of type 'd4.Cutoff'.")
    if cutoff is None:
        cutoff = d4.Cutoff.create(**dd)
    else:
        cutoff = d4.Cutoff.create(
            cutoff.disp2.to(**dd).clone(),
            cutoff.disp3.to(**dd).clone(),
            cutoff.cn.to(**dd).clone(),
            cutoff.cn_eeq.to(**dd).clone(),
            **dd,
        )

    counting_function = kwargs.pop("counting_function", erf_count)
    damping_function = kwargs.pop(
        "damping_function", d4.damping.RationalDamping()
    )
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected D4 setup argument(s): {unknown}.")

    return DispersionD4Setup(
        numbers=numbers,
        param={key: value.clone() for key, value in dispersion.param.items()},
        model=model,
        rcov=rcov,
        r4r2=r4r2,
        cutoff=cutoff,
        counting_function=counting_function,
        damping_function=damping_function,
        ref_charges=dispersion.ref_charges,
    )


def _functorch_ad_info() -> tuple[tuple[Any, ...], int]:
    """Return active ``(Grad, Jvp)`` keys and innermost AD interpreter level."""
    ft = getattr(torch._C, "_functorch", None)
    if ft is None or not hasattr(ft, "get_interpreter_stack"):
        return (), -1
    stack = ft.get_interpreter_stack()
    if not stack:
        return (), -1
    ad_types = (ft.TransformType.Grad, ft.TransformType.Jvp)
    ad_cis = [ci for ci in stack if ci.key() in ad_types]
    if not ad_cis:
        return (), -1
    return (
        tuple(ci.key() for ci in ad_cis),
        max(ci.level() for ci in ad_cis),
    )


def _can_use_fast_atm_ad(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge: Tensor | float | int,
    q: Tensor | None,
) -> bool:
    """Return ``True`` when 1st/2nd-order ``torch.func`` AD can use sparse ATM rules.

    Why this routing check works:
    - Functorch pushes one ``Grad`` or ``Jvp`` interpreter per active transform.
      1st-order transforms (``grad``, ``vjp``, ``jacrev``, ``jvp``, ``jacfwd``)
      have ``len(ad_keys) == 1``; 2nd-order Hessians ``jacrev(grad)``,
      ``jacrev(jacrev)``, ``jacfwd(grad)``, and ``jacfwd(jacrev)`` have
      ``ad_keys == (Grad, Grad)`` or ``(Jvp, Grad)`` (inner transform is ``Grad``).
    - Order >= 3 transforms (such as 3rd-order VPT2 ``jvp(jvp(grad))``),
      ``jacrev(jacfwd)``, ``jacfwd(jacfwd)``, pure eager ``autograd.grad``,
      ``vmap`` over multiple geometries, ``torch.compile``, and trainable
      parameter setups fall through to pure-ATen ``i < j < k`` automatically.
    - Checking ``charge`` *before* ``any_to_tensor`` avoids false positives from
      functorch wrapping newly allocated scalar tensors inside an active
      interpreter.
    """
    ad_keys, _ = _functorch_ad_info()
    if not (1 <= len(ad_keys) <= 2):
        return False
    ft = torch._C._functorch
    if len(ad_keys) == 2 and ad_keys[1] != ft.TransformType.Grad:
        return False
    if isinstance(charge, Tensor) and _tensor_tracks_ad(charge):
        return False
    if not _is_standard_atm_only(setup, positions, q):
        return False
    raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
    assert raw_pos is not None
    if torch.is_grad_enabled() and raw_pos.requires_grad and len(ad_keys) >= 2:
        return False
    return True


def _outer_ad_active(inner_level: int, raw_pos_req: bool) -> bool:
    """Return ``True`` when an outer AD pass will differentiate ``backward``.

    ``grad(f)`` keeps its ``Grad`` interpreter on the stack during ``backward``,
    whereas ``jacrev(f)`` / ``vjp(f)`` pops its ``Grad`` interpreter after
    ``forward`` and runs ``vjp_fn`` under ``[Vmap]``. Recording the innermost
    forward AD level ``inner_level`` and checking ``ci.level() < inner_level``
    detects outer ``Grad``/``Jvp`` transforms across both ``jacrev(grad)`` and
    ``jacrev(jacrev)``.
    """
    ft = getattr(torch._C, "_functorch", None)
    stack = (
        ft.get_interpreter_stack()
        if ft is not None and hasattr(ft, "get_interpreter_stack")
        else None
    )
    if stack:
        ad_types = (ft.TransformType.Grad, ft.TransformType.Jvp)
        if any(
            ci.key() in ad_types and ci.level() < inner_level for ci in stack
        ):
            return True
    return raw_pos_req and torch.is_grad_enabled()


def _tensor_tracks_ad(tensor: Tensor) -> bool:
    """Return ``True`` if ``tensor`` participates in autograd or functorch AD."""
    return tensor.requires_grad or is_functorch_tensor(tensor)


def _setup_tracks_ad(setup: DispersionD4Setup) -> bool:
    """Return ``True`` when any parameter, model, or cutoff leaf tracks AD."""
    tensors: list[Tensor] = [
        setup.model.wf,
        setup.model.rc6,
        setup.rcov,
        setup.r4r2,
        setup.cutoff.disp2,
        setup.cutoff.disp3,
        setup.cutoff.cn,
        setup.cutoff.cn_eeq,
        *(v for v in setup.param.values() if isinstance(v, Tensor)),
    ]
    return any(_tensor_tracks_ad(t) for t in tensors)


def _is_standard_atm_only(
    setup: DispersionD4Setup,
    positions: Tensor,
    q: Tensor | None,
) -> bool:
    """Return ``True`` when ``setup`` is an unbatched standard ATM-only D4 term."""
    if q is not None or d4._needs_twobody(setup.param):
        return False
    if setup.numbers.ndim != 1 or positions.shape != (
        setup.numbers.numel(),
        3,
    ):
        return False
    if is_compiling() or _setup_tracks_ad(setup):
        return False
    if (
        unwrap_functorch_tensor(positions, allow_vmap=False) is None
        or unwrap_functorch_tensor(setup.numbers, allow_vmap=False) is None
    ):
        return False
    return (
        type(setup.model) is d4.model.D4Model
        and setup.counting_function is erf_count
        and type(setup.damping_function) is d4.damping.RationalDamping
    )


def _eval_d4_general(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge_tensor: Tensor,
    q: Tensor | None,
) -> Tensor:
    """Evaluate general D4 energy (skipping EEQ when two-body is inactive)."""
    if q is None and d4._needs_twobody(setup.param):
        q = get_eeq_guess(
            setup.numbers,
            positions,
            charge_tensor,
            cutoff=setup.cutoff.cn_eeq,
        )
    return d4.dftd4(
        setup.numbers,
        positions,
        charge_tensor,
        setup.param,
        model=setup.model,
        rcov=setup.rcov,
        r4r2=setup.r4r2,
        q=q,
        cn_function=cn_d4,
        cutoff=setup.cutoff,
        counting_function=setup.counting_function,
        damping_function=setup.damping_function,
    )


def _atm_grad_and_hessian(
    setup: DispersionD4Setup,
    positions: Tensor,
    *,
    with_hessian: bool = True,
    with_atom_jacobian: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    r"""
    Compute exact 1st gradient, optional 2nd Hessian, and optional atom-energy
    Jacobian of ATM-only D4 via sparse 6-coordinate ``(R, CN)`` factorization.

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
    """
    raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
    assert raw_pos is not None
    nums = setup.numbers
    nat = nums.shape[0]
    dt, dev = raw_pos.dtype, raw_pos.device

    s9_raw = setup.param.get("s9", d4.defaults.D4_S9)
    if nat < 3 or not d4._is_active_coeff(s9_raw):
        grad_z = raw_pos.new_zeros((nat, 3))
        hess_z = raw_pos.new_zeros((nat, 3, nat, 3)) if with_hessian else None
        jac_z = (
            raw_pos.new_zeros((nat, nat * 3)) if with_atom_jacobian else None
        )
        return grad_z, hess_z, jac_z

    with disable_functorch(), torch.enable_grad():
        pos = raw_pos.detach()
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
            c_pair.sum(), r_req, create_graph=with_hessian
        )
        d2c_pair = (
            torch.autograd.grad(dc_pair_t.sum(), r_req)[0].detach()
            if with_hessian
            else r0
        )
        c_pair = c_pair.detach()
        dc_pair = dc_pair_t.detach()
        cn0 = c_pair.sum(-1)

        # Gaussian reference weights w_a(CN_a) and their 1st/2nd CN derivatives.
        cn_req = cn0.detach().requires_grad_(with_hessian)
        w0_t, dw0_t = setup.model.weight_references(
            cn_req, None, with_dgwdcn=True
        )
        if with_hessian:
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
        else:
            d2w0 = w0_t.detach()
        w0 = w0_t.detach()
        dw0 = dw0_t.detach()

        rc6 = setup.model.rc6.detach()
        c6_0 = (rc6 * w0[:, None, :, None] * w0[None, :, None, :]).sum((-2, -1))
        # d1[a, b] = d(C6_{a,b}) / d(CN_a).
        d1 = (rc6 * dw0[:, None, :, None] * w0[None, :, None, :]).sum((-2, -1))

        combos = torch.combinations(torch.arange(nat, device=dev), r=3)
        ti, tj, tk = combos[:, 0], combos[:, 1], combos[:, 2]
        ntri = ti.numel()

        r4r2_d = setup.r4r2.detach()
        rd_pair = torch.sqrt(3.0 * r4r2_d[:, None] * r4r2_d[None, :])
        rd_tri = (rd_pair[ti, tj], rd_pair[ti, tk], rd_pair[tj, tk])
        s9 = any_to_tensor(s9_raw, device=dev, dtype=dt).detach()
        alp = any_to_tensor(
            setup.param.get("alp", d4.defaults.D4_ALP), device=dev, dtype=dt
        ).detach()
        a1 = any_to_tensor(
            setup.param.get("a1", d4.defaults.A1), device=dev, dtype=dt
        ).detach()
        a2 = any_to_tensor(
            setup.param.get("a2", d4.defaults.A2), device=dev, dtype=dt
        ).detach()
        dparam = DampingParam(s9=s9, alp=alp, a1=a1, a2=a2)
        damp3 = ZeroThreeBodyD4()
        cut3 = setup.cutoff.disp3.detach()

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
        (g_z_t,) = torch.autograd.grad(
            e_tri_sum, z_req, create_graph=with_hessian
        )
        if with_hessian:
            m_cols = [
                torch.autograd.grad(
                    g_z_t[:, k].sum(), z_req, retain_graph=(k < 5)
                )[0]
                for k in range(6)
            ]
            m_z = torch.stack(m_cols, dim=-1).detach()
        else:
            m_z = pos.new_empty((0,))
        g_z = g_z_t.detach()

    with disable_functorch(), torch.no_grad():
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
        f_cn_pair = (g_cn[:, None] * dc_pair + g_cn[None, :] * dc_pair.mT)[
            :, :, None
        ] * unit_vec
        grad_pos = 2.0 * (g_r2_sym[:, :, None] * safe_disp).sum(
            1
        ) + f_cn_pair.sum(1)

        # J_CN[a, (b, alpha)] = d(CN_a) / d(R_{b, alpha}), shape (nat, 3 * nat).
        j_cn: Tensor | None = None
        if with_hessian or with_atom_jacobian:
            j_cn_3d = -dc_pair[:, :, None] * unit_vec
            j_cn_3d[idx_at, idx_at, :] = (dc_pair[:, :, None] * unit_vec).sum(1)
            j_cn = j_cn_3d.reshape(nat, 3 * nat)

        atom_jac: Tensor | None = None
        if with_atom_jacobian:
            assert j_cn is not None
            # Each triangle t adds E_t / 3 to vertices ti, tj, tk.
            d_sides = (
                2.0 * (pos[ti] - pos[tj]),
                2.0 * (pos[ti] - pos[tk]),
                2.0 * (pos[tj] - pos[tk]),
            )
            side_pairs = ((ti, tj), (ti, tk), (tj, tk))
            verts = (ti, tj, tk)
            j_dir = pos.new_zeros((nat * nat, 3))
            de_dcn = pos.new_zeros((nat * nat,))
            third_gz = g_z / 3.0
            for s_idx, (sa, sb) in enumerate(side_pairs):
                gr_vec = third_gz[:, s_idx : s_idx + 1] * d_sides[s_idx]
                gc_a = third_gz[:, 3 + s_idx] * d1[sa, sb]
                gc_b = third_gz[:, 3 + s_idx] * d1[sb, sa]
                for vm in verts:
                    j_dir.index_add_(0, vm * nat + sa, gr_vec)
                    j_dir.index_add_(0, vm * nat + sb, -gr_vec)
                    de_dcn.index_add_(0, vm * nat + sa, gc_a)
                    de_dcn.index_add_(0, vm * nat + sb, gc_b)
            atom_jac = j_dir.view(nat, 3 * nat) + (de_dcn.view(nat, nat) @ j_cn)

        if not with_hessian:
            return grad_pos, None, atom_jac

        assert j_cn is not None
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
        return grad_pos, hess + gn_cn.view(nat, 3, nat, 3) + h_cn_2nd, atom_jac


class _D4DerivBox:
    """Opaque non-PyTree holder for detached 1st/2nd ATM derivatives."""

    __slots__ = ("atom_jac", "grad_pos")

    def __init__(self) -> None:
        self.grad_pos: Tensor | None = None
        self.atom_jac: Tensor | None = None


class _FastATMGrad(torch.autograd.Function):
    """Differentiable 1st-order ATM nuclear gradient with sparse 2nd-order rule."""

    @staticmethod
    def forward(
        positions: Tensor, setup: DispersionD4Setup, box: _D4DerivBox
    ) -> tuple[Tensor, Tensor]:
        grad_pos, hess_pos, _ = _atm_grad_and_hessian(
            setup, positions, with_hessian=True
        )
        assert hess_pos is not None
        box.grad_pos = grad_pos
        return grad_pos, hess_pos

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[Tensor, DispersionD4Setup, _D4DerivBox],
        output: tuple[Tensor, Tensor],
    ) -> None:
        _, hess_pos = output
        ctx.mark_non_differentiable(hess_pos)
        ctx.save_for_backward(hess_pos)
        ctx.save_for_forward(hess_pos)

    @staticmethod
    def backward(
        ctx: Any, v_pos: Tensor, _v_hess: Tensor | None
    ) -> tuple[Tensor, None, None]:
        (hess_pos,) = ctx.saved_tensors
        nat = hess_pos.shape[0]
        dof = nat * 3
        vf = v_pos.reshape(*v_pos.shape[:-2], dof)
        return (vf @ hess_pos.reshape(dof, dof)).reshape_as(v_pos), None, None

    @staticmethod
    def jvp(ctx: Any, dpos: Tensor, *_unused: Any) -> tuple[Tensor, None]:
        (hess_pos,) = ctx.saved_for_forward
        nat = hess_pos.shape[0]
        dof = nat * 3
        df = dpos.reshape(*dpos.shape[:-2], dof)
        dh = (df @ hess_pos.reshape(dof, dof).mT).reshape_as(dpos)
        return dh, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        positions: Tensor,
        setup: DispersionD4Setup,
        box: _D4DerivBox,
    ) -> tuple[tuple[Tensor, Tensor], tuple[int | None, int | None]]:
        if in_dims[0] is None:
            grad_pos, hess_pos = _FastATMGrad.apply(positions, setup, box)
            return (grad_pos, hess_pos), (None, None)
        raise NotImplementedError("Batched positions use pure-ATen D4.")


class _FastATMEnergy(torch.autograd.Function):
    """Atom-resolved ATM energy routing 1st/2nd ``torch.func`` AD to sparse rules."""

    @staticmethod
    def forward(
        positions: Tensor,
        setup: DispersionD4Setup,
        need_1st_jac: bool,
        inner_level: int,
        raw_pos_req: bool,
        box: _D4DerivBox,
    ) -> Tensor:
        raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
        assert raw_pos is not None
        with disable_functorch(), torch.no_grad():
            pos_d = raw_pos.detach()
            energy = _eval_d4_general(setup, pos_d, pos_d.new_tensor(0.0), None)
        if need_1st_jac:
            grad_pos, _, atom_jac = _atm_grad_and_hessian(
                setup, pos_d, with_hessian=False, with_atom_jacobian=True
            )
            assert atom_jac is not None
            box.grad_pos = grad_pos
            box.atom_jac = atom_jac
        return energy

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[Tensor, DispersionD4Setup, bool, int, bool, _D4DerivBox],
        output: Tensor,
    ) -> None:
        positions, setup, _, inner_level, raw_pos_req, box = inputs
        ctx.save_for_backward(positions)
        ctx.setup = setup
        ctx.inner_level = inner_level
        ctx.raw_pos_req = raw_pos_req
        ctx.box = box

    @staticmethod
    def backward(
        ctx: Any, grad_atom: Tensor
    ) -> tuple[Tensor, None, None, None, None, None]:
        (positions,) = ctx.saved_tensors
        g_raw = unwrap_functorch_tensor(grad_atom, allow_vmap=True)
        is_uniform = g_raw is not None and bool(
            torch.all(g_raw == g_raw[..., :1])
        )
        outer_ad = _outer_ad_active(ctx.inner_level, ctx.raw_pos_req)
        if not is_uniform:
            if not outer_ad:
                assert ctx.box.atom_jac is not None
                nat = positions.shape[-2]
                g_pos = (grad_atom @ ctx.box.atom_jac).reshape(
                    *grad_atom.shape[:-1], nat, 3
                )
                return g_pos, None, None, None, None, None

            fn = partial(_eval_d4_atm_pos, setup=ctx.setup)
            _, vjp_fn = torch.func.vjp(fn, positions)
            (g_pos,) = vjp_fn(grad_atom)
            return g_pos, None, None, None, None, None

        scale = grad_atom[..., :1].unsqueeze(-1)
        if not outer_ad:
            assert ctx.box.grad_pos is not None
            return scale * ctx.box.grad_pos, None, None, None, None, None

        grad_pos, _ = _FastATMGrad.apply(positions, ctx.setup, ctx.box)
        return scale * grad_pos, None, None, None, None, None

    @staticmethod
    def jvp(ctx: Any, dpos: Tensor, *_unused: Any) -> Tensor:
        assert ctx.box.atom_jac is not None
        atom_jac = ctx.box.atom_jac
        dof = atom_jac.shape[1]
        df = dpos.reshape(*dpos.shape[:-2], dof)
        return df @ atom_jac.mT

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        positions: Tensor,
        setup: DispersionD4Setup,
        need_1st_jac: bool,
        inner_level: int,
        raw_pos_req: bool,
        box: _D4DerivBox,
    ) -> tuple[Tensor, int | None]:
        if in_dims[0] is None:
            out = _FastATMEnergy.apply(
                positions,
                setup,
                need_1st_jac,
                inner_level,
                raw_pos_req,
                box,
            )
            return out, None
        raise NotImplementedError("Batched positions use pure-ATen D4.")


def _eval_d4_atm_pos(pos: Tensor, *, setup: DispersionD4Setup) -> Tensor:
    """Evaluate ATM-only D4 atom energies at ``pos`` for VJP fallback."""
    return _eval_d4_general(setup, pos, pos.new_tensor(0.0), None)


def _eval_d4_total_energy(
    pos: Tensor,
    *,
    setup: DispersionD4Setup,
    charge_tensor: Tensor,
    q: Tensor | None,
) -> Tensor:
    """Evaluate scalar total D4 energy at ``pos`` for generic Hessian AD."""
    return _eval_d4_general(setup, pos, charge_tensor, q).sum()


def dispersion_d4_energy(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge: Tensor | float | int,
    *,
    q: Tensor | None = None,
) -> Tensor:
    """Evaluate classical D4 using explicit setup and call inputs."""
    if positions.device != setup.numbers.device:
        raise RuntimeError("D4 setup and positions must be on the same device.")
    if positions.dtype != setup.rcov.dtype:
        raise RuntimeError("D4 setup and positions must have the same dtype.")

    if _can_use_fast_atm_ad(setup, positions, charge, q):
        ad_keys, inner_level = _functorch_ad_info()
        raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
        assert raw_pos is not None
        ft = torch._C._functorch
        need_1st_jac = len(ad_keys) == 1 or (ft.TransformType.Jvp in ad_keys)
        return _FastATMEnergy.apply(
            positions,
            setup,
            need_1st_jac,
            inner_level,
            bool(raw_pos.requires_grad),
            _D4DerivBox(),
        )

    charge_tensor = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )
    return _eval_d4_general(setup, positions, charge_tensor, q)


def dispersion_d4_hessian(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge: Tensor | float | int = 0.0,
    *,
    q: Tensor | None = None,
) -> Tensor:
    """
    Evaluate the analytical nuclear Hessian of classical D4 dispersion.

    Parameters
    ----------
    setup : DispersionD4Setup
        Element-only D4 setup Node from :func:`setup_dispersion_d4`.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    charge : Tensor | float | int, optional
        Total system charge. Default is ``0.0``.
    q : Tensor | None, optional
        Explicit atomic partial charges of shape ``(nat,)``.

    Returns
    -------
    Tensor
        Nuclear Hessian of shape ``(nat, 3, nat, 3)``.
    """
    if positions.device != setup.numbers.device:
        raise RuntimeError("D4 setup and positions must be on the same device.")
    if positions.dtype != setup.rcov.dtype:
        raise RuntimeError("D4 setup and positions must have the same dtype.")

    charge_ad = isinstance(charge, Tensor) and _tensor_tracks_ad(charge)
    if not charge_ad and _is_standard_atm_only(setup, positions, q):
        _, hess, _ = _atm_grad_and_hessian(setup, positions, with_hessian=True)
        assert hess is not None
        return hess

    charge_tensor = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )
    total_fn = partial(
        _eval_d4_total_energy,
        setup=setup,
        charge_tensor=charge_tensor,
        q=q,
    )
    return torch.func.jacrev(torch.func.grad(total_fn))(positions)


class DispersionD4(Dispersion):
    """Classical for the plain-PyTorch D4 dispersion term."""

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **kwargs: Any
    ) -> DispersionD4Setup:
        """Build fresh element-derived D4 setup; no component state is stored."""
        return setup_dispersion_d4(self, numbers, **kwargs)

    @override
    def get_energy(
        self,
        positions: Tensor,
        cache: DispersionD4Setup,
        q: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Evaluate D4 through the setup-based numerical implementation."""
        if not isinstance(cache, DispersionD4Setup):
            raise TypeError(
                f"Setup in {self.label} is not of type 'DispersionD4Setup'."
            )
        charge = kwargs.pop("charge", self.charge)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected D4 energy argument(s): {unknown}.")
        if charge is None:
            charge = positions.new_tensor(0.0)
        return dispersion_d4_energy(cache, positions, charge, q=q)
