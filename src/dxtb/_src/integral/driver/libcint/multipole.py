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
Implementation: Overlap and Multipoles (Libcint)
================================================

Standalone origin-centered and internal xTB ket-centered integrals for the
`libcint` backend.
"""

from __future__ import annotations

import torch
from tad_mctc.autograd import is_functorch_tensor

from dxtb._src.constants import labels
from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import unwrap_functorch_tensor

from .driver import LibcintIntegralSetup

__all__ = [
    "build_overlap",
    "build_dipole",
    "build_quadrupole",
    "contract_libcint_gradients",
    "contract_libcint_hessian",
    "evaluate_libcint_moments_with_derivatives",
    "evaluate_moments",
]


def build_overlap(setup: LibcintIntegralSetup, positions: Tensor) -> Tensor:
    """Build the normalized overlap matrix of shape ``(nao, nao)``."""
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    return libcint.overlap(*setup.create_libcint(positions))


def build_dipole(setup: LibcintIntegralSetup, positions: Tensor) -> Tensor:
    """Build the origin-centered dipole matrix of shape ``(3, nao, nao)``."""
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    return libcint.int1e("r0", *setup.create_libcint(positions))


def build_quadrupole(setup: LibcintIntegralSetup, positions: Tensor) -> Tensor:
    """Build the origin-centered quadrupole matrix of shape ``(9, nao, nao)``."""
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    return libcint.int1e("r0r0", *setup.create_libcint(positions), packed=False)


def evaluate_moments(
    setup: LibcintIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """
    Evaluate the normalized overlap and the ket-centered dipole and
    quadrupole (not yet traceless, see
    :func:`~dxtb._src.integral.evaluation.evaluate_integrals`).
    """
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    basis, structure = setup.create_libcint(positions)
    overlap = libcint.overlap(basis, structure)
    dipole = None
    quadrupole = None

    if intlevel >= labels.INTLEVEL_DIPOLE:
        # tad-libcint 0.4 returns native ket-centered j/jj moments;
        # jj is already packed as xx, yx, yy, zx, zy, zz.
        dipole = libcint.int1e("j", basis, structure)
        if intlevel >= labels.INTLEVEL_QUADRUPOLE:
            quadrupole = libcint.int1e("jj", basis, structure)

    return overlap, dipole, quadrupole


def _unwrap_detached(tensor: Tensor) -> Tensor:
    """Return a plain detached tensor stripped of functorch AD wrappers."""
    raw = unwrap_functorch_tensor(tensor, allow_vmap=False)
    return (tensor if raw is None else raw).detach()


def _detached_libcint_setup(
    setup: LibcintIntegralSetup,
) -> LibcintIntegralSetup:
    """Return ``setup`` with detached basis tensors for nuclear ``ip``/``ipip``."""
    if not any(
        t.requires_grad or is_functorch_tensor(t)
        for t in (*setup.alphas, *setup.coeffs)
    ):
        return setup
    return setup.replace(
        alphas=tuple(_unwrap_detached(a) for a in setup.alphas),
        coeffs=tuple(_unwrap_detached(c) for c in setup.coeffs),
    )


def _ao_atom_map(
    setup: LibcintIntegralSetup,
    basis: object,
    structure: object,
    device: torch.device,
) -> tuple[int, Tensor]:
    """Return ``(nao, ao_to_atom)`` mapped onto full System atom indices."""
    layout = basis.layout(structure.numbers)  # type: ignore[attr-defined]
    ao_atom = layout.ao_to_atom.to(device=device)
    if setup.active_atoms is not None:
        ao_atom = setup.active_atoms.to(device=device).index_select(0, ao_atom)
    return int(layout.nao), ao_atom


def contract_libcint_gradients(
    setup: LibcintIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad_raw: Tensor | None = None,
) -> Tensor:
    r"""
    Contract AO weights with analytical ``ip`` integrals into nuclear gradients.

    ``libcint`` sign and scatter convention:
    ``ipovlp``, ``ipj``, and ``ipjj`` return the *electronic* bra gradient
    ``ipM[a, ..., mu, nu] = <nabla_a phi_mu(r - R_A) | (r - R_B)^e | phi_nu(r - R_B)>``.
    Substituting ``u = r - R_B`` shows ``M_{mu,nu}(R_A, R_B) = f_{mu,nu}(R_A - R_B)``
    even for ket-centered multipoles (``e = 1, 2``):
    - Bra atom ``A = ao_atom[mu]`` receives ``dM/dR_{A,a} = -ipM[a, ..., mu, nu]``.
    - Ket atom ``B = ao_atom[nu]`` receives ``dM/dR_{B,a} = +ipM[a, ..., mu, nu]``
      (cancelling identically when ``A == B``).
    Summing ``f_ao[a, mu, nu] = sum_c W[c, mu, nu] * ipM[a, c, mu, nu]`` over ket
    ``nu`` (bra contribution, minus) and bra ``mu`` (ket contribution, plus) yields
    ``diff = sum_mu f_ao[:, mu, k] - sum_nu f_ao[:, k, nu]`` per AO ``k``, scattered
    to ``ao_atom[k]``.
    """
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    pos_eval = _unwrap_detached(positions)
    setup_eval = _detached_libcint_setup(setup)
    dev, dt = w_ovlp.device, w_ovlp.dtype
    nat = pos_eval.shape[-2]

    with torch.no_grad():
        basis, structure = setup_eval.create_libcint(pos_eval)
        _, ao_atom = _ao_atom_map(setup_eval, basis, structure, dev)
        ips = libcint.int1e("ipovlp", basis, structure).to(device=dev, dtype=dt)
        ipj = (
            libcint.int1e("ipj", basis, structure).to(device=dev, dtype=dt)
            if intlevel >= labels.INTLEVEL_DIPOLE and w_dip is not None
            else None
        )
        ipjj = (
            libcint.int1e("ipjj", basis, structure).to(device=dev, dtype=dt)
            if intlevel >= labels.INTLEVEL_QUADRUPOLE and w_quad_raw is not None
            else None
        )

    f_ao = w_ovlp.unsqueeze(-3) * ips
    if ipj is not None and w_dip is not None:
        f_ao = f_ao + (w_dip.unsqueeze(-4) * ipj).sum(dim=-3)
    if ipjj is not None and w_quad_raw is not None:
        f_ao = f_ao + (w_quad_raw.unsqueeze(-4) * ipjj).sum(dim=-3)

    diff = (f_ao.sum(dim=-2) - f_ao.sum(dim=-1)).transpose(-1, -2)
    grad_pos = w_ovlp.new_zeros((*w_ovlp.shape[:-2], nat, 3))
    return grad_pos.index_add(-2, ao_atom, diff)


def evaluate_libcint_moments_with_derivatives(
    setup: LibcintIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor | None,
    Tensor | None,
]:
    """Evaluate raw moments and 1st nuclear derivatives without ``vmap``."""
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    pos_eval = _unwrap_detached(positions)
    setup_eval = _detached_libcint_setup(setup)
    dev, dt = positions.device, positions.dtype
    nat = pos_eval.shape[0]

    with torch.no_grad():
        basis, structure = setup_eval.create_libcint(pos_eval)
        nao, ao_atom = _ao_atom_map(setup_eval, basis, structure, dev)

        ovlp = libcint.overlap(basis, structure).to(device=dev, dtype=dt)
        ips = libcint.int1e("ipovlp", basis, structure).to(device=dev, dtype=dt)
        # Overlap is symmetric (S_{ij} = S_{ji}), so scattering -ipovlp onto bra
        # atom A[i] and +ipovlp onto ket atom B[j] builds (nao, nao, nat, 3) in
        # one contiguous buffer without intermediate (nat, nao, nao, 3) copies.
        ips_p = ips.permute(1, 2, 0).unsqueeze(2)
        idx_s_b = ao_atom[:, None, None, None].expand(nao, nao, 1, 3)
        idx_s_k = ao_atom[None, :, None, None].expand(nao, nao, 1, 3)
        ds_4 = pos_eval.new_zeros((nao, nao, nat, 3), device=dev, dtype=dt)
        ds_4.scatter_add_(2, idx_s_b, -ips_p)
        ds_4.scatter_add_(2, idx_s_k, ips_p)
        ds = ds_4.view(nao, nao, nat * 3)

        dip: Tensor | None = None
        dd: Tensor | None = None
        quad_raw: Tensor | None = None
        dq_raw: Tensor | None = None

        if intlevel >= labels.INTLEVEL_DIPOLE:
            dip = libcint.int1e("j", basis, structure).to(device=dev, dtype=dt)
            ipj = libcint.int1e("ipj", basis, structure).to(
                device=dev, dtype=dt
            )
            # Ket-centered multipoles are non-symmetric (D_{ij} != D_{ji}):
            # bra atom A[i] gets -ipj[..., i, j] while ket atom B[j] gets
            # +ipj[..., i, j] via translational invariance (u = r - R_B).
            ipj_p = ipj.permute(1, 2, 3, 0).unsqueeze(3)
            idx_d_b = ao_atom[None, :, None, None, None].expand(
                3, nao, nao, 1, 3
            )
            idx_d_k = ao_atom[None, None, :, None, None].expand(
                3, nao, nao, 1, 3
            )
            dd_5 = pos_eval.new_zeros(
                (3, nao, nao, nat, 3), device=dev, dtype=dt
            )
            dd_5.scatter_add_(3, idx_d_b, -ipj_p)
            dd_5.scatter_add_(3, idx_d_k, ipj_p)
            dd = dd_5.view(3, nao, nao, nat * 3)

            if intlevel >= labels.INTLEVEL_QUADRUPOLE:
                quad_raw = libcint.int1e("jj", basis, structure).to(
                    device=dev, dtype=dt
                )
                ipjj = libcint.int1e("ipjj", basis, structure).to(
                    device=dev, dtype=dt
                )
                ipjj_p = ipjj.permute(1, 2, 3, 0).unsqueeze(3)
                idx_q_b = ao_atom[None, :, None, None, None].expand(
                    6, nao, nao, 1, 3
                )
                idx_q_k = ao_atom[None, None, :, None, None].expand(
                    6, nao, nao, 1, 3
                )
                dq_5 = pos_eval.new_zeros(
                    (6, nao, nao, nat, 3), device=dev, dtype=dt
                )
                dq_5.scatter_add_(3, idx_q_b, -ipjj_p)
                dq_5.scatter_add_(3, idx_q_k, ipjj_p)
                dq_raw = dq_5.view(6, nao, nao, nat * 3)

    return ovlp, dip, quad_raw, ds, dd, dq_raw


def contract_libcint_hessian(
    setup: LibcintIntegralSetup,
    positions: Tensor,
    intlevel: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad_raw: Tensor | None = None,
) -> Tensor:
    r"""
    Contract AO weights with analytical ``ipip`` integrals into nuclear Hessian.

    Why bra-only ``ipip`` suffices without electronic ``ipovlpip``:
    For ket-centered multipoles ``j`` and ``jj``, differentiating wrt ``R_B`` in
    lab coordinates differentiates *both* ``phi_nu(r - R_B)`` and the operator
    ``(r - R_B)^e`` (so electronic bra-ket ``ip...ip`` is incomplete for ``e > 0``).
    Instead, translational invariance ``M_{mu,nu}(R_A, R_B) = f_{mu,nu}(R_A - R_B)``
    gives all nuclear 2nd derivatives for ``A != B`` from the bra-only electronic
    2nd derivative ``ipipM[a, b, ..., mu, nu] = <nabla_a nabla_b phi_mu | O_B | phi_nu>``:

    - Let ``g_ab[a, b, A, B] = sum_{mu in A, nu in B} K_{ab, mu, nu}`` via
      ``P_at @ K_{ab} @ P_at^T``.
    - Off-diagonal (``A != B``): ``H[A, a, B, b] = -(g_ab[a, b, A, B] + g_ab[b, a, B, A])``.
    - Setting ``hess = -off`` and adding ``off.sum(dim=2)`` onto ``hess[A, :, A, :]``
      simultaneously cancels the unphysical same-atom electronic diagonal
      ``-off[A, :, A, :] + off[A, :, A, :] = 0`` and enforces translational
      invariance ``H[A, a, A, b] = +sum_{B != A} off[A, a, B, b]``.
    """
    # pylint: disable=import-outside-toplevel
    from dxtb._src.exlibs import libcint

    pos_eval = _unwrap_detached(positions)
    setup_eval = _detached_libcint_setup(setup)
    dev, dt = w_ovlp.device, w_ovlp.dtype
    nat = pos_eval.shape[0]

    with torch.no_grad():
        basis, structure = setup_eval.create_libcint(pos_eval)
        nao, ao_atom = _ao_atom_map(setup_eval, basis, structure, dev)
        p_at = w_ovlp.new_zeros((nat, nao))
        p_at.scatter_(0, ao_atom.unsqueeze(0), 1.0)

        ipip_s = libcint.int1e("ipipovlp", basis, structure).to(
            device=dev, dtype=dt
        )
        k_mat = ipip_s.reshape(3, 3, nao, nao) * w_ovlp.unsqueeze(0).unsqueeze(
            0
        )

        if intlevel >= labels.INTLEVEL_DIPOLE and w_dip is not None:
            ipip_d = libcint.int1e("ipipj", basis, structure).to(
                device=dev, dtype=dt
            )
            k_mat = k_mat + (
                ipip_d.reshape(3, 3, 3, nao, nao)
                * w_dip.unsqueeze(0).unsqueeze(0)
            ).sum(dim=2)

        if intlevel >= labels.INTLEVEL_QUADRUPOLE and w_quad_raw is not None:
            ipip_q = libcint.int1e("ipipjj", basis, structure).to(
                device=dev, dtype=dt
            )
            k_mat = k_mat + (
                ipip_q.reshape(3, 3, 6, nao, nao)
                * w_quad_raw.unsqueeze(0).unsqueeze(0)
            ).sum(dim=2)

        g_ab = p_at @ k_mat @ p_at.mT
        off = g_ab.permute(2, 0, 3, 1) + g_ab.permute(3, 1, 2, 0)
        hess = -off.clone()
        idx = torch.arange(nat, device=dev)
        hess[idx, :, idx, :] += off.sum(dim=2)
        return hess
