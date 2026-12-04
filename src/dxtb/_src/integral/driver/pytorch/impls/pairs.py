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
Canonical shell-pair plan builder
=================================

Enumerates shell pairs for a single (unbatched) molecule and folds them into
canonical ``lb >= lk`` angular-momentum groups (:class:`AngularGroupPlan`) on
a :class:`PairPlan` Node.

Every shell pair with ``bra >= ket`` (shell index) is stored once and mirrored
during matrix assembly; same-atom pairs are included (load-bearing for GFN2's
AES2 term), and every shell is normalized to unit self-overlap.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper
from dxtb._src.typing import Tensor

from .pipeline import (
    DIPOLE_COMPONENTS,
    OVERLAP_COMPONENTS,
    QUADRUPOLE_LOWER_COMPONENTS,
    Kernel1D,
    assemble_overlap_1d,
)
from .trafo import NLM_CART, TRAFO

__all__ = [
    "AngularGroupPlan",
    "PairPlan",
    "prepare",
]


def _to_ints(t: Tensor) -> list[int]:
    """
    Integer tensor to a list of Python ints.

    Inside a ``torch.func`` transform, ``Tensor.tolist()`` raises ``Cannot
    access data pointer of Tensor that doesn't have storage`` on some torch
    versions (observed on 2.4), while extracting single elements works. The
    fast path is tried first, so the element-wise fallback only costs time
    within a transform.
    """
    try:
        return t.tolist()
    except RuntimeError:
        return [int(v) for v in t]


class AngularGroupPlan(Node):
    r"""
    Canonical ``lb >= lk`` shell-pair group across unique-shell pairs.

    Lower-triangular shell pairs (``ib >= jk``) with :math:`l_b < l_k` are
    swapped :math:`(\text{bra}, \text{ket}) \to (\text{ket}, \text{bra})` into
    the canonical angular-momentum bucket :math:`(l_k, l_b)`. This collapses
    :math:`O(U^2)` ordered unique-shell classes into at most
    :math:`\binom{L_\text{max} + 2}{2}` groups (:math:`\le 6` for ``s, p, d``
    bases) while supporting two scatter layouts:

    - ``idx_flat`` writes every pair into its original lower-triangular AO slot
      (transposing the block axes when :math:`l_b < l_k`), used for symmetric
      common-origin multipoles satisfying
      :math:`\langle \mu_A | (\mathbf{r} - \mathbf{C})^e | \nu_B \rangle =
      \langle \nu_B | (\mathbf{r} - \mathbf{C})^e | \mu_A \rangle`.
    - ``idx_bk`` writes every canonical pair :math:`(b, k)` once into its
      oriented AO slot :math:`(\text{row}_b, \text{col}_k)` (upper triangle for
      swapped :math:`l_b < l_k` pairs), so ket-centered moments and their
      bra-shifted mirror blocks assemble via

      .. math::

          S = M_S + M_S^T , \qquad
          D = M_{D^{(k)}} + M_{D^{(b)}}^T , \qquad
          Q = M_{Q^{(k)}} + M_{Q^{(b)}}^T .
    """

    lb: int = context()
    lk: int = context()
    ub_unique: tuple[int, ...] = context()
    uk_unique: tuple[int, ...] = context()
    ub_local: Tensor = child(keep_dtype=True)
    uk_local: Tensor = child(keep_dtype=True)
    atom_b: Tensor = child(keep_dtype=True)
    atom_k: Tensor = child(keep_dtype=True)
    idx_flat: Tensor = child(keep_dtype=True)
    idx_bk: Tensor = child(keep_dtype=True)
    weight: Tensor = child()
    ix: Tensor = child(keep_dtype=True)
    jx: Tensor = child(keep_dtype=True)
    iy: Tensor = child(keep_dtype=True)
    jy: Tensor = child(keep_dtype=True)
    iz: Tensor = child(keep_dtype=True)
    jz: Tensor = child(keep_dtype=True)
    itrafo: Tensor | None = child(default=None)
    jtrafo_t: Tensor | None = child(default=None)

    def _validate(self) -> None:
        if self.lk < 0 or self.lb < self.lk:
            raise ValueError(
                "AngularGroupPlan angular momenta must satisfy lb >= lk >= 0."
            )
        for name in (
            "ub_local",
            "uk_local",
            "atom_b",
            "atom_k",
            "idx_flat",
            "idx_bk",
            "ix",
            "jx",
            "iy",
            "jy",
            "iz",
            "jz",
        ):
            tensor = getattr(self, name)
            if tensor.dtype is not torch.int64:
                raise TypeError(
                    f"AngularGroupPlan.{name} must have dtype torch.int64, "
                    f"got {tensor.dtype}."
                )
        if not self.weight.is_floating_point():
            raise TypeError(
                "AngularGroupPlan.weight must have a floating-point dtype."
            )
        for name in ("itrafo", "jtrafo_t"):
            tensor = getattr(self, name)
            if tensor is not None and not tensor.is_floating_point():
                raise TypeError(
                    f"AngularGroupPlan.{name} must have a floating-point dtype."
                )
        if (
            self.atom_b.ndim < 1
            or self.atom_k.shape != self.atom_b.shape
            or self.ub_local.shape != self.atom_b.shape
            or self.uk_local.shape != self.atom_b.shape
        ):
            raise ValueError(
                "AngularGroupPlan pair index tensors must share a non-scalar "
                "shape."
            )
        batch_shape = self.atom_b.shape[:-1]
        npairs = self.atom_b.shape[-1]
        expected_weight_shape = (*batch_shape, npairs, 1, 1, 1)
        if self.weight.shape != expected_weight_shape:
            raise ValueError(
                f"AngularGroupPlan.weight expected shape "
                f"{expected_weight_shape}, got {tuple(self.weight.shape)}."
            )
        expected_idx_shape = (
            *batch_shape,
            npairs * (2 * self.lb + 1) * (2 * self.lk + 1),
        )
        for name in ("idx_flat", "idx_bk"):
            tensor = getattr(self, name)
            if tensor.shape != expected_idx_shape:
                raise ValueError(
                    f"AngularGroupPlan.{name} expected shape "
                    f"{expected_idx_shape}, got {tuple(tensor.shape)}."
                )


class PairPlan(Node):
    """
    Transform-visible structural plan of canonical angular-momentum groups
    depending only on composition (angular momenta, unique shells, and
    shell-to-atom maps), not on positions or basis parameters.
    """

    nao: int = context()
    unique_angular: tuple[int, ...] = context()
    groups: tuple[AngularGroupPlan, ...] = child()
    comp_axes: Tensor | None = child(default=None, keep_dtype=True)

    def _validate(self) -> None:
        if self.nao < 0:
            raise ValueError("PairPlan.nao must be non-negative.")
        if self.nao > 0 and not self.groups:
            raise ValueError(
                "PairPlan with nao > 0 requires at least one AngularGroupPlan."
            )
        n_ushells = len(self.unique_angular)
        batch_shape: tuple[int, ...] | None = None
        if self.comp_axes is not None:
            if self.comp_axes.dtype is not torch.int64:
                raise TypeError(
                    "PairPlan.comp_axes must have dtype torch.int64, "
                    f"got {self.comp_axes.dtype}."
                )
            if self.comp_axes.ndim < 2 or self.comp_axes.shape[-2] != 3:
                raise ValueError(
                    "PairPlan.comp_axes must have shape (..., 3, ncomp), "
                    f"got {tuple(self.comp_axes.shape)}."
                )
            batch_shape = self.comp_axes.shape[:-2]
        for grp in self.groups:
            if not isinstance(grp, AngularGroupPlan):
                raise TypeError(
                    "PairPlan.groups must hold AngularGroupPlan nodes."
                )
            for u in (*grp.ub_unique, *grp.uk_unique):
                if u < 0 or u >= n_ushells:
                    raise ValueError(
                        "AngularGroupPlan unique-shell index exceeds "
                        "unique_angular."
                    )
            if any(
                self.unique_angular[u] != grp.lb for u in grp.ub_unique
            ) or any(self.unique_angular[u] != grp.lk for u in grp.uk_unique):
                raise ValueError(
                    "AngularGroupPlan angular momenta do not match "
                    "unique_angular."
                )
            grp_batch = grp.atom_b.shape[:-1]
            if batch_shape is None:
                batch_shape = grp_batch
            elif grp_batch != batch_shape:
                raise ValueError(
                    "AngularGroupPlan leading batch dimensions must match "
                    "PairPlan."
                )


def prepare(
    ihelp: IndexHelper,
    dev: torch.device,
    dtype: torch.dtype = torch.float64,
) -> PairPlan:
    """
    Build the canonical angular-group structural plan of ``ihelp`` on ``dev``.

    The plan is owned by :class:`PytorchIntegralSetup` so geometry evaluation
    reuses it without host-side index bookkeeping, enabling fullgraph
    ``torch.compile`` tracing. There is deliberately no global cache: a plan
    lives exactly as long as its owner.
    """
    if ihelp.batch_mode != 0:
        raise ValueError("PyTorch pair plan requires one single System.")

    # All index bookkeeping is done with numpy on the helper's constant index
    # arrays. This keeps it out of the autograd/`torch.func` machinery, which
    # cannot evaluate `unique`/`nonzero` on tensors inside a transform on every
    # supported torch version (see `_to_ints`).
    ang_np = np.asarray(_to_ints(ihelp.angular))
    ush_np = np.asarray(_to_ints(ihelp.shells_to_ushell))
    nsh = ang_np.shape[0]
    nsph_np = np.where(ang_np >= 0, 2 * ang_np + 1, 0)
    off_np = np.cumsum(nsph_np) - nsph_np

    nao = int(nsph_np.sum())
    unique_angular = tuple(_to_ints(ihelp.unique_angular))

    # ordered shell pairs with bra >= ket
    atom_np = np.asarray(_to_ints(ihelp.shells_to_atom), dtype=np.int64)
    bra_np, ket_np = np.tril_indices(nsh)
    max_ush = int(ush_np.max()) + 1 if nsh > 0 else 1
    key_np = ush_np[bra_np] * max_ush + ush_np[ket_np]

    group_buckets: dict[
        tuple[int, int],
        list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                int,
                int,
            ]
        ],
    ] = {}
    for k in np.unique(key_np).tolist():
        cls_np = np.nonzero(key_np == k)[0]
        first = int(cls_np[0])
        ib_np, jk_np = bra_np[cls_np], ket_np[cls_np]
        lb, lk = int(ang_np[bra_np[first]]), int(ang_np[ket_np[first]])
        if lb < 0 or lk < 0:
            continue

        ub = int(ush_np[bra_np[first]])
        uk = int(ush_np[ket_np[first]])
        rows = (
            off_np[ib_np][:, None, None] + np.arange(2 * lb + 1)[None, :, None]
        )
        cols = (
            off_np[jk_np][:, None, None] + np.arange(2 * lk + 1)[None, None, :]
        )
        idx = rows * nao + cols  # broadcasts to (npairs, nb, nk)
        w_np = np.where(ib_np == jk_np, 0.5, 1.0)

        # Fold into canonical l_first >= l_second group: when lb < lk, swap
        # shell centers and transpose the (2*lb+1, 2*lk+1) block axes in idx_g
        # so index_copy still writes to the original lower-triangular AO slots
        # row_orig * nao + col_orig, while idx_bk_g writes to the canonical
        # (row_b, col_k) slot whose transpose is the mirror (row_k, col_b).
        at_b_orig = atom_np[ib_np]
        at_k_orig = atom_np[jk_np]
        if lb >= lk:
            g_key = (lb, lk)
            at_b_g, at_k_g = at_b_orig, at_k_orig
            idx_g = idx
            idx_bk_g = idx
            ub_g, uk_g = ub, uk
        else:
            g_key = (lk, lb)
            at_b_g, at_k_g = at_k_orig, at_b_orig
            idx_g = np.swapaxes(idx, -1, -2)
            idx_bk_g = np.swapaxes(cols * nao + rows, -1, -2)
            ub_g, uk_g = uk, ub

        group_buckets.setdefault(g_key, []).append(
            (at_b_g, at_k_g, idx_g, idx_bk_g, w_np, ub_g, uk_g)
        )

    groups: list[AngularGroupPlan] = []
    for (lb_g, lk_g), items in sorted(group_buckets.items()):
        at_b_all = np.concatenate([it[0] for it in items], axis=0)
        at_k_all = np.concatenate([it[1] for it in items], axis=0)
        idx_flat_all = np.concatenate(
            [it[2].reshape(-1) for it in items], axis=0
        )
        idx_bk_all = np.concatenate([it[3].reshape(-1) for it in items], axis=0)
        w_all = np.concatenate([it[4] for it in items], axis=0)[
            :, None, None, None
        ]
        ub_pair_all = np.concatenate(
            [np.full(it[0].shape[0], it[5], dtype=np.int64) for it in items],
            axis=0,
        )
        uk_pair_all = np.concatenate(
            [np.full(it[0].shape[0], it[6], dtype=np.int64) for it in items],
            axis=0,
        )
        ub_uniq_np, ub_loc_np = np.unique(ub_pair_all, return_inverse=True)
        uk_uniq_np, uk_loc_np = np.unique(uk_pair_all, return_inverse=True)

        nlmi = torch.as_tensor(NLM_CART[lb_g], dtype=torch.long, device=dev)
        nlmj = torch.as_tensor(NLM_CART[lk_g], dtype=torch.long, device=dev)
        itrafo = (
            None
            if lb_g <= 1
            else torch.as_tensor(TRAFO[lb_g], dtype=dtype, device=dev)
        )
        jtrafo_t = (
            None
            if lk_g <= 1
            else torch.as_tensor(
                TRAFO[lk_g], dtype=dtype, device=dev
            ).mT.contiguous()
        )

        groups.append(
            AngularGroupPlan(
                lb=lb_g,
                lk=lk_g,
                ub_unique=tuple(int(u) for u in ub_uniq_np.tolist()),
                uk_unique=tuple(int(u) for u in uk_uniq_np.tolist()),
                ub_local=torch.as_tensor(
                    ub_loc_np, dtype=torch.long, device=dev
                ),
                uk_local=torch.as_tensor(
                    uk_loc_np, dtype=torch.long, device=dev
                ),
                atom_b=torch.as_tensor(at_b_all, dtype=torch.long, device=dev),
                atom_k=torch.as_tensor(at_k_all, dtype=torch.long, device=dev),
                idx_flat=torch.as_tensor(
                    idx_flat_all, dtype=torch.long, device=dev
                ),
                idx_bk=torch.as_tensor(
                    idx_bk_all, dtype=torch.long, device=dev
                ),
                weight=torch.as_tensor(w_all, dtype=dtype, device=dev),
                ix=nlmi[:, 0, None],
                jx=nlmj[None, :, 0],
                iy=nlmi[:, 1, None],
                jy=nlmj[None, :, 1],
                iz=nlmi[:, 2, None],
                jz=nlmj[None, :, 2],
                itrafo=itrafo,
                jtrafo_t=jtrafo_t,
            )
        )

    all_10 = (
        OVERLAP_COMPONENTS + DIPOLE_COMPONENTS + QUADRUPOLE_LOWER_COMPONENTS
    )
    comp_axes = torch.tensor(
        [
            [c[0] for c in all_10],
            [c[1] for c in all_10],
            [c[2] for c in all_10],
        ],
        dtype=torch.long,
        device=dev,
    )
    return PairPlan(
        nao=nao,
        unique_angular=unique_angular,
        groups=tuple(groups),
        comp_axes=comp_axes,
    )


def _normalized(
    kernel: Kernel1D,
    plan: PairPlan,
    alphas: Sequence[Tensor],
    coeffs: Sequence[Tensor],
) -> list[Tensor]:
    """
    Contraction coefficients scaled to exactly unit self-overlap of every
    shell, computed with the kernel that assembles the integrals.

    ``Basis.expand`` already normalizes every contracted shell, so for the
    built-in bases this changes the coefficients only at the level of rounding
    errors. It keeps the integrals normalized when the exponents or
    coefficients are modified after ``expand``, e.g., while fitting basis
    parameters. The norm is uniform over the ``2l+1`` components of a shell, so
    it is folded into the coefficients (bra and ket each pick up one factor)
    instead of scaling the AO matrix afterwards.
    """
    out = []
    for l, a, c in zip(plan.unique_angular, alphas, coeffs):
        if l < 0:
            out.append(c)
            continue
        vec0 = torch.zeros((1, 3), dtype=a.dtype, device=a.device)
        s = assemble_overlap_1d(kernel, (l, l), (a, a), (c, c), vec0)
        # reciprocal square root with a clamp; `eps` is a Python float so
        # `torch.compile` can trace it without introducing a `+ eps` bias
        eps = torch.finfo(a.dtype).eps
        out.append(c * torch.clamp(s[0, 0, 0], min=eps).rsqrt())
    return out
