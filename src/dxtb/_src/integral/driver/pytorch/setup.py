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
Integral Setup
==============

Composition-dependent setup Node for PyTorch integral construction.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from tad_mctc.tree import Node, child, context

from dxtb._src.basis.bas import CGTOExpansion
from dxtb._src.basis.indexhelper import IndexHelper
from dxtb._src.typing import Tensor

from .impls.kernels import DEFAULT_ALGORITHM, get_kernel
from .impls.pairs import PairPlan, _normalized, prepare
from .impls.pipeline import Kernel1D, sqrtpi3

__all__ = [
    "GroupPrimitives",
    "PytorchIntegralSetup",
    "_build_group_primitives",
    "setup_integrals",
]


class GroupPrimitives(Node):
    """Precomputed normalized Gaussian primitive-pair constants per group."""

    xij: Tensor = child()
    aj_oij: Tensor = child()
    ai_oij: Tensor = child()
    mu: Tensor = child()
    pref: Tensor = child()


def _build_group_primitives(
    kernel: Kernel1D,
    pair_plan: PairPlan,
    alphas: Sequence[Tensor],
    coeffs: Sequence[Tensor],
) -> tuple[GroupPrimitives, ...]:
    """Precompute normalized Gaussian pair constants for ``pair_plan.groups``.

    Unique shells sharing the same angular momentum ``l`` may have different
    contraction lengths ``N_prim``. Padding exponents with ``1.0`` (keeping
    ``1 / (a_i + a_j)`` finite on unused primitive slots) and normalized
    contraction coefficients with ``0.0`` (zeroing ``pref`` on unused slots)
    via out-of-place ``F.pad`` + ``index_select`` enables a single batched
    primitive recurrence per ``(lb, lk)`` group while preserving parameter AD
    and ``vmap`` over stacked setups.
    """
    if not pair_plan.groups:
        return ()
    norm_coeffs = _normalized(kernel, pair_plan, alphas, coeffs)
    out: list[GroupPrimitives] = []
    for grp in pair_plan.groups:
        max_pb = max(alphas[u].shape[-1] for u in grp.ub_unique)
        max_pk = max(alphas[u].shape[-1] for u in grp.uk_unique)

        ab_tab = torch.stack(
            [
                F.pad(alphas[u], (0, max_pb - alphas[u].shape[-1]), value=1.0)
                for u in grp.ub_unique
            ],
            dim=-2,
        )
        cb_tab = torch.stack(
            [
                F.pad(
                    norm_coeffs[u],
                    (0, max_pb - norm_coeffs[u].shape[-1]),
                    value=0.0,
                )
                for u in grp.ub_unique
            ],
            dim=-2,
        )
        ak_tab = torch.stack(
            [
                F.pad(alphas[u], (0, max_pk - alphas[u].shape[-1]), value=1.0)
                for u in grp.uk_unique
            ],
            dim=-2,
        )
        ck_tab = torch.stack(
            [
                F.pad(
                    norm_coeffs[u],
                    (0, max_pk - norm_coeffs[u].shape[-1]),
                    value=0.0,
                )
                for u in grp.uk_unique
            ],
            dim=-2,
        )

        ai = ab_tab.index_select(-2, grp.ub_local).unsqueeze(-1)
        aj = ak_tab.index_select(-2, grp.uk_local).unsqueeze(-2)
        ci = cb_tab.index_select(-2, grp.ub_local).unsqueeze(-1)
        cj = ck_tab.index_select(-2, grp.uk_local).unsqueeze(-2)

        oij = 1.0 / (ai + aj)
        out.append(
            GroupPrimitives(
                xij=(0.5 * oij).unsqueeze(-3),
                aj_oij=(aj * oij).unsqueeze(-3),
                ai_oij=(-ai * oij).unsqueeze(-3),
                mu=ai * aj * oij,
                pref=sqrtpi3 * torch.pow(oij, 1.5) * ci * cj,
            )
        )
    return tuple(out)


class PytorchIntegralSetup(Node):
    """
    Immutable, transform-visible setup for pure PyTorch integrals.

    Stores setup-time CGTO ``alphas`` and ``coeffs`` expanded from the active
    parametrization alongside a precompiled :class:`PairPlan`. Reusing one
    instance across geometries supports repeated independent backward passes
    with respect to ``positions`` (``retain_graph=False``). Independent repeated
    backward passes with respect to basis parameters (such as
    ``element.*.slater``) require rebuilding a fresh setup per evaluation so
    setup-time ``slater_to_gauss``/``orthogonalize`` saved tensors are not
    consumed across calls.
    """

    alphas: tuple[Tensor, ...] = child()
    coeffs: tuple[Tensor, ...] = child()
    pair_plan: PairPlan = child()
    groups: tuple[GroupPrimitives, ...] = child(default=())
    algorithm: str = context()

    def _validate(self) -> None:
        _ = get_kernel(self.algorithm)
        n_ushells = len(self.pair_plan.unique_angular)
        if len(self.alphas) != n_ushells or len(self.coeffs) != n_ushells:
            raise ValueError(
                "PyTorch integral setup alphas and coeffs must match "
                "pair_plan.unique_angular."
            )
        if self.pair_plan.groups:
            batch_shape = self.pair_plan.groups[0].atom_b.shape[:-1]
        elif self.pair_plan.comp_axes is not None:
            batch_shape = self.pair_plan.comp_axes.shape[:-2]
        else:
            batch_shape = self.alphas[0].shape[:-1] if self.alphas else ()
        for alpha, coeff in zip(self.alphas, self.coeffs):
            if (
                alpha.ndim < 1
                or alpha.shape != coeff.shape
                or alpha.shape[:-1] != batch_shape
            ):
                raise ValueError(
                    "PyTorch integral setup CGTO tensors must share non-scalar "
                    "shapes matching pair_plan batch dimensions."
                )


def setup_integrals(
    expansion: CGTOExpansion,
    ihelp: IndexHelper,
    *,
    algorithm: str = DEFAULT_ALGORITHM,
) -> PytorchIntegralSetup:
    """
    Build the authoritative PyTorch integral setup Node.

    Parameters
    ----------
    expansion : CGTOExpansion
        Contracted Gaussians of the unique shells (:meth:`.Basis.expand`).
    ihelp : IndexHelper
        Index helper of one single System, on the device of ``expansion``.
    algorithm : str, optional
        Name of the integral kernel.

    Returns
    -------
    PytorchIntegralSetup
        Setup on the device of ``ihelp``.
    """
    if ihelp.batch_mode != 0:
        raise ValueError("PyTorch integral setup requires one single System.")
    if not expansion.alphas:
        raise ValueError("PyTorch integral setup requires at least one shell.")
    dev = ihelp.device
    if expansion.alphas[0].device != dev:
        raise ValueError(
            f"IndexHelper device ({dev}) must match the device of the "
            f"expanded basis ({expansion.alphas[0].device})."
        )
    # Validate the kernel before creating the setup.
    kernel = get_kernel(algorithm)
    index = ihelp
    dtype = expansion.alphas[0].dtype
    pair_plan = prepare(index, dev, dtype=dtype)
    groups = _build_group_primitives(
        kernel, pair_plan, expansion.alphas, expansion.coeffs
    )
    return PytorchIntegralSetup(
        alphas=expansion.alphas,
        coeffs=expansion.coeffs,
        pair_plan=pair_plan,
        groups=groups,
        algorithm=algorithm.casefold(),
    )
