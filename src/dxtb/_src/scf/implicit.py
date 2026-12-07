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
r"""
SCF: Implicit Fixed-Point Differentiation
=========================================

Implicit differentiation of a converged self-consistent field (SCF) potential
fixed point :math:`z^* = G(z^*, \theta)` over PyTree-flattened
:class:`~.data.SCFInputs`.

Differentiating the fixed-point condition :math:`z^*(\theta) = G(z^*(\theta), \theta)`
yields the forward tangent and reverse adjoint linear systems:

.. math::

    (I - \partial_z G)\,\mathrm{d}z = \partial_\theta G\,\mathrm{d}\theta,
    \qquad
    (I - \partial_z G)^\top \lambda = \bar{z},
    \quad
    \bar{\theta} = (\partial_\theta G)^\top \lambda.

For multi-right-hand-side responses (:math:`k \sim 3N`, such as molecular
Hessians, polarizabilities, or Raman tensors), :func:`_dense_lu_or_gmres`
assembles :math:`I - \partial_z G` once and factors it with dense LU so all
:math:`k` solves share a single factorization. Small-RHS, batched, vmapped,
compiled, or large-dimension solves fall back to matrix-free GMRES.

Non-compiling calls partition :class:`~.data.SCFInputs` so only AD-tracking or
``vmap``-batched tensor leaves pass into :func:`implicit_fixed_point`, keeping
constant inputs (such as fixed electron counts, temperatures, and static
parameters) out of forward/reverse linearization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
from tad_mctc.autograd.checks import is_vmapped
from tad_mctc.storch.implicit import implicit_fixed_point
from tad_mctc.storch.linsolve.krylov import gmres
from tad_mctc.storch.linsolve.result import (
    LinearSolveResult,
    convergence_target,
    finalize,
    vnorm,
)
from tad_mctc.tools.compile import is_compiling
from tad_mctc.typing import Tensor
from torch.utils import _pytree as pytree

from dxtb._src.components.interactions import (
    Charges,
    MultipoleLayout,
    Potential,
)
from dxtb._src.utils.tensors import (
    inputs_track_derivatives,
    tracks_derivatives,
    unwrap_functorch_tensor,
)

from .data import SCFInputs, SCFStep
from .map import evaluate_potential, potential_from_charges, potential_map
from .spectral import stop_gradient, stop_gradient_tree

__all__ = ["attach_potential_root", "implicit_root"]

RawMap = Callable[..., Tensor]
LinearSolver = Literal["auto", "gmres", "dense_lu"]
_LINEAR_SOLVE_RTOL = 1.0e-10
_LINEAR_SOLVE_ATOL = 1.0e-12
_DENSE_LU_MIN_RHS = 8
_DENSE_LU_MAX_DIM = 2048


def _apply_matvec(
    vec: Tensor,
    matvec: Callable[..., Tensor],
    params: tuple[Any, ...],
) -> Tensor:
    """Apply a single-vector linear operator to ``vec`` with fixed ``params``."""
    return matvec(vec, *params)


def _dense_lu_or_gmres(
    matvec: Callable[..., Tensor],
    rhs: Tensor,
    *params: Any,
    x0: Tensor | None = None,
    preconditioner: Callable[..., Tensor] | None = None,
    rtol: float = _LINEAR_SOLVE_RTOL,
    atol: float = _LINEAR_SOLVE_ATOL,
    maxiter: int | None = None,
    vdims: int = 1,
    force_dense: bool = False,
    **kwargs: Any,
) -> LinearSolveResult:
    """Solve single-system multi-RHS linear systems via dense LU or GMRES.

    Assembles the operator matrix once by applying ``matvec`` to the identity
    basis (reusing ``tad_mctc``'s pre-recorded linearization for both forward
    ``A`` and adjoint ``A^T`` solves) and factors it with
    :func:`torch.linalg.lu_factor_ex`. Singular or non-finite operators fail
    closed with ``NaN`` via :func:`tad_mctc.storch.linsolve.result.finalize`.
    All other shapes (batched systems, nested ``rhs.ndim >= 3``, outer
    ``vmap``, ``torch.compile``, small RHS counts, or large dimensions) fall
    back to :func:`tad_mctc.storch.linsolve.krylov.gmres`.
    """
    z = params[0] if params else None
    can_dense = (
        not is_compiling()
        and vdims == 1
        and isinstance(z, Tensor)
        and not is_vmapped(rhs)
        and not any(is_vmapped(p) for p in params if isinstance(p, Tensor))
        and z.ndim == 1
        and rhs.ndim in (1, 2)
        and int(rhs.shape[-1]) == int(z.shape[-1])
    )
    use_dense = False
    if can_dense:
        n = int(rhs.shape[-1])
        k = 1 if rhs.ndim == 1 else int(rhs.shape[0])
        if n > 0 and k > 0:
            use_dense = force_dense or (
                rhs.ndim == 2
                and n <= _DENSE_LU_MAX_DIM
                and k > 1
                and (k >= _DENSE_LU_MIN_RHS or 12 * k >= n)
            )

    if not use_dense:
        return gmres(
            matvec,
            rhs,
            *params,
            x0=x0,
            preconditioner=preconditioner,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            vdims=vdims,
            **kwargs,
        )

    # Assemble A = [A e_1, ..., A e_n] by applying the linearized operator to I.
    n = int(rhs.shape[-1])
    eye = torch.eye(n, dtype=rhs.dtype, device=rhs.device)
    if rhs.ndim == 1:
        mat = torch.func.vmap(
            partial(_apply_matvec, matvec=matvec, params=params)
        )(eye).mT
        rhs_2d = rhs.unsqueeze(0)
    else:
        mat = matvec(eye, *params).mT
        rhs_2d = rhs

    # Factor A = P L U once; substitute I on singular or non-finite operators so
    # backward/forward solves fail closed with NaN instead of raising.
    finite_mat = torch.isfinite(mat).all(dim=(-2, -1))
    safe_mat = torch.where(finite_mat, mat, eye)
    lu, pivots, info = torch.linalg.lu_factor_ex(safe_mat)
    bad = (info != 0) | ~finite_mat

    safe_lu = torch.where(bad, eye, lu)
    safe_piv = torch.where(
        bad,
        torch.arange(1, n + 1, dtype=pivots.dtype, device=pivots.device),
        pivots,
    )

    # Solve A X^T = B^T for all k right-hand sides at once, then verify ||B - A X||.
    sol_2d = torch.linalg.lu_solve(safe_lu, safe_piv, rhs_2d.mT).mT
    sol_2d = torch.where(bad, float("nan"), sol_2d)
    ax_2d = sol_2d @ mat.mT

    sol = sol_2d.squeeze(0) if rhs.ndim == 1 else sol_2d
    ax = ax_2d.squeeze(0) if rhs.ndim == 1 else ax_2d
    res = vnorm(rhs - ax, vdims)
    target = convergence_target(rhs, rtol, atol, vdims)

    lead = rhs.shape[:-vdims]
    ones = torch.ones((*lead, 1), dtype=torch.int64, device=rhs.device)
    zeros = torch.zeros((*lead, 1), dtype=torch.bool, device=rhs.device)
    return finalize(
        sol,
        res,
        target,
        iterations=ones,
        breakdown=bad.expand(*lead, 1),
        vdims=vdims,
        stagnation=zeros,
    )


def implicit_root(
    root_x: Tensor,
    *parameters: Any,
    raw_map: RawMap,
    rtol: float = _LINEAR_SOLVE_RTOL,
    atol: float = _LINEAR_SOLVE_ATOL,
    maxiter: int | None = None,
    linear_solver: LinearSolver = "auto",
) -> Tensor:
    """Attach implicit fixed-point differentiation at ``root_x``.

    Parameters
    ----------
    root_x : Tensor
        Converged fixed-point tensor.
    *parameters : Any
        Additional arguments passed to ``raw_map``.
    raw_map : RawMap
        Fixed-point map ``G(x, *parameters)``.
    rtol : float, optional
        Relative tolerance for response linear solves. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance for response linear solves. Defaults to ``1e-12``.
    maxiter : int | None, optional
        Maximum Krylov iterations when GMRES is used. Defaults to ``None``.
    linear_solver : {"auto", "gmres", "dense_lu"}, optional
        Linear solver strategy for detached response solves. ``"auto"`` uses
        dense LU for eligible single-system multi-RHS solves and falls back to
        GMRES otherwise; ``"dense_lu"`` forces dense LU on eligible 1D/2D
        single-system solves; ``"gmres"`` always uses GMRES. Defaults to
        ``"auto"``.

    Returns
    -------
    Tensor
        ``root_x`` with implicit derivatives attached.
    """
    if linear_solver == "gmres":
        method: Literal["gmres"] | Callable[..., LinearSolveResult] = "gmres"
    elif linear_solver == "auto":
        method = _dense_lu_or_gmres
    elif linear_solver == "dense_lu":
        method = partial(_dense_lu_or_gmres, force_dense=True)
    else:
        raise ValueError(
            f"Unknown linear_solver {linear_solver!r}. "
            "Expected one of 'auto', 'gmres', 'dense_lu'."
        )

    eff_atol = max(atol, 10.0 * torch.finfo(root_x.dtype).eps)
    return implicit_fixed_point(
        raw_map,
        stop_gradient(root_x),
        *parameters,
        method=method,
        rtol=rtol,
        atol=eff_atol,
        maxiter=maxiter,
    )


def _partition_scf_inputs(
    inputs: SCFInputs,
) -> tuple[tuple[Any, ...], pytree.TreeSpec, tuple[Any, ...], tuple[int, ...]]:
    """Split ``inputs`` into dynamic AD/vmap leaves and plain static leaves."""
    leaves, spec = pytree.tree_flatten(inputs)
    compiling = is_compiling()
    static_leaves: list[Any] = []
    dynamic_indices: list[int] = []
    dynamic_params: list[Any] = []
    for idx, leaf in enumerate(leaves):
        if not isinstance(leaf, Tensor):
            static_leaves.append(leaf)
            continue

        if compiling:
            dynamic = leaf.is_floating_point()
            static_val: Any = leaf
        elif is_vmapped(leaf) or (
            leaf.is_floating_point() and tracks_derivatives(leaf)
        ):
            dynamic = True
            static_val = None
        else:
            # Strip empty top-level functorch wrappers (e.g. Jvp with
            # tangent=None on bool/int/constant leaves) so static leaves carry
            # no functorch level that could escape inside implicit_fixed_point.
            raw = unwrap_functorch_tensor(leaf, allow_vmap=False)
            if raw is None:
                dynamic = True
                static_val = None
            else:
                dynamic = False
                static_val = raw

        if dynamic:
            # Leave None at dynamic slots so the map does not retain extra
            # references to live AD/vmap tensors outside *parameters.
            static_leaves.append(None)
            dynamic_indices.append(idx)
            dynamic_params.append(
                leaf.clone(memory_format=torch.contiguous_format)
                if leaf.is_floating_point()
                else leaf
            )
        else:
            static_leaves.append(static_val)

    return (
        tuple(dynamic_params),
        spec,
        tuple(static_leaves),
        tuple(dynamic_indices),
    )


# eq=False keeps the identity hash: the fields hold tensors, and dynamo hashes
# the instance while tracing its __init__, before the fields are set.
@dataclass(frozen=True, eq=False)
class _ImplicitPotentialMap:
    """Callable wrapper reconstructing ``SCFInputs`` inside ``implicit_fixed_point``."""

    spec: pytree.TreeSpec
    layout: MultipoleLayout
    static_leaves: tuple[Any, ...]
    dynamic_indices: tuple[int, ...]

    def _reconstruct(self, parameters: tuple[Any, ...]) -> SCFInputs:
        """Reassemble ``SCFInputs`` from dynamic ``parameters`` and static leaves."""
        leaves = list(self.static_leaves)
        for idx, value in zip(self.dynamic_indices, parameters):
            leaves[idx] = value

        return pytree.tree_unflatten(leaves, self.spec)

    def evaluate(self, x: Tensor, *parameters: Any) -> SCFStep:
        """Evaluate the full ``SCFStep`` for ``x`` and flattened ``parameters``."""
        return potential_map(x, self._reconstruct(parameters), self.layout)

    def __call__(self, x: Tensor, *parameters: Any) -> Tensor:
        """Return the mapped packed potential tensor ``G(x, parameters)``."""
        return potential_map(
            x,
            self._reconstruct(parameters),
            self.layout,
            include_fenergy=False,
        ).mapped_x


def attach_potential_root(
    converged_charges: Charges,
    inputs: SCFInputs,
    *,
    rtol: float = _LINEAR_SOLVE_RTOL,
    atol: float = _LINEAR_SOLVE_ATOL,
    maxiter: int | None = None,
) -> tuple[Potential, SCFStep]:
    """Evaluate the converged root with fast primal singlepoint or implicit AD.

    Parameters
    ----------
    converged_charges : Charges
        Self-consistent multipole charges at convergence.
    inputs : SCFInputs
        Structured SCF inputs.
    rtol : float, optional
        Relative tolerance for implicit response linear solves. Defaults to
        ``1e-10``.
    atol : float, optional
        Absolute tolerance for implicit response linear solves. Defaults to
        ``1e-12``.
    maxiter : int | None, optional
        Maximum Krylov iterations when GMRES is used. Defaults to ``None``.

    Returns
    -------
    tuple[Potential, SCFStep]
        Converged SCF potential (with implicit derivatives attached when any
        input leaf tracks AD) and the corresponding :class:`~.data.SCFStep`.
    """
    if not inputs_track_derivatives(inputs):
        pot_root = potential_from_charges(converged_charges, inputs)
        step = evaluate_potential(pot_root, inputs, primal=True)
        return potential_from_charges(step.charges, inputs), step

    params, spec, static_leaves, dynamic_indices = _partition_scf_inputs(inputs)
    if not any(isinstance(p, Tensor) and p.is_floating_point() for p in params):
        pot_root = potential_from_charges(converged_charges, inputs)
        step = evaluate_potential(pot_root, inputs, primal=True)
        return potential_from_charges(step.charges, inputs), step

    pot_root = potential_from_charges(
        stop_gradient_tree(converged_charges), stop_gradient_tree(inputs)
    )
    layout = pot_root.layout(nat=int(inputs.numbers.shape[-1]))
    root_v = stop_gradient(pot_root.pack(layout))
    attached = implicit_root(
        root_v,
        *params,
        raw_map=_ImplicitPotentialMap(
            spec, layout, static_leaves, dynamic_indices
        ),
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
    )
    step = evaluate_potential(Potential.unpack(attached, layout), inputs)
    return potential_from_charges(step.charges, inputs), step
