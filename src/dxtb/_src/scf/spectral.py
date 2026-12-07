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
SCF: Gauge-Invariant Spectral Density
=====================================

Eigenvector-free, arbitrary-order smooth spectral matrix functions for SCF
orthogonalization, finite-temperature Fermi filling, and zero-temperature
Aufbau projection.

Standard eigendecomposition backward passes divide by eigenvalue gaps
:math:`(\varepsilon_i - \varepsilon_j)^{-1}` and diverge at exact or near
orbital degeneracies. This module differentiates spectral matrix functions
directly on the gauge-invariant matrix level:

- **Overlap inverse square root** :math:`X = S^{-1/2}` via the continuous
  Sylvester equation :math:`S^{1/2}\,\mathrm{d}X + \mathrm{d}X\,S^{1/2} = -X\,\mathrm{d}S\,X`.
- **Matrix Fermi occupation** :math:`f(X) = (I + e^X)^{-1}` via a 3-tier
  dispatch: primal ``eigh`` (order 0), Daleckii--Krein divided differences
  :math:`\Gamma^{(1)}` (order 1) and :math:`\Gamma^{(2)}` (order 2), and
  eigenbasis ``[5/6]`` Padé + tanh-doubling via diagonal Sylvester solves
  (order :math:`\ge 3`).
- **Aufbau spectral projectors** :math:`P = \frac{1}{2}(I - \operatorname{sign}(X))`
  via the matrix sign Sylvester identity
  :math:`|X|\,\mathrm{d}S + \mathrm{d}S\,|X| = \mathrm{d}X - S\,\mathrm{d}X\,S`.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from tad_mctc.autograd import attach_gradient, nested_jvp
from tad_mctc.tools.compile import is_compiling
from tad_mctc.typing import Tensor
from torch.utils import _pytree as pytree

from dxtb._src.utils.tensors import (
    disable_functorch,
    tracks_derivatives,
    unwrap_functorch_tensor,
)
from dxtb._src.utils.tensors import unwrap_if_dead as _unwrap_dead

if TYPE_CHECKING:
    from dxtb._src.wavefunction.filling import _FermiCoreState

__all__ = [
    "aufbau_density_matrix",
    "fermi_density_and_free_energy",
    "fermi_density_matrix",
    "stop_gradient",
    "stop_gradient_tree",
    "symmetric_inverse_sqrt",
]

_LN2 = math.log(2.0)
_MAX_DIFF_STEP_KT = 3.0
_FERMI_DK1_SMALL = 1.0e-2
_FERMI_DK2_DIAG_SMALL = 1.0e-2
_FERMI_DK2_NEAR = 1.0e-5
_FERMI_EIGEN_TANH_MAX_STEPS = 54
_FERMI_EIGEN_TANH_FALLBACK_STEPS = 36


def _sym(matrix: Tensor) -> Tensor:
    """Return the symmetric part ``(M + M^T) / 2``."""
    return 0.5 * (matrix + matrix.mT)


def _to_eig(matrix: Tensor, evecs: Tensor) -> Tensor:
    """Project the symmetric part of ``matrix`` into eigenbasis ``evecs``."""
    return evecs.mT @ _sym(matrix) @ evecs


def _from_eig(matrix: Tensor, evecs: Tensor) -> Tensor:
    """Rotate ``matrix`` back from eigenbasis ``evecs`` and symmetrize."""
    return _sym(evecs @ matrix @ evecs.mT)


def _align_vmap(t: Tensor, bdim: int | None, n: int) -> Tensor:
    """Move ``bdim`` to leading dimension 0 or broadcast unbatched ``t``."""
    return (
        t.unsqueeze(0).expand(n, *t.shape)
        if bdim is None
        else t.movedim(bdim, 0)
    )


def _vmap_apply(
    fn: Any,
    info: Any,
    in_dims: tuple[int | None, ...],
    *tensors: Tensor | None,
    out_dims: Any = 0,
) -> tuple[Any, Any]:
    """Align non-``None`` tensors along batch dim 0 and invoke ``fn.apply``."""
    n = info.batch_size
    args = [
        None if t is None else _align_vmap(t, dm, n)
        for t, dm in zip(tensors, in_dims)
    ]
    return fn.apply(*args), out_dims


class _StopGradient(torch.autograd.Function):
    """Peel reverse-AD and forward-AD tangents while preserving ``vmap``."""

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return x.clone()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del inputs
        ctx.mark_non_differentiable(output)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> None:  # type: ignore[override]
        del ctx, grad_output
        return None

    @staticmethod
    @nested_jvp
    def jvp(ctx: Any, tangent: Tensor | None) -> None:  # type: ignore[override]
        del ctx, tangent
        return None

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], x: Tensor
    ) -> tuple[Tensor, int | None]:
        del info
        return _StopGradient.apply(x), in_dims[0]


def stop_gradient(x: Tensor) -> Tensor:
    """Return ``x`` with reverse and forward AD stopped while keeping ``vmap``.

    Parameters
    ----------
    x : Tensor
        Input tensor. Non-floating/non-complex tensors are returned unchanged.

    Returns
    -------
    Tensor
        Value-equal copy of ``x`` detached from reverse and forward AD.
    """
    if not (x.is_floating_point() or x.is_complex()):
        return x

    return x.detach() if is_compiling() else _StopGradient.apply(x)


def _stop_leaf(leaf: Any) -> Any:
    """Apply ``stop_gradient`` to tensor leaves of a PyTree."""
    return stop_gradient(leaf) if isinstance(leaf, Tensor) else leaf


def stop_gradient_tree(tree: Any) -> Any:
    """Stop reverse and forward AD on every floating tensor leaf in ``tree``.

    Parameters
    ----------
    tree : Any
        Arbitrary PyTree containing tensors and auxiliary metadata.

    Returns
    -------
    Any
        PyTree with :func:`stop_gradient` applied to all tensor leaves.
    """
    return pytree.tree_map(_stop_leaf, tree)


class _SylvesterSolve(torch.autograd.Function):
    r"""Solve the symmetric Sylvester equation with arbitrary-order smooth AD.

    Given symmetric positive-definite :math:`Y = U \operatorname{diag}(d) U^\top`
    (or diagonal primal :math:`Y = \operatorname{diag}(d)` when ``evecs is None``)
    and symmetric :math:`B`, solves

    .. math::

        Y Z + Z Y = B
        \iff
        \tilde{Z}_{ij} = \frac{\tilde{B}_{ij}}{d_i + d_j},
        \qquad
        \tilde{M} = U^\top M U.

    Differentiating :math:`Y Z + Z Y = B` recursively invokes the same solver
    for all forward and reverse orders without ever differentiating ``eigh``:

    .. math::

        Y\,\mathrm{d}Z + \mathrm{d}Z\,Y = \mathrm{d}B - (\mathrm{d}Y\,Z + Z\,\mathrm{d}Y),
        \qquad
        Y W + W Y = \bar{Z},
        \quad
        \bar{B} = W,
        \quad
        \bar{Y} = -\tfrac{1}{2}(W Z + Z W + (W Z + Z W)^\top).
    """

    @staticmethod
    def forward(
        y: Tensor, b: Tensor, evecs: Tensor | None, diag_vals: Tensor
    ) -> Tensor:
        del y
        b_sym = _sym(b)
        denom = diag_vals.unsqueeze(-1) + diag_vals.unsqueeze(-2)
        if evecs is None:
            # Diagonal primal Y = diag(d): b_sym / (d_i + d_j) is already symmetric.
            return b_sym / denom

        return _from_eig((evecs.mT @ b_sym @ evecs) / denom, evecs)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        y, _b, evecs, diag_vals = inputs
        ctx.save_for_backward(y, output, evecs, diag_vals)
        ctx.save_for_forward(y, output, evecs, diag_vals)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dy: Tensor | None,
        db: Tensor | None,
        _du: Tensor | None,
        _dd: Tensor | None,
    ) -> Tensor:
        del _du, _dd
        y, z, evecs, diag_vals = ctx.saved_for_forward
        rhs = torch.zeros_like(z) if db is None else db
        if dy is not None:
            # Y dZ + dZ Y = dB - (dY Z + Z dY)
            rhs = rhs - (dy @ z + z @ dy)

        return _SylvesterSolve.apply(y, rhs, evecs, diag_vals)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dz: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        y, z, evecs, diag_vals = ctx.saved_tensors

        # Solve adjoint Sylvester Y W + W Y = sym(dz)
        w = _SylvesterSolve.apply(y, _sym(dz), evecs, diag_vals)
        gy = -_sym(w @ z + z @ w) if ctx.needs_input_grad[0] else None
        gb = w if ctx.needs_input_grad[1] else None
        return gy, gb, None, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        y: Tensor,
        b: Tensor,
        evecs: Tensor | None,
        diag_vals: Tensor,
    ) -> tuple[Tensor, int]:
        return _vmap_apply(
            _SylvesterSolve, info, in_dims, y, b, evecs, diag_vals
        )


class _SymmetricInverseSqrt(torch.autograd.Function):
    r"""Exact :math:`X = S^{-1/2}` via ``eigh(S)`` and Sylvester AD.

    Differentiating the defining relation :math:`X S X = I` with
    :math:`Y = \frac{1}{2}(S X + X S) = S^{1/2}` yields the symmetric Sylvester
    tangent equation and its adjoint:

    .. math::

        Y\,\mathrm{d}X + \mathrm{d}X\,Y = -X\,\mathrm{d}S\,X,
        \qquad
        Y W + W Y = \bar{X},
        \quad
        \bar{S} = -X W X.
    """

    @staticmethod
    def forward(overlap: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s_sym = _sym(overlap)
        fin = torch.isfinite(s_sym).all(dim=(-1, -2))
        eye = torch.eye(
            s_sym.shape[-1], dtype=s_sym.dtype, device=s_sym.device
        ).expand_as(s_sym)
        evals, evecs = torch.linalg.eigh(
            torch.where(fin[..., None, None], s_sym, eye)
        )
        valid = fin & (evals > 0.0).all(dim=-1)
        clamped = evals.clamp_min(torch.finfo(s_sym.dtype).tiny)
        x = _sym((evecs * clamped.rsqrt().unsqueeze(-2)) @ evecs.mT)
        return (
            torch.where(valid[..., None, None], x, float("nan")),
            evecs,
            clamped.sqrt(),
        )

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        x, evecs, sqrt_evals = output
        ctx.mark_non_differentiable(evecs, sqrt_evals)
        ctx.save_for_backward(inputs[0], x, evecs, sqrt_evals)
        ctx.save_for_forward(inputs[0], x, evecs, sqrt_evals)

    @staticmethod
    @nested_jvp
    def jvp(ctx: Any, ds: Tensor | None) -> tuple[Tensor, None, None]:  # type: ignore[override]
        ovlp, x, evecs, sqrt_evals = ctx.saved_for_forward
        if ds is None:
            return torch.zeros_like(x), None, None

        s_sym, ds_sym = _sym(ovlp), _sym(ds)

        # S^{1/2} dX + dX S^{1/2} = -X dS X with Y = sym(S X) = S^{1/2}
        dx = _SylvesterSolve.apply(
            _sym(s_sym @ x), -(x @ ds_sym @ x), evecs, sqrt_evals
        )
        return dx, None, None

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dx: Tensor | None, _du: Tensor | None, _ds: Tensor | None
    ) -> Tensor | None:
        del _du, _ds
        if dx is None:
            return None

        ovlp, x, evecs, sqrt_evals = ctx.saved_tensors
        s_sym = _sym(ovlp)
        w = _SylvesterSolve.apply(_sym(s_sym @ x), _sym(dx), evecs, sqrt_evals)
        return -_sym(x @ w @ x)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], overlap: Tensor
    ) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[int, int, int]]:
        return _vmap_apply(
            _SymmetricInverseSqrt, info, in_dims, overlap, out_dims=(0, 0, 0)
        )


def symmetric_inverse_sqrt(overlap: Tensor) -> Tensor:
    """Return ``S^{-1/2}`` via ``eigh(S)`` with arbitrary-order smooth AD.

    Parameters
    ----------
    overlap : Tensor
        Symmetric positive-definite overlap matrix (shape: ``(..., nao, nao)``).

    Returns
    -------
    Tensor
        Symmetric inverse square root :math:`S^{-1/2}` in ``overlap.dtype``.
    """
    return _SymmetricInverseSqrt.apply(overlap.to(torch.float64))[0].to(
        overlap.dtype
    )


def _scalar_true_host(flag: Tensor) -> bool:
    """Return ``True`` on CPU when unbatched scalar ``flag`` is ``True``."""
    if flag.device.type != "cpu" or flag.ndim != 0:
        return False

    raw = unwrap_functorch_tensor(flag, allow_vmap=False)
    if raw is None or raw.ndim != 0:
        return False

    with disable_functorch():
        return bool(raw.all())


def _all_true_host(mask: Tensor | None) -> bool:
    """Return ``True`` on CPU when ``mask`` is ``None`` or all-``True``."""
    if mask is None:
        return True

    if mask.device.type != "cpu":
        return False

    raw = unwrap_functorch_tensor(mask, allow_vmap=True)
    if raw is None:
        return False

    with disable_functorch():
        return bool(raw.all().item())


def _prepare_matrix(
    matrix: Tensor,
    l_inv: Tensor | None,
    mask: Tensor | None,
    *,
    all_active: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Orthogonalize ``matrix`` with ``l_inv`` and shift inactive padding above the spectrum."""
    matrix = _sym(matrix)
    is_all = (
        (all_active and matrix.device.type == "cpu")
        if all_active is not None
        else _all_true_host(mask)
    )

    # When every orbital is active (unpadded 1D System or uniform conformer
    # vmap), there are no inactive padding orbitals to mask or shift above the
    # spectrum, avoiding (nao, nao) boolean masks, eye(nao), and Gershgorin row
    # norms on every SCF iteration while giving bit-identical h_orth == spec_h.
    if is_all:
        if l_inv is not None:
            matrix = l_inv @ matrix @ l_inv.mT

        active = (
            mask
            if (mask is not None and mask.shape == matrix.shape[:-1])
            else torch.ones(
                matrix.shape[:-1], dtype=torch.bool, device=matrix.device
            )
        )
        return matrix, matrix, active

    active = (
        torch.ones(matrix.shape[:-1], dtype=torch.bool, device=matrix.device)
        if mask is None
        else torch.broadcast_to(
            mask.to(device=matrix.device, dtype=torch.bool), matrix.shape[:-1]
        )
    )

    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    matrix = torch.where(pair, matrix, 0.0)
    if l_inv is not None:
        li = torch.where(pair, l_inv, 0.0)
        matrix = li @ matrix @ li.mT

    # Gershgorin upper bound: sentinel > max active eigenvalue so inactive
    # padding sits strictly above the active spectrum.
    cnt = active.sum(-1).clamp_min(1).to(matrix.dtype)
    center = matrix.diagonal(dim1=-2, dim2=-1).sum(-1) / cnt
    eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    bound = torch.where(
        active, (matrix - center[..., None, None] * eye).abs().sum(-1), 0.0
    ).amax(-1)
    sentinel = (center.detach() + bound.detach() + 1.0).unsqueeze(-1)
    return (
        matrix,
        matrix + torch.diag_embed(torch.where(active, 0.0, sentinel)),
        active,
    )


def _eigen_tanh_step_count(spow: Tensor) -> int:
    """Return bounded doubling count on CPU, or static fallback otherwise."""
    if is_compiling() or spow.device.type != "cpu":
        return _FERMI_EIGEN_TANH_FALLBACK_STEPS

    raw = unwrap_functorch_tensor(spow, allow_vmap=True)
    if raw is None or raw.numel() == 0:
        return _FERMI_EIGEN_TANH_FALLBACK_STEPS

    with disable_functorch():
        return max(0, min(_FERMI_EIGEN_TANH_MAX_STEPS, int(raw.amax().item())))


def _eigen_tanh_fermi_raw(x_eig: Tensor, evals: Tensor) -> Tensor:
    r"""Evaluate :math:`f(X) = \frac{1}{2}(I - \tanh(X / 2))` in the primal eigenbasis.

    Used for order :math:`\ge 3` derivatives where ``primal(x_eig) = diag(evals)``
    allows every linear solve to reduce to a diagonal Sylvester division
    (``evecs=None``, zero LU factorizations):

    .. math::

        A = 2^{-s - 1} X,
        \qquad
        Q(A)\,T_0 + T_0\,Q(A) = 2 P(A)
        \quad (\text{[5/6] Padé for } \tanh A),

    followed by :math:`s` hyperbolic-tangent doubling steps:

    .. math::

        (I + T_k^2)\,T_{k+1} + T_{k+1}\,(I + T_k^2) = 4 T_k,
        \qquad
        f(X) = \tfrac{1}{2}(I - T_s).
    """
    n = x_eig.shape[-1]
    eye = torch.eye(n, dtype=x_eig.dtype, device=x_eig.device).expand_as(x_eig)
    half_ev = 0.5 * evals
    max_abs = half_ev.abs().amax(dim=-1).clamp_min(0.125)
    spow = (
        torch.ceil(torch.log2(max_abs / 0.125))
        .to(torch.long)
        .clamp(0, _FERMI_EIGEN_TANH_MAX_STEPS)
    )
    scale = torch.pow(x_eig.new_tensor(2.0), spow)

    a = 0.5 * x_eig / scale[..., None, None]
    a_ev = half_ev / scale[..., None]

    # [5/6] Pade approximant of tanh(a): Q(a) T + T Q(a) = 2 P(a), solved via
    # diagonal Sylvester since primal(Q(a)) = diag(q_ev) > 0.
    a2 = a @ a
    a4 = a2 @ a2
    p = a @ (10395.0 * eye + 1260.0 * a2 + 21.0 * a4)
    q = 10395.0 * eye + 4725.0 * a2 + 210.0 * a4 + a4 @ a2
    a_ev2 = a_ev * a_ev
    a_ev4 = a_ev2 * a_ev2
    q_ev = 10395.0 + 4725.0 * a_ev2 + 210.0 * a_ev4 + a_ev4 * a_ev2

    t = _SylvesterSolve.apply(q, 2.0 * p, None, q_ev)
    t_ev = torch.tanh(a_ev)

    # Doubling: tanh(2x) = 2 tanh(x) / (1 + tanh(x)^2).
    for idx in range(_eigen_tanh_step_count(spow)):
        d_ev = 1.0 + t_ev * t_ev
        doubled = _SylvesterSolve.apply(eye + t @ t, 4.0 * t, None, d_ev)
        upd = idx < spow
        t = torch.where(upd[..., None, None], doubled, t)
        t_ev = torch.where(upd[..., None], 2.0 * t_ev / d_ev, t_ev)

    return 0.5 * (eye - _sym(t))


def _eigen_tanh_frechet1(x_eig: Tensor, e_eig: Tensor, evals: Tensor) -> Tensor:
    """Evaluate 1st Frechet derivative of ``_eigen_tanh_fermi_raw`` in eigenbasis."""
    fermi_eval = functools.partial(_eigen_tanh_fermi_raw, evals=evals)
    return torch.func.jvp(fermi_eval, (x_eig,), (e_eig,))[1]


def _eigen_tanh_frechet2(
    x_eig: Tensor, e1_eig: Tensor, e2_eig: Tensor, evals: Tensor
) -> Tensor:
    """Evaluate 2nd Frechet derivative of ``_eigen_tanh_fermi_raw`` in eigenbasis."""
    frechet1_eval = functools.partial(_eigen_tanh_frechet1, evals=evals)
    return torch.func.jvp(
        frechet1_eval,
        (x_eig, e1_eig),
        (e2_eig, torch.zeros_like(e1_eig)),
    )[1]


def _fermi_gamma1(
    evals: Tensor,
    *,
    f: Tensor | None = None,
    diff: Tensor | None = None,
) -> Tensor:
    r"""Smooth 1st Daleckii--Krein divided difference for :math:`f(e) = \sigma(-e)`.

    .. math::

        \Gamma^{(1)}_{ij} = \frac{f(e_i) - f(e_j)}{e_i - e_j}
        = -\sqrt{f_i (1 - f_i)\, f_j (1 - f_j)}\,
        \frac{\sinh(\Delta_{ij} / 2)}{\Delta_{ij} / 2},
        \qquad
        \Delta_{ij} = e_i - e_j.

    For :math:`|\Delta_{ij}| \le 10^{-2}`, the :math:`\sinh(u)/u` midpoint
    Taylor series :math:`1 + \Delta^2 / 24 + \Delta^4 / 1920` avoids
    :math:`0 / 0` cancellation at exact or near-degenerate MOs.
    """
    if f is None:
        f = torch.sigmoid(-evals)

    if diff is None:
        diff = evals.unsqueeze(-1) - evals.unsqueeze(-2)

    sf = torch.sqrt((f * (1.0 - f)).clamp_min(0.0))
    small = diff.abs() <= _FERMI_DK1_SMALL
    d2 = torch.where(small, diff * diff, 0.0)
    g_small = -(1.0 + d2 * (1.0 / 24.0 + d2 * (1.0 / 1920.0))) * (
        sf.unsqueeze(-1) * sf.unsqueeze(-2)
    )
    safe_diff = torch.where(small, 1.0, diff)
    g_large = (f.unsqueeze(-1) - f.unsqueeze(-2)) / safe_diff
    return torch.where(small, g_small, g_large)


def _fermi_gamma2_diag(f: Tensor, diff: Tensor, gamma1: Tensor) -> Tensor:
    r"""Smooth 2nd divided difference :math:`\Gamma^{(2)}_{ij} = f^{[2]}(e_i, e_j, e_i)`.

    .. math::

        \Gamma^{(2)}_{ij} = \frac{f'(e_i) - \Gamma^{(1)}_{ij}}{e_i - e_j}
        = \sum_{k=2}^{5} \frac{f^{(k)}(e_i)}{k!}\,(e_j - e_i)^{k - 2}
        + \mathcal{O}\bigl((e_j - e_i)^4\bigr).

    Uses the degree-3 local Taylor expansion around :math:`e_i` for
    :math:`|e_i - e_j| \le 10^{-2}` to avoid :math:`0 / 0` loss of precision at
    degenerate MOs.
    """
    # Derivatives of f(e) = sigmoid(-e) in terms of w = f(1 - f), s = 1 - 2f.
    w = f * (1.0 - f)
    s = 1.0 - 2.0 * f
    f1 = -w
    f2 = w * s
    f3 = -w * (1.0 - 6.0 * w)
    f4 = w * s * (1.0 - 12.0 * w)
    f5 = -w * (1.0 - 30.0 * w + 120.0 * w * w)
    small = diff.abs() <= _FERMI_DK2_DIAG_SMALL
    d = torch.where(small, -diff, 0.0)
    d2 = d * d
    g2_small = (
        0.5 * f2.unsqueeze(-1)
        + (1.0 / 6.0) * f3.unsqueeze(-1) * d
        + (1.0 / 24.0) * f4.unsqueeze(-1) * d2
        + (1.0 / 120.0) * f5.unsqueeze(-1) * (d2 * d)
    )
    safe_diff = torch.where(small, 1.0, diff)
    g2_large = (f1.unsqueeze(-1) - gamma1) / safe_diff
    return torch.where(small, g2_small, g2_large)


def _fermi_d2_eig(evals: Tensor, e1: Tensor, e2: Tensor) -> Tensor:
    r"""Compute :math:`D^2 f(\operatorname{diag}(e))[E_1, E_2]` in eigenbasis.

    Evaluates the second-order Daleckii--Krein sum

    .. math::

        \bigl(D^2 f(\Lambda)[E_1, E_2]\bigr)_{ij}
        = \sum_k f^{[2]}(e_i, e_k, e_j)\,
        \bigl((E_1)_{ik}(E_2)_{kj} + (E_2)_{ik}(E_1)_{kj}\bigr)

    in 4 matrix multiplications (:math:`\mathcal{O}(N^2)` memory): separated
    pairs use :math:`f^{[2]}(e_i, e_k, e_j) = (\Gamma^{(1)}_{ik} - \Gamma^{(1)}_{kj}) / (e_i - e_j)`,
    while near-degenerate pairs (:math:`|e_i - e_j| \le 10^{-5}`) evaluate the
    symmetrized limit via :math:`\Gamma^{(2)}_{ik}`.
    """
    f = torch.sigmoid(-evals)
    diff = evals.unsqueeze(-1) - evals.unsqueeze(-2)
    g1 = _fermi_gamma1(evals, f=f, diff=diff)
    g2 = _fermi_gamma2_diag(f, diff, g1)
    near = diff.abs() <= _FERMI_DK2_NEAR
    safe_diff = torch.where(near, 1.0, diff)
    m = (g1 * e1) @ e2 + (g1 * e2) @ e1
    off = (m - m.mT) / safe_diff
    nn = (g2 * e1) @ e2 + (g2 * e2) @ e1
    return torch.where(near, _sym(nn), off)


def _fermi2_eig_inputs(
    x: Tensor, e1: Tensor, e2: Tensor, evecs: Tensor, evals: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Lift ``(x, e1, e2)`` into the primal eigenbasis ``evecs``."""
    if is_compiling() or tracks_derivatives(x):
        x_sym = _sym(x)
        x_eig = (
            torch.diag_embed(evals)
            + evecs.mT @ (x_sym - stop_gradient(x_sym)) @ evecs
        )
    else:
        x_eig = torch.diag_embed(evals)

    return x_eig, _to_eig(e1, evecs), _to_eig(e2, evecs)


class _FermiFrechet2(torch.autograd.Function):
    """Order-2 Daleckii--Krein operator with arbitrary-order EigenTanh AD (>=3)."""

    @staticmethod
    def forward(
        x: Tensor, e1: Tensor, e2: Tensor, evecs: Tensor, evals: Tensor
    ) -> Tensor:
        del x
        e1_eig = _to_eig(e1, evecs)
        e2_eig = _to_eig(e2, evecs)
        return _from_eig(_fermi_d2_eig(evals, e1_eig, e2_eig), evecs)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dx: Tensor | None,
        de1: Tensor | None,
        de2: Tensor | None,
        _du: Tensor | None,
        _dl: Tensor | None,
    ) -> Tensor:
        del _du, _dl
        x, e1, e2, evecs, evals = ctx.saved_for_forward

        # When x has no tangent, D^2 f(x)[e1, e2] is purely bilinear in (e1, e2)
        # and stays in order-2 DK2 without invoking EigenTanh.
        if dx is None:
            out: Tensor | None = None
            if de1 is not None:
                out = _FermiFrechet2.apply(x, de1, e2, evecs, evals)

            if de2 is not None:
                term = _FermiFrechet2.apply(x, e1, de2, evecs, evals)
                out = term if out is None else out + term

            return torch.zeros_like(e1) if out is None else out

        x_eig, e1_eig, e2_eig = _fermi2_eig_inputs(x, e1, e2, evecs, evals)
        dx_eig = _to_eig(dx, evecs)
        de1_eig = (
            torch.zeros_like(e1_eig) if de1 is None else _to_eig(de1, evecs)
        )
        de2_eig = (
            torch.zeros_like(e2_eig) if de2 is None else _to_eig(de2, evecs)
        )
        frechet2_eval = functools.partial(_eigen_tanh_frechet2, evals=evals)
        _, out_eig = torch.func.jvp(
            frechet2_eval,
            (x_eig, e1_eig, e2_eig),
            (dx_eig, de1_eig, de2_eig),
        )
        return _from_eig(out_eig, evecs)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, gout: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None]:
        if gout is None:
            return None, None, None, None, None

        x, e1, e2, evecs, evals = (_unwrap_dead(t) for t in ctx.saved_tensors)
        gout = _unwrap_dead(gout)

        # Symmetry of the trilinear form <G, D^2 f(x)[E1, E2]> lets VJP wrt
        # (e1, e2) stay in order-2 DK2 whenever x does not require a gradient.
        if not ctx.needs_input_grad[0]:
            ge1 = (
                _FermiFrechet2.apply(x, gout, e2, evecs, evals)
                if ctx.needs_input_grad[1]
                else None
            )
            ge2 = (
                _FermiFrechet2.apply(x, e1, gout, evecs, evals)
                if ctx.needs_input_grad[2]
                else None
            )
            return None, ge1, ge2, None, None

        x_eig, e1_eig, e2_eig = _fermi2_eig_inputs(x, e1, e2, evecs, evals)
        g_eig = _to_eig(gout, evecs)
        frechet2_eval = functools.partial(_eigen_tanh_frechet2, evals=evals)
        _, pullback = torch.func.vjp(frechet2_eval, x_eig, e1_eig, e2_eig)
        gx_eig, ge1_eig, ge2_eig = pullback(g_eig)
        return (
            _from_eig(gx_eig, evecs),
            _from_eig(ge1_eig, evecs) if ctx.needs_input_grad[1] else None,
            _from_eig(ge2_eig, evecs) if ctx.needs_input_grad[2] else None,
            None,
            None,
        )

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        x: Tensor,
        e1: Tensor,
        e2: Tensor,
        evecs: Tensor,
        evals: Tensor,
    ) -> tuple[Tensor, int]:
        return _vmap_apply(
            _FermiFrechet2, info, in_dims, x, e1, e2, evecs, evals
        )


class _FermiFrechet1(torch.autograd.Function):
    r"""Order-1 Daleckii--Krein operator :math:`D f(X)[E] = U (\Gamma^{(1)} \odot (U^\top E U)) U^\top`."""

    @staticmethod
    def forward(x: Tensor, e: Tensor, evecs: Tensor, evals: Tensor) -> Tensor:
        del x
        g1 = _fermi_gamma1(evals)
        return _from_eig(g1 * _to_eig(e, evecs), evecs)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dx: Tensor | None,
        de: Tensor | None,
        _du: Tensor | None,
        _dl: Tensor | None,
    ) -> Tensor:
        del _du, _dl
        x, e, evecs, evals = ctx.saved_for_forward
        out: Tensor | None = None
        if de is not None:
            out = _FermiFrechet1.apply(x, de, evecs, evals)

        if dx is not None:
            term = _FermiFrechet2.apply(x, e, dx, evecs, evals)
            out = term if out is None else out + term

        return torch.zeros_like(e) if out is None else out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, gout: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        if gout is None:
            return None, None, None, None

        x, e, evecs, evals = ctx.saved_tensors
        gx = (
            _FermiFrechet2.apply(x, e, gout, evecs, evals)
            if ctx.needs_input_grad[0]
            else None
        )
        ge = (
            _FermiFrechet1.apply(x, gout, evecs, evals)
            if ctx.needs_input_grad[1]
            else None
        )
        return gx, ge, None, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        x: Tensor,
        e: Tensor,
        evecs: Tensor,
        evals: Tensor,
    ) -> tuple[Tensor, int]:
        return _vmap_apply(_FermiFrechet1, info, in_dims, x, e, evecs, evals)


class _MatrixFermiDK(torch.autograd.Function):
    r"""3-tier spectral Fermi function :math:`f(X) = \sigma(-X)`.

    Dispatches smoothly across differentiation orders from one shared primal
    eigendecomposition :math:`X = U \operatorname{diag}(e) U^\top`:

    - Order 0: :math:`U \operatorname{diag}(\sigma(-e)) U^\top`.
    - Order 1: Daleckii--Krein :math:`\Gamma^{(1)}` (:class:`_FermiFrechet1`).
    - Order 2: Daleckii--Krein :math:`\Gamma^{(2)}` (:class:`_FermiFrechet2`).
    - Order :math:`\ge 3`: eigenbasis ``[5/6]`` Padé + tanh-doubling
      (:func:`_eigen_tanh_fermi_raw`).
    """

    @staticmethod
    def forward(x: Tensor, evecs: Tensor, evals: Tensor) -> Tensor:
        del x
        f = torch.sigmoid(-evals)
        return _sym((evecs * f.unsqueeze(-2)) @ evecs.mT)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dx: Tensor | None,
        _du: Tensor | None,
        _dl: Tensor | None,
    ) -> Tensor:
        del _du, _dl
        x, evecs, evals = ctx.saved_for_forward
        if dx is None:
            return torch.zeros_like(x)

        return _FermiFrechet1.apply(x, dx, evecs, evals)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, gd: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        if gd is None:
            return None, None, None

        x, evecs, evals = ctx.saved_tensors
        return _FermiFrechet1.apply(x, gd, evecs, evals), None, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        x: Tensor,
        evecs: Tensor,
        evals: Tensor,
    ) -> tuple[Tensor, int]:
        return _vmap_apply(_MatrixFermiDK, info, in_dims, x, evecs, evals)


def _precompute_fermi_basis(
    rel: Tensor, active: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute one shared primal ``eigh`` of ``rel`` across all Newton steps."""
    fin = torch.isfinite(rel).all(dim=(-1, -2))
    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    diag_eye = torch.eye(
        rel.shape[-1], dtype=torch.bool, device=rel.device
    ).expand(rel.shape)

    # Keep active block and detached inactive sentinel diagonal; zero any stray
    # inactive off-diagonals so eigenvectors stay strictly block-diagonal.
    rel_block = torch.where(pair | diag_eye, rel, 0.0)
    rel_safe = torch.where(fin[..., None, None], rel_block, 0.0)
    rel_p = stop_gradient(_sym(rel_safe))
    evals, evecs = torch.linalg.eigh(rel_p)
    return evecs, evals, fin


def _matrix_fermi(
    matrix: Tensor,
    shift: Tensor,
    kt: Tensor,
    active: Tensor,
    *,
    basis: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Evaluate the symmetric matrix Fermi function via 3-tier spectral AD."""
    eye_2d = torch.eye(
        matrix.shape[-1], dtype=matrix.dtype, device=matrix.device
    )
    eye = eye_2d.expand(matrix.shape)
    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    act_any = active.any(-1)
    if basis is None:
        fin_mat = torch.where(pair, torch.isfinite(matrix), True).all(
            dim=(-1, -2)
        )
        keep = pair
    else:
        evecs, rel_evals, fin_mat = basis
        keep = pair | eye_2d.to(torch.bool)

    fin_in = fin_mat & torch.where(
        act_any, torch.isfinite(shift) & torch.isfinite(kt) & (kt > 0.0), True
    )
    s_mat = torch.where(
        fin_in[..., None, None], torch.where(keep, matrix, 0.0), 0.0
    )
    s_sh = torch.where(fin_in & act_any, shift, 0.0)
    s_kt = torch.where(fin_in & act_any, kt, 1.0)

    # Detect genuinely overflowing diagonal subtraction; large cancelling
    # energies (e.g. 1e300 - 1e300) remain valid.
    diag, sh_d = s_mat.diagonal(dim1=-2, dim2=-1), s_sh.unsqueeze(-1)
    opp = ((diag < 0.0) & (sh_d > 0.0)) | ((diag > 0.0) & (sh_d < 0.0))
    ovf = (
        active & opp & (diag.abs() > torch.finfo(matrix.dtype).max - sh_d.abs())
    ).any(-1)
    ok = fin_in & ~ovf
    s_mat = torch.where(ok[..., None, None], s_mat, 0.0)
    s_sh = torch.where(ok, s_sh, 0.0)
    s_kt = torch.where(ok, s_kt, 1.0)

    diff = s_mat - s_sh[..., None, None] * eye
    raw_x = diff / s_kt[..., None, None]
    if basis is None:
        raw_x = torch.where(pair, raw_x, 0.0)
        ok = ok & torch.where(pair, torch.isfinite(raw_x), True).all(
            dim=(-1, -2)
        )
    else:
        raw_evals = (
            rel_evals - stop_gradient(s_sh).unsqueeze(-1)
        ) / stop_gradient(s_kt).unsqueeze(-1)
        ok = (
            ok
            & torch.isfinite(raw_x).all(dim=(-1, -2))
            & torch.isfinite(raw_evals).all(dim=-1)
        )

    x_sym = _sym(torch.where(ok[..., None, None], raw_x, 0.0))
    if basis is None:
        evals, evecs = torch.linalg.eigh(stop_gradient(x_sym))
    else:
        evals = torch.where(ok.unsqueeze(-1), raw_evals, 0.0)

    d = torch.where(pair, _MatrixFermiDK.apply(x_sym, evecs, evals), 0.0)
    return torch.where(ok[..., None, None], d, float("nan"))


def _spectral_basis(spectral: Tensor) -> tuple[Tensor, Tensor]:
    """Compute a guarded primal eigendecomposition ``(evecs, evals)``."""
    s_p = stop_gradient(_sym(spectral))
    fin = torch.isfinite(s_p).all(dim=(-1, -2))
    eye = torch.eye(
        s_p.shape[-1], dtype=s_p.dtype, device=s_p.device
    ).expand_as(s_p)
    evals, evecs = torch.linalg.eigh(
        torch.where(fin[..., None, None], s_p, eye)
    )
    return evecs, torch.where(fin.unsqueeze(-1), evals, float("nan"))


def _gap_electron_response_and_mu(
    matrix: Tensor,
    spectral: Tensor,
    active: Tensor,
    below: Tensor,
    gap: Tensor,
    kt: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute gapped-channel electron-count density response and chemical potential."""
    n, act_cnt = matrix.shape[-1], active.sum(-1)
    rank = torch.where(
        gap, below.sum(-1).to(torch.long), torch.zeros_like(act_cnt)
    )
    evecs, ev = _spectral_basis(spectral)
    occ = torch.where(
        gap[..., None, None],
        _projector(matrix, spectral, active, rank, basis=(evecs, ev)),
        0.0,
    )
    act_p = torch.diag_embed(active.to(matrix.dtype))
    virt = act_p - occ
    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device).expand(
        matrix.shape
    )
    pad = eye - act_p

    homo = ev.gather(-1, (rank - 1).clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    lumo = ev.gather(-1, rank.clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    sc = (ev.abs().amax(-1) + homo.abs() + lumo.abs() + 1.0)[..., None, None]

    v_arg = (
        -(
            virt @ (spectral - lumo[..., None, None] * eye) @ virt
            + sc * (occ + pad)
        )
        / kt
    )
    o_arg = (
        -(
            occ @ (homo[..., None, None] * eye - spectral) @ occ
            + sc * (virt + pad)
        )
        / kt
    )
    v_tail = torch.matrix_exp(v_arg) @ virt
    o_tail = torch.matrix_exp(o_arg) @ occ
    tiny = torch.finfo(matrix.dtype).tiny
    o_sum = o_tail.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(tiny)
    v_sum = v_tail.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(tiny)
    vp, op = v_tail / v_sum[..., None, None], o_tail / o_sum[..., None, None]
    both = (rank > 0) & (rank < act_cnt)
    resp = torch.where(
        gap[..., None, None],
        torch.where(both[..., None, None], 0.5 * (vp + op), vp + op),
        0.0,
    )
    mu_o, mu_v = homo + kt * torch.log(o_sum), lumo - kt * torch.log(v_sum)
    mu_g = torch.where(
        both, 0.5 * (mu_o + mu_v), torch.where(rank > 0, mu_o, mu_v)
    )
    return resp, torch.where(gap, mu_g, 0.0)


def _trace_logcosh(matrix: Tensor) -> Tensor:
    """Evaluate ``Tr(log(cosh(matrix / 2)))`` stably from eigenvalues."""
    mag = torch.linalg.eigvalsh(matrix).abs()
    return (0.5 * mag + torch.log1p(torch.exp(-mag)) - _LN2).sum(-1)


class _FermiFreeEnergySetup(NamedTuple):
    """Shared matrix-Fermi state for density and free-energy evaluation."""

    h: Tensor
    spectral: Tensor
    active: Tensor
    li: Tensor | None
    safe_kt: Tensor
    ref: Tensor
    offset: Tensor
    shift: Tensor
    target: Tensor
    empty: Tensor
    full: Tensor
    too_many: Tensor
    gap_mask: Tensor
    below: Tensor
    x: Tensor
    occupation: Tensor


def _fermi_free_energy_setup(
    hamiltonian: Tensor,
    nel: Tensor,
    kt: Tensor,
    state: _FermiCoreState,
    l_inv: Tensor | None,
    mask: Tensor | None,
    diff_steps: int,
) -> _FermiFreeEnergySetup:
    """Run differentiable chemical-potential Newton steps and return matrix-Fermi state."""
    h = hamiltonian.to(torch.float64)
    li = None if l_inv is None else l_inv.to(torch.float64)
    smask = mask
    if smask is None:
        smask = state.orbital_mask
        if smask is not None and smask.ndim == h.ndim:
            smask = smask.select(-2, 0)

    h_b, spec_b, act_b = _prepare_matrix(h, li, smask)

    h = h_b.unsqueeze(-3).expand(*nel.shape, *h_b.shape[-2:])
    spec = spec_b.unsqueeze(-3).expand_as(h)
    act = act_b.unsqueeze(-2).expand(*nel.shape, act_b.shape[-1])
    pair = act.unsqueeze(-1) & act.unsqueeze(-2)
    if li is not None:
        li = torch.where(pair, li.unsqueeze(-3).expand_as(h), 0.0)

    dev = h.device
    kt64 = kt.to(device=dev, dtype=torch.float64)
    s_kt = torch.where(state.kt_positive.to(dev), kt64, torch.ones_like(kt64))
    ref = state.chemical_potential_ref.to(
        device=dev, dtype=torch.float64
    ).squeeze(-1)
    off = state.chemical_potential_offset.to(
        device=dev, dtype=torch.float64
    ).squeeze(-1)
    eye = torch.eye(h.shape[-1], dtype=torch.float64, device=dev)
    rel = spec - (ref + off)[..., None, None] * eye
    tgt = nel.to(device=dev, dtype=torch.float64)
    emp, ful, tm = (
        state.empty.to(dev),
        state.full.to(dev),
        state.too_many.to(dev),
    )
    gmask = state.gap.to(device=dev, dtype=torch.bool)
    below = state.below.to(device=dev, dtype=torch.bool)

    dmask = state.active.to(dev) & ~gmask & ~emp & ~ful & ~tm
    shift = torch.zeros_like(tgt)
    s_flr = (
        4.0
        * act.sum(-1).clamp_min(1).to(torch.float64)
        * torch.finfo(torch.float64).eps
        / s_kt
    )
    s_bnd = _MAX_DIFF_STEP_KT * s_kt

    # Newton polish on chemical potential mu: d(Tr D)/d(mu) = Tr(D - D^2) / kT.
    basis = _precompute_fermi_basis(rel, act)
    for step in range(diff_steps):
        d = _matrix_fermi(rel, shift, s_kt, act, basis=basis)
        dd = d.diagonal(dim1=-2, dim2=-1)
        cnt, slp = dd.sum(-1), (dd - (d * d).sum(-1)).sum(-1) / s_kt
        nf = ~torch.isfinite(cnt) | ~torch.isfinite(slp)
        s_ok = slp > s_flr
        if step == 0:
            gmask = gmask | (dmask & ~nf & ~s_ok)
            dmask = dmask & ~gmask

        rc = (tgt - cnt) / torch.where(s_ok, slp, 1.0)
        corr = torch.where(
            nf, float("nan"), torch.where(s_ok & (rc.abs() <= s_bnd), rc, 0.0)
        )
        shift = shift + torch.where(dmask, corr, 0.0)

    occ = _matrix_fermi(rel, shift, s_kt, act, basis=basis)
    x = torch.where(pair, (rel - shift[..., None, None] * eye) / s_kt, 0.0)
    return _FermiFreeEnergySetup(
        h,
        spec,
        act,
        li,
        s_kt,
        ref,
        off,
        shift,
        tgt,
        emp,
        ful,
        tm,
        gmask,
        below,
        x,
        occ,
    )


def _fermi_density_from_setup(
    s: _FermiFreeEnergySetup,
    nel: Tensor,
    out_dtype: torch.dtype,
    gap_resp: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Assemble the AO density matrix from a prepared ``_FermiFreeEnergySetup``."""
    eye_ch = torch.eye(
        s.h.shape[-1], dtype=s.h.dtype, device=s.h.device
    ) * s.active.unsqueeze(-1).to(s.h.dtype)
    d = torch.where(
        s.full[..., None, None],
        eye_ch,
        torch.where((s.empty | s.too_many)[..., None, None], 0.0, s.occupation),
    )
    if tracks_derivatives(nel):
        cd = s.target - s.target.detach()
        resp = (
            _gap_electron_response_and_mu(
                s.h, s.spectral, s.active, s.below, s.gap_mask, s.safe_kt
            )[0]
            if gap_resp is None
            else gap_resp[0]
        )
        d = d + cd[..., None, None] * resp

    if s.li is not None:
        d = s.li.mT @ d @ s.li

    return (
        torch.where(s.active.unsqueeze(-1) & s.active.unsqueeze(-2), d, 0.0)
        .sum(-3)
        .to(out_dtype)
    )


def _fermi_free_energy_from_setup(
    s: _FermiFreeEnergySetup,
    state: _FermiCoreState,
    nel: Tensor,
    out_dtype: torch.dtype,
    gap_resp: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Assemble the electronic free-energy trace from a prepared ``_FermiFreeEnergySetup``."""
    # Binary entropy: Tr[X (1 - 2f)] / 2 - Tr ln cosh(X/2) - ln(2) n. The
    # gradient of Tr ln cosh(X/2) is tanh(X/2)/2 = 1/2 - f(X), so all its
    # derivatives follow from those of the differentiable occupation.
    ident = torch.diag_embed(s.active.to(torch.float64))
    ht = _sym(0.5 * ident - s.occupation)
    act_n = s.active.sum(-1).to(torch.float64)
    ent = (
        (s.x * ht.mT).sum((-2, -1))
        - attach_gradient(_trace_logcosh, s.x, ht)
        - _LN2 * act_n
    )
    q = s.safe_kt * ent
    sb = s.x.abs().sum(-1).masked_fill(~s.active, 0.0).amax(-1)
    q = torch.where(s.gap_mask & (sb > 1.0e4), 0.0, q)
    if tracks_derivatives(nel):
        # Retain linear electron-count response weighted by (mu - epsilon)
        # across wide gaps where thermal tails fall below machine precision.
        cd = s.target - s.target.detach()
        gr, mu_g = (
            _gap_electron_response_and_mu(
                s.h, s.spectral, s.active, s.below, s.gap_mask, s.safe_kt
            )
            if gap_resp is None
            else gap_resp
        )
        mu = (
            s.ref
            + s.offset
            + s.shift
            + torch.where(s.gap_mask, mu_g - mu_g.detach(), 0.0)
        )
        gterm = (
            ((mu[..., None, None] * ident - s.spectral) / s.safe_kt) * gr.mT
        ).sum((-2, -1))
        q = q + (s.safe_kt * cd) * gterm

    st, dev = state.result.status, s.x.device
    vch = (
        st.converged.to(dev)
        & st.electron_count_ok.to(dev)
        & ~st.invalid_temperature.to(dev)
        & ~st.too_many_electrons.to(dev)
    )
    eps = torch.finfo(out_dtype).eps
    fval = s.safe_kt * eps * math.log(eps) * act_n
    q = torch.where(~vch | s.too_many, 0.0, q)
    q = torch.where(vch & (s.empty | s.full), fval, q)
    vgap = s.gap_mask & vch & ~s.empty & ~s.full & ~s.too_many
    q = torch.where(vgap, q - q.detach() + fval, q)
    q = torch.where(
        ~torch.isfinite(s.occupation).all(dim=(-1, -2)), float("nan"), q
    )
    return q.sum(-1).to(out_dtype)


def _channels_equal_raw(x: Tensor | None, dim: int = -1) -> bool:
    """Return ``True`` on CPU/device when unwrapped 2-channel ``x`` is symmetric."""
    if x is None:
        return True

    raw = unwrap_functorch_tensor(x, allow_vmap=True)
    if raw is None or raw.shape[dim] != 2:
        return False

    with disable_functorch():
        if raw.stride(dim) == 0:
            return True

        return bool(torch.equal(raw.select(dim, 0), raw.select(dim, 1)))


def _can_collapse_spin_channels(
    nel: Tensor, state: _FermiCoreState | None = None
) -> bool:
    """Return whether 2-channel spin evaluation reduces identically to 1 channel."""
    # For restricted closed-shell singlets (``n_alpha == n_beta`` and ``nel`` not
    # carrying independent spin-channel AD tangents), both spin channels share the
    # exact same spinless AO Fock matrix ``H`` and chemical potential. Evaluating
    # ``_matrix_fermi`` / ``_trace_logcosh`` / ``_projector`` on channel 0 alone and
    # multiplying the channel sum by ``2.0`` is bit-for-bit identical in IEEE-754
    # (pure exponent +1) across primal and arbitrary-order VPT2 derivatives, cutting
    # matrix-Fermi and projector work in half.
    if nel.ndim < 1 or nel.shape[-1] != 2 or tracks_derivatives(nel):
        return False

    if not _channels_equal_raw(nel, dim=-1):
        return False

    if state is None:
        return True

    st = state.result.status
    omask = state.orbital_mask
    omask_ok = (
        True
        if omask is None or omask.ndim < 2 or omask.shape[-2] != 2
        else _channels_equal_raw(omask, dim=-2)
    )
    return (
        omask_ok
        and _channels_equal_raw(state.chemical_potential_ref, dim=-2)
        and _channels_equal_raw(state.chemical_potential_offset, dim=-2)
        and _channels_equal_raw(state.below, dim=-2)
        and _channels_equal_raw(state.gap, dim=-1)
        and _channels_equal_raw(state.active, dim=-1)
        and _channels_equal_raw(state.full, dim=-1)
        and _channels_equal_raw(state.empty, dim=-1)
        and _channels_equal_raw(state.too_many, dim=-1)
        and _channels_equal_raw(st.converged, dim=-1)
        and _channels_equal_raw(st.electron_count_ok, dim=-1)
        and _channels_equal_raw(st.too_many_electrons, dim=-1)
    )


def _slice_state_channel0(state: _FermiCoreState) -> _FermiCoreState:
    """Slice ``_FermiCoreState`` to its first spin channel."""
    st = state.result.status
    st0 = st.replace(
        converged=st.converged[..., :1],
        residual=st.residual[..., :1],
        too_many_electrons=st.too_many_electrons[..., :1],
        electron_count_ok=st.electron_count_ok[..., :1],
    )
    res0 = state.result.replace(
        occupation=state.result.occupation[..., :1, :], status=st0
    )
    omask = state.orbital_mask
    if omask is not None and omask.ndim >= 2 and omask.shape[-2] == 2:
        omask = omask[..., :1, :]

    return state.replace(
        result=res0,
        chemical_potential_ref=state.chemical_potential_ref[..., :1, :],
        chemical_potential_offset=state.chemical_potential_offset[..., :1, :],
        gap=state.gap[..., :1],
        below=state.below[..., :1, :],
        active=state.active[..., :1],
        full=state.full[..., :1],
        empty=state.empty[..., :1],
        too_many=state.too_many[..., :1],
        orbital_mask=omask,
    )


def fermi_density_and_free_energy(
    hamiltonian: Tensor,
    nel: Tensor,
    kt: Tensor,
    state: _FermiCoreState,
    *,
    l_inv: Tensor | None = None,
    mask: Tensor | None = None,
    diff_steps: int = 2,
) -> tuple[Tensor, Tensor]:
    """Compute smooth Fermi AO density and free-energy trace from one shared setup.

    Parameters
    ----------
    hamiltonian : Tensor
        Symmetric AO Fock/Hamiltonian matrix (shape: ``(..., nao, nao)``).
    nel : Tensor
        Spin-channel electron counts (shape: ``(..., nspin)``).
    kt : Tensor
        Electronic thermal energy :math:`k_B T` in Hartree.
    state : _FermiCoreState
        Primal Fermi filling state from ``filling._get_fermi_occupation_core_state``.
    l_inv : Tensor | None, optional
        Orthogonalization factor :math:`L^{-1}` (or :math:`S^{-1/2}`).
    mask : Tensor | None, optional
        Boolean active-orbital mask (shape: ``(..., nao)``).
    diff_steps : int, optional
        Number of differentiable chemical-potential Newton steps. Defaults to ``2``.

    Returns
    -------
    tuple[Tensor, Tensor]
        AO density matrix (shape: ``(..., nao, nao)``) and electronic
        entropic free-energy contribution ``-T S``.
    """
    collapse = _can_collapse_spin_channels(nel, state)
    nel_eff = nel[..., :1] if collapse else nel
    state_eff = _slice_state_channel0(state) if collapse else state
    s = _fermi_free_energy_setup(
        hamiltonian, nel_eff, kt, state_eff, l_inv, mask, diff_steps
    )
    gap_resp = (
        _gap_electron_response_and_mu(
            s.h, s.spectral, s.active, s.below, s.gap_mask, s.safe_kt
        )
        if tracks_derivatives(nel_eff)
        else None
    )
    dt = hamiltonian.dtype
    d = _fermi_density_from_setup(s, nel_eff, dt, gap_resp)
    fe = _fermi_free_energy_from_setup(s, state_eff, nel_eff, dt, gap_resp)
    return (2.0 * d, 2.0 * fe) if collapse else (d, fe)


def fermi_density_matrix(
    hamiltonian: Tensor,
    nel: Tensor,
    kt: Tensor,
    state: _FermiCoreState,
    *,
    l_inv: Tensor | None = None,
    mask: Tensor | None = None,
    diff_steps: int = 2,
) -> Tensor:
    """Build a gauge-invariant Fermi density matrix from shared primal state.

    Parameters
    ----------
    hamiltonian : Tensor
        Symmetric AO Fock/Hamiltonian matrix (shape: ``(..., nao, nao)``).
    nel : Tensor
        Spin-channel electron counts (shape: ``(..., nspin)``).
    kt : Tensor
        Electronic thermal energy :math:`k_B T` in Hartree.
    state : _FermiCoreState
        Primal Fermi filling state from ``filling._get_fermi_occupation_core_state``.
    l_inv : Tensor | None, optional
        Orthogonalization factor :math:`L^{-1}` (or :math:`S^{-1/2}`).
    mask : Tensor | None, optional
        Boolean active-orbital mask (shape: ``(..., nao)``).
    diff_steps : int, optional
        Number of differentiable chemical-potential Newton steps. Defaults to ``2``.

    Returns
    -------
    Tensor
        AO density matrix (shape: ``(..., nao, nao)``) in ``hamiltonian.dtype``.
    """
    collapse = _can_collapse_spin_channels(nel, state)
    nel_eff = nel[..., :1] if collapse else nel
    state_eff = _slice_state_channel0(state) if collapse else state
    s = _fermi_free_energy_setup(
        hamiltonian, nel_eff, kt, state_eff, l_inv, mask, diff_steps
    )
    d = _fermi_density_from_setup(s, nel_eff, hamiltonian.dtype)
    return 2.0 * d if collapse else d


class _MatrixSign(torch.autograd.Function):
    r"""Exact :math:`S = \operatorname{sign}(A)` via ``eigh`` and Sylvester AD.

    For nonsingular symmetric :math:`A` with :math:`S^2 = I` and
    :math:`Y = \frac{1}{2}(A S + S A) = |A| \succ 0`, differentiating
    :math:`S A = |A|` and :math:`S^2 = I` gives the Sylvester tangent equation
    and its adjoint:

    .. math::

        Y\,\mathrm{d}S + \mathrm{d}S\,Y = \mathrm{d}A - S\,\mathrm{d}A\,S,
        \qquad
        Y W + W Y = \bar{S},
        \quad
        \bar{A} = W - S W S.

    Optional precomputed ``(evecs, evals)`` avoid redundant ``eigh`` calls when
    an eigenbasis of ``A`` is already available.
    """

    @staticmethod
    def forward(
        a: Tensor,
        evecs: Tensor | None = None,
        evals: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        a_sym = _sym(a)
        fin = torch.isfinite(a_sym).all(dim=(-1, -2))
        if evecs is None or evals is None:
            eye = torch.eye(
                a_sym.shape[-1], dtype=a_sym.dtype, device=a_sym.device
            ).expand_as(a_sym)
            evals, evecs = torch.linalg.eigh(
                torch.where(fin[..., None, None], a_sym, eye)
            )
        else:
            fin = fin & torch.isfinite(evals).all(dim=-1)

            # Return a view when evecs is an input saved by setup_context.
            evecs = evecs.view_as(evecs)

        abs_evals = evals.abs()
        singular = fin & (abs_evals == 0.0).any(dim=-1)
        if (
            not is_compiling()
            and singular.device.type == "cpu"
            and bool(singular.any())
        ):
            raise torch.linalg.LinAlgError(
                "Matrix sign is singular at an exact zero eigenvalue."
            )

        valid = fin & ~singular
        signs = torch.where(evals >= 0.0, 1.0, -1.0)
        s = _sym((evecs * signs.unsqueeze(-2)) @ evecs.mT)
        return (
            torch.where(valid[..., None, None], s, float("nan")),
            evecs,
            abs_evals.clamp_min(torch.finfo(a_sym.dtype).tiny),
        )

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        ctx.n_inputs = len(inputs)
        s, evecs, abs_evals = output
        ctx.mark_non_differentiable(evecs, abs_evals)
        ctx.save_for_backward(inputs[0], s, evecs, abs_evals)
        ctx.save_for_forward(inputs[0], s, evecs, abs_evals)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        da: Tensor | None,
        _du: Tensor | None = None,
        _dl: Tensor | None = None,
    ) -> tuple[Tensor, None, None]:
        del _du, _dl
        a, s, evecs, abs_evals = ctx.saved_for_forward
        if da is None:
            return torch.zeros_like(s), None, None

        a_sym, da_sym = _sym(a), _sym(da)

        # |A| dS + dS |A| = dA - S dA S with Y = sym(A S) = |A|
        y = _sym(a_sym @ s)
        rhs = da_sym - s @ da_sym @ s
        ds = _SylvesterSolve.apply(y, rhs, evecs, abs_evals)
        return ds, None, None

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, gs: Tensor | None, _du: Tensor | None, _dl: Tensor | None
    ) -> Any:
        del _du, _dl
        n_extra = ctx.n_inputs - 1
        if gs is None:
            return None if n_extra == 0 else (None,) * ctx.n_inputs

        a, s, evecs, abs_evals = ctx.saved_tensors
        y = _sym(_sym(a) @ s)
        w = _SylvesterSolve.apply(y, _sym(gs), evecs, abs_evals)
        ga = _sym(w - s @ w @ s)
        return ga if n_extra == 0 else (ga,) + (None,) * n_extra

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        *args: Tensor | None,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[int, int, int]]:
        return _vmap_apply(
            _MatrixSign, info, in_dims, *args, out_dims=(0, 0, 0)
        )


def _projector(
    matrix: Tensor,
    spectral: Tensor,
    active: Tensor,
    rank: Tensor,
    *,
    basis: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Evaluate a fixed-rank projector via ``_MatrixSign`` and Sylvester AD."""
    n, act_cnt = matrix.shape[-1], active.sum(-1)
    if basis is None:
        evecs, ev = _spectral_basis(spectral)
    else:
        evecs, ev = basis

    e_lo = ev.gather(-1, (rank - 1).clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    e_hi = ev.gather(-1, rank.clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    e0 = ev[..., 0]
    e1 = ev.gather(-1, (act_cnt - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    tiny = torch.finfo(matrix.dtype).tiny
    span = (e1 - e0).abs().clamp_min(tiny)
    e_lo = torch.where(
        rank == 0, e0 - span, torch.where(rank == act_cnt, e1, e_lo)
    )
    e_hi = torch.where(
        rank == 0, e0, torch.where(rank == act_cnt, e1 + span, e_hi)
    )
    mu = stop_gradient(0.5 * (e_lo + e_hi))

    eig_act = torch.arange(n, device=matrix.device) < act_cnt.unsqueeze(-1)
    scale = torch.maximum(
        (ev - mu.unsqueeze(-1)).abs().masked_fill(~eig_act, 0.0).amax(-1),
        0.5 * span,
    ).clamp_min(tiny)
    h = matrix + torch.diag_embed(
        torch.where(active, 0.0, (mu + 2.0 * scale).unsqueeze(-1))
    )
    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device).expand(h.shape)
    zrk, frk = rank == 0, rank == act_cnt
    bnd, gap = zrk | frk, (e_hi - e_lo).abs()
    zero_gap = (~bnd) & (gap == 0.0)
    x = (h - mu[..., None, None] * eye) / scale[..., None, None]
    x = torch.where(zero_gap[..., None, None], 0.0, x)
    x = torch.where(
        zrk[..., None, None], eye, torch.where(frk[..., None, None], -eye, x)
    )

    # Reuse evecs of spectral directly: active eigenvalues map to (ev - mu)/scale,
    # inactive padding maps to +2, and boundary ranks map to +/-1.
    x_evals = torch.where(
        eig_act, (ev - mu.unsqueeze(-1)) / scale.unsqueeze(-1), 2.0
    )
    x_evals = torch.where(zero_gap.unsqueeze(-1), 0.0, x_evals)
    x_evals = torch.where(
        zrk.unsqueeze(-1), 1.0, torch.where(frk.unsqueeze(-1), -1.0, x_evals)
    )
    sign = _MatrixSign.apply(x, evecs, x_evals)[0]
    return torch.where(
        active.unsqueeze(-1) & active.unsqueeze(-2), 0.5 * (eye - sign), 0.0
    )


def aufbau_density_matrix(
    hamiltonian: Tensor,
    nel: Tensor,
    *,
    l_inv: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Build a spin-channel Aufbau density without eigenvector derivatives.

    Parameters
    ----------
    hamiltonian : Tensor
        Symmetric AO Fock/Hamiltonian matrix (shape: ``(..., nao, nao)``).
    nel : Tensor
        Spin-channel electron counts (shape: ``(..., nspin)``).
    l_inv : Tensor | None, optional
        Orthogonalization factor :math:`L^{-1}` (or :math:`S^{-1/2}`).
    mask : Tensor | None, optional
        Boolean active-orbital mask (shape: ``(..., nao)``).

    Returns
    -------
    Tensor
        AO density matrix (shape: ``(..., nao, nao)``) in ``hamiltonian.dtype``.
    """
    collapse = _can_collapse_spin_channels(nel)
    nel_eff = nel[..., :1] if collapse else nel
    h = hamiltonian.to(torch.float64)
    li = None if l_inv is None else l_inv.to(torch.float64)
    h_b, spec_b, act_b = _prepare_matrix(h, li, mask)
    u_b, ev_b = _spectral_basis(spec_b)

    h = h_b.unsqueeze(-3).expand(*nel_eff.shape, *h_b.shape[-2:])
    spec = spec_b.unsqueeze(-3).expand_as(h)
    act = act_b.unsqueeze(-2).expand(*nel_eff.shape, act_b.shape[-1])
    basis = (
        u_b.unsqueeze(-3).expand_as(h),
        ev_b.unsqueeze(-2).expand(*nel_eff.shape, ev_b.shape[-1]),
    )
    pair = act.unsqueeze(-1) & act.unsqueeze(-2)
    if li is not None:
        li = torch.where(pair, li.unsqueeze(-3).expand_as(h), 0.0)

    act_cnt = act.sum(-1)
    cnt = act_cnt.to(h.dtype)
    el = nel_eff.to(dtype=h.dtype, device=h.device)
    eff = torch.where(el < 0.0, 0.0, torch.where(el >= cnt, cnt, el))
    rk = torch.minimum(eff.detach().floor().to(torch.long), act_cnt)
    occ = _projector(h, spec, act, rk, basis=basis)
    frt = _projector(h, spec, act, torch.minimum(rk + 1, act_cnt), basis=basis)
    d = occ + (eff - rk.to(h.dtype))[..., None, None] * (frt - occ)
    if li is not None:
        d = li.mT @ d @ li

    out = torch.where(pair, d, 0.0).sum(-3).to(hamiltonian.dtype)
    return 2.0 * out if collapse else out
