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
Implementation: Overlap and Multipoles (PyTorch)
================================================

Overlap, dipole and quadrupole integrals built from the interchangeable
``compute_1d`` kernels (see
:mod:`dxtb._src.integral.driver.pytorch.impls.kernels`). The overlap is the
zeroth moment of the same pipeline.

The pipeline groups all shell pairs into at most six canonical ``lb >= lk``
angular-momentum buckets, evaluates every shell pair once in a single fused
pass, and mirrors it into the other triangle about a common origin before
shifting internal xTB moments to the ket atom.

Two entry points share this pipeline:

- :func:`build_overlap`, :func:`build_dipole`, and :func:`build_quadrupole`
  return single matrices about the Cartesian origin (the standalone
  integral wrappers, matching libcint's ``r0`` operators).
- :func:`evaluate_moments` returns the ket-centered moments the xTB
  Hamiltonian needs, all from one pass (the calculator route).

Every shell-pair block depends on the positions only through the pair's
displacement vector. Under multi-tangent forward-mode transforms such as
``torch.func.jacfwd``, :class:`_PairLocal` exploits this to differentiate
each block with respect to 3 coordinates instead of all :math:`3N`.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
from tad_mctc.autograd import nested_jvp
from tad_mctc.tools.compile import is_compiling
from tad_mctc.typing import Callable, Tensor

from dxtb._src.constants import labels
from dxtb._src.utils.tensors import (
    has_batched_jvp,
    has_functorch_interpreter,
    inputs_are_functorch_wrapped,
    inputs_track_derivatives,
    is_batched,
    tracks_derivatives,
)

from .impls.kernels import get_kernel
from .impls.pairs import AngularGroupPlan
from .impls.pipeline import (
    DIPOLE_COMPONENTS,
    OVERLAP_COMPONENTS,
    QUADRUPOLE_COMPONENTS,
    QUADRUPOLE_LOWER_COMPONENTS,
    Kernel1D,
)
from .setup import GroupPrimitives, PytorchIntegralSetup

__all__ = [
    "build_overlap",
    "build_dipole",
    "build_quadrupole",
    "evaluate_moments",
]

# Cartesian axes (a, b) of the six lower-triangle quadrupole components
# (x = 0, y = 1, z = 2), in the order of QUADRUPOLE_LOWER_COMPONENTS.
#              xx yx yy zx zy zz
_AXIS_A = [0, 1, 1, 2, 2, 2]
_AXIS_B = [0, 0, 1, 0, 1, 2]

_OVERLAP_DIPOLE_COMPONENTS = OVERLAP_COMPONENTS + DIPOLE_COMPONENTS
_ALL_10_COMPONENTS = (
    OVERLAP_COMPONENTS + DIPOLE_COMPONENTS + QUADRUPOLE_LOWER_COMPONENTS
)


def _component_axes(
    components: tuple[tuple[int, int, int], ...], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Index tensors ``(ex_idx, ey_idx, ez_idx)`` of the per-axis multipole
    orders of ``components``, each of shape ``(ncomp,)``.
    """
    ex, ey, ez = zip(*components)
    return (
        torch.tensor(ex, dtype=torch.long, device=device),
        torch.tensor(ey, dtype=torch.long, device=device),
        torch.tensor(ez, dtype=torch.long, device=device),
    )


def _contract_group_blocks(
    vec: Tensor,
    grp: AngularGroupPlan,
    pg: GroupPrimitives,
    kernel: Kernel1D,
    emax: int,
    comp_axes: tuple[Tensor, Tensor, Tensor],
    *,
    pos_a: Tensor | None = None,
) -> Tensor:
    r"""
    Evaluate 1D Cartesian integrals, contract primitive pairs, and transform
    one canonical ``lb >= lk`` angular group to real spherical harmonics.

    For each shell pair with displacement
    :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b` and primitive
    exponents :math:`(\alpha_i, \alpha_j)`, the Gaussian product center
    :math:`\mathbf{P}` satisfies

    .. math::

        \mathbf{P} - \mathbf{R}_b
        = \frac{\alpha_j}{\alpha_i + \alpha_j} \mathbf{r}_{bk} ,
        \qquad
        \mathbf{P} - \mathbf{R}_k
        = -\frac{\alpha_i}{\alpha_i + \alpha_j} \mathbf{r}_{bk} .

    When ``pos_a`` is ``None``, moments are evaluated about the ket atom
    (:math:`\mathbf{C} = \mathbf{R}_k`, so
    :math:`\mathbf{P} - \mathbf{C} = \mathbf{P} - \mathbf{R}_k`); otherwise
    they are evaluated about the common Cartesian origin
    (:math:`\mathbf{P} - \mathbf{O} = (\mathbf{P} - \mathbf{R}_b) + \mathbf{R}_b`).

    Parameters
    ----------
    vec : Tensor
        Pair displacement vectors :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b`,
        shape ``(npairs, 3)``.
    grp : AngularGroupPlan
        Canonical angular-momentum group plan.
    pg : GroupPrimitives
        Precomputed primitive-pair exponents and Gaussian prefactors.
    kernel : Kernel1D
        1D Cartesian multipole recurrence kernel.
    emax : int
        Maximum per-axis multipole order (``0``, ``1``, or ``2``).
    comp_axes : tuple[Tensor, Tensor, Tensor]
        Index tensors ``(ex_idx, ey_idx, ez_idx)`` selecting the requested
        Cartesian multipole components.
    pos_a : Tensor | None, optional
        Bra atom coordinates :math:`\mathbf{R}_b` of shape ``(npairs, 3)`` for
        common-origin moments, or ``None`` for ket-centered moments.

    Returns
    -------
    Tensor
        Unweighted spherical multipole blocks of shape
        ``(npairs, ncomp, 2*lb + 1, 2*lk + 1)``.
    """
    dt = vec.dtype

    # Squared pair distance R^2 and primitive Gaussian overlap prefactor
    r2 = (vec * vec).sum(-1)
    sij = torch.exp(-pg.mu * r2[:, None, None]) * pg.pref

    if emax == 0 and grp.lb == 0 and grp.lk == 0:
        return sij.sum((-2, -1))[:, None, None, None]

    # Product-center displacements P - R_b and P - R_k (pg.ai_oij carries the minus sign)
    v4 = vec[:, :, None, None]
    rpi = v4 * pg.aj_oij
    rpj = v4 * pg.ai_oij

    # Origin displacement P - C: ket-centered (P - R_k) or common-origin (P - O)
    rpc = (
        None
        if emax == 0
        else (rpj if pos_a is None else rpi + pos_a[:, :, None, None])
    )
    e0 = kernel(grp.lb, grp.lk, emax, pg.xij, rpi, rpj, rpc=rpc)
    by_ax = e0.unbind(-3)
    tx = by_ax[0][grp.ix, grp.jx]
    ty = by_ax[1][grp.iy, grp.jy]
    tz = by_ax[2][grp.iz, grp.jz]

    # Assemble 3D Cartesian products, contract primitives, and transform to spherical harmonics
    ex_idx, ey_idx, ez_idx = comp_axes
    prods = (tx[:, :, ex_idx] * ty[:, :, ey_idx] * tz[:, :, ez_idx]).movedim(
        2, 0
    )
    sph = (prods * sij).sum((-2, -1)).permute(3, 0, 1, 2)
    if grp.itrafo is not None:
        sph = grp.itrafo.to(dtype=dt) @ sph

    if grp.jtrafo_t is not None:
        sph = sph @ grp.jtrafo_t.to(dtype=dt)

    return sph


def _evaluate_grouped_moments(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    components: tuple[tuple[int, int, int], ...],
) -> Tensor:
    """
    Build origin-centered moment matrices in one fused angular-group pass.

    About a common origin, every moment operator is a plain multiplication
    (:math:`x^{e_x} y^{e_y} z^{e_z}`), so each matrix is symmetric. Only the
    canonical ``lb >= lk`` blocks are evaluated and scattered into one
    triangle; adding the transpose fills in the other one. Same-shell blocks
    are complete on their own and carry weight ``0.5`` so that they are not
    counted twice.

    Parameters
    ----------
    setup : PytorchIntegralSetup
        Precomputed PyTorch integral setup.
    positions : Tensor
        Atomic Cartesian coordinates of shape ``(nat, 3)``.
    components : tuple[tuple[int, int, int], ...]
        Per-axis multipole orders ``(e_x, e_y, e_z)`` of the requested
        components. Duplicates (``xy`` and ``yx`` of the full quadrupole) are
        evaluated once.

    Returns
    -------
    Tensor
        Moment matrices of shape ``(ncomp, nao, nao)`` in the order of
        ``components``.
    """
    plan = setup.pair_plan
    kernel = get_kernel(setup.algorithm)
    unique = tuple(dict.fromkeys(components))
    nuniq = len(unique)
    emax = max(max(comp) for comp in unique)
    nao = plan.nao
    dt = positions.dtype
    comp_axes = _component_axes(unique, positions.device)

    all_idx: list[Tensor] = []
    all_val: list[Tensor] = []
    for grp, pg in zip(plan.groups, setup.groups):
        pos_a = positions.index_select(0, grp.atom_b)
        vec = positions.index_select(0, grp.atom_k) - pos_a
        blocks = _contract_group_blocks(
            vec, grp, pg, kernel, emax, comp_axes, pos_a=pos_a
        )

        # same-shell blocks are complete: halve them for the symmetrization
        blocks = blocks * grp.weight.to(dtype=dt)
        all_idx.append(grp.idx_flat)
        all_val.append(blocks.permute(1, 0, 2, 3).reshape(nuniq, -1))

    flat = positions.new_zeros((nuniq, nao * nao))
    if all_idx:
        # A single out-of-place scatter; every AO pair occurs at most once,
        # so no accumulation is needed and the backward is a gather.
        flat = flat.index_copy(1, torch.cat(all_idx), torch.cat(all_val, dim=1))

    # one triangle plus its transpose gives the symmetric matrix
    tri = flat.reshape(nuniq, nao, nao)
    raw = tri + tri.transpose(-1, -2)

    # expand the unique components back to the requested order
    if nuniq == len(components):
        return raw

    return raw[[unique.index(comp) for comp in components]]


def build_overlap(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """
    Build the normalized overlap matrix.

    Parameters
    ----------
    setup : PytorchIntegralSetup
        Precomputed PyTorch integral setup.
    positions : Tensor
        Atomic Cartesian coordinates of shape ``(nat, 3)``.

    Returns
    -------
    Tensor
        Overlap matrix of shape ``(nao, nao)``.
    """
    return _evaluate_grouped_moments(setup, positions, OVERLAP_COMPONENTS)[0]


def build_dipole(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """
    Build the dipole integrals about the Cartesian origin.

    Parameters
    ----------
    setup : PytorchIntegralSetup
        Precomputed PyTorch integral setup.
    positions : Tensor
        Atomic Cartesian coordinates of shape ``(nat, 3)``.

    Returns
    -------
    Tensor
        Dipole matrices of shape ``(3, nao, nao)`` (x, y, z).
    """
    return _evaluate_grouped_moments(setup, positions, DIPOLE_COMPONENTS)


def build_quadrupole(setup: PytorchIntegralSetup, positions: Tensor) -> Tensor:
    """
    Build the full Cartesian quadrupole integrals about the Cartesian origin.

    Parameters
    ----------
    setup : PytorchIntegralSetup
        Precomputed PyTorch integral setup.
    positions : Tensor
        Atomic Cartesian coordinates of shape ``(nat, 3)``.

    Returns
    -------
    Tensor
        Quadrupole matrices of shape ``(9, nao, nao)`` in the order of
        :data:`QUADRUPOLE_COMPONENTS` (xx, xy, xz, yx, ..., zz). The
        quadrupole is not traceless.
    """
    return _evaluate_grouped_moments(setup, positions, QUADRUPOLE_COMPONENTS)


def _safe_jvp(
    fn: Callable[..., Tensor],
    primals: tuple[Tensor, ...],
    tangents: tuple[Tensor, ...],
) -> tuple[Tensor, Tensor]:
    r"""
    Evaluate JVP of ``fn`` under both ``torch.func`` and eager forward AD.

    Inside a ``torch.func`` transform, this is ``torch.func.jvp``. Otherwise
    (eager ``torch.autograd.forward_ad``), the JVP is built from two VJPs:
    the pullback :math:`\mathbf{u} \mapsto \mathbf{J}^T \mathbf{u}` is linear
    in :math:`\mathbf{u}`, so its own VJP with cotangent :math:`\mathbf{t}`
    returns :math:`\mathbf{J} \mathbf{t}`. The zero cotangent only fixes the
    (irrelevant) point at which the linear pullback is differentiated.

    Parameters
    ----------
    fn : Callable[..., Tensor]
        Function to differentiate.
    primals : tuple[Tensor, ...]
        Inputs of ``fn``.
    tangents : tuple[Tensor, ...]
        Tangent of each input.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``fn(*primals)`` and its JVP with ``tangents``.
    """
    if has_functorch_interpreter():
        return torch.func.jvp(fn, primals, tangents)

    out, vjp_fn = torch.func.vjp(fn, *primals)
    zeros_out = torch.zeros_like(out)
    _, pull_t = torch.func.vjp(vjp_fn, zeros_out)
    (tangent_out,) = pull_t(tangents)
    return out, tangent_out


def _pair_jac(fn: Callable[[Tensor], Tensor], vec: Tensor) -> Tensor:
    r"""
    Compute the pair-local 3-axis Jacobian ``(*out.shape, 3)`` via 3 JVPs.

    The JVP along the unit vector of axis :math:`\alpha` (the same for all
    pairs) is the column :math:`\partial f / \partial r_\alpha` of each
    pair's Jacobian. ``vmap`` over the three unit vectors stacks these
    columns into the last dimension.
    """
    eye3 = torch.eye(3, dtype=vec.dtype, device=vec.device)

    def single_axis(basis: Tensor) -> Tensor:
        return _safe_jvp(fn, (vec,), (basis.expand_as(vec),))[1]

    return torch.func.vmap(single_axis, out_dims=-1)(eye3)


def _raw_vjp(
    vec: Tensor,
    grad_out: Tensor,
    fn: Callable[[Tensor], Tensor],
) -> Tensor:
    """Evaluate the vector-Jacobian product ``J_fn(vec)^T grad_out``."""
    _, vjp_fn = torch.func.vjp(fn, vec)
    (grad_vec,) = vjp_fn(grad_out)
    return grad_vec


class _PairLocal(torch.autograd.Function):
    r"""
    Pure-AD pair-local wrapper reducing batched JVPs from :math:`3N` to 3 axes.

    Every canonical shell-pair block :math:`f_p(\mathbf{r}_{bk})` depends only
    on its 3-component relative displacement
    :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b`. Under
    ``torch.func.jacfwd``, propagating :math:`3N` nuclear coordinate tangents
    through :math:`O(N^2)` shell pairs broadcasts every primitive intermediate
    over :math:`3N` lanes (:math:`O(N^3)` work and memory).

    Compressing the local Jacobian
    :math:`\mathbf{J}_p = \partial f_p / \partial \mathbf{r}_{bk}
    \in \mathbb{R}^{\dots \times 3}` via 3 basis JVPs (independent of
    :math:`N`) and contracting the batched tangents via

    .. math::

        \dot{f}_p = \mathbf{J}_p \dot{\mathbf{r}}_{bk}

    reduces batched forward-mode integral differentiation from :math:`O(N^3)`
    to :math:`O(N^2)` using 100% pure PyTorch AD.

    The Function only differentiates with respect to ``vec``. ``fn`` must
    therefore not close over tensors that track derivatives themselves (see
    :func:`_eval_pair_local`, which falls back to plain AD otherwise).
    """

    @staticmethod
    def forward(vec: Tensor, fn: Callable[[Tensor], Tensor]) -> Tensor:
        return fn(vec)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        vec, fn = inputs
        ctx.fn = fn
        ctx.save_for_backward(vec)
        ctx.save_for_forward(vec)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any, dvec: Tensor | None, _dfn: Any
    ) -> Tensor | None:
        del _dfn
        if dvec is None:
            return None

        (vec,) = ctx.saved_for_forward

        # A single tangent, or a nested derivative level on vec: a plain JVP
        # costs no more than building the local Jacobian.
        if not is_batched(dvec) or tracks_derivatives(vec):
            return _safe_jvp(ctx.fn, (vec,), (dvec,))[1]

        # Many tangents (jacfwd): build J_p once from 3 JVPs and contract
        # every tangent with it.
        j_vec = _pair_jac(ctx.fn, vec)  # (*lead, *out_local, 3)
        lead = vec.shape[:-1]
        m = math.prod(j_vec.shape[len(lead) : -1])

        # J_p @ dvec: (*lead, M, 3) @ (*lead, 3, 1) -> (*out.shape)
        return torch.matmul(
            j_vec.reshape(*lead, m, 3), dvec.unsqueeze(-1)
        ).reshape(j_vec.shape[:-1])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: Tensor | None
    ) -> tuple[Tensor | None, None]:
        if grad_out is None:
            return None, None

        # The VJP is itself a pair-local Function, so forward-over-reverse
        # derivatives (jacfwd(grad(...)), Hessians) get the same compression.
        (vec,) = ctx.saved_tensors
        return _PairLocalVJP.apply(vec, grad_out, ctx.fn), None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        vec: Tensor,
        fn: Callable[[Tensor], Tensor],
    ) -> tuple[Tensor, int | None]:
        # Batching needs no custom rule: map fn over the batched dimension.
        del info
        bdim = in_dims[0]
        if bdim is None:
            return fn(vec), None

        return torch.func.vmap(fn, in_dims=(bdim,))(vec), 0


class _PairLocalVJP(torch.autograd.Function):
    r"""
    Differentiable VJP of a pair-local :math:`\mathbf{r}_{bk} \mapsto f_p` map.

    For the local pullback
    :math:`\mathbf{g}_p(\mathbf{r}_{bk}, \bar{\mathbf{y}}_p)
    = \mathbf{J}_p(\mathbf{r}_{bk})^T \bar{\mathbf{y}}_p \in \mathbb{R}^3`,
    a batched forward tangent splits into two 3-axis contractions:

    .. math::

        \dot{\mathbf{g}}_p = \mathbf{H}_p \dot{\mathbf{r}}_{bk}
        + \mathbf{J}_p^T \dot{\bar{\mathbf{y}}}_p ,

    where :math:`\mathbf{H}_p = \partial \mathbf{g}_p / \partial \mathbf{r}_{bk}
    \in \mathbb{R}^{3 \times 3}` and :math:`\mathbf{J}_p` are each built via
    3 local JVPs.
    """

    @staticmethod
    def forward(
        vec: Tensor,
        grad_out: Tensor,
        fn: Callable[[Tensor], Tensor],
    ) -> Tensor:
        return _raw_vjp(vec, grad_out, fn)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        vec, grad_out, fn = inputs
        ctx.fn = fn
        ctx.save_for_backward(vec, grad_out)
        ctx.save_for_forward(vec, grad_out)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dvec: Tensor | None,
        dgrad_out: Tensor | None,
        _dfn: Any,
    ) -> Tensor | None:
        del _dfn
        if dvec is None and dgrad_out is None:
            return None

        vec, grad_out = ctx.saved_for_forward

        # Many tangents and no nested derivative level: contract them with
        # the local H_p and J_p (3 JVPs each). Otherwise, one plain JVP.
        multi_rhs = (dvec is not None and is_batched(dvec)) or (
            dgrad_out is not None and is_batched(dgrad_out)
        )
        if multi_rhs and not (
            tracks_derivatives(vec) or tracks_derivatives(grad_out)
        ):
            lead = vec.shape[:-1]
            out: Tensor | None = None
            if dvec is not None:
                raw_g = functools.partial(
                    _raw_vjp, grad_out=grad_out, fn=ctx.fn
                )
                h_vec = _pair_jac(raw_g, vec)  # (*lead, 3, 3)

                # H_p @ dvec: (*lead, 3, 3) @ (*lead, 3, 1) -> (*lead, 3)
                out = torch.matmul(h_vec, dvec.unsqueeze(-1)).squeeze(-1)

            if dgrad_out is not None:
                j_vec = _pair_jac(ctx.fn, vec)  # (*lead, *out_local, 3)
                m = math.prod(dgrad_out.shape[len(lead) :])

                # dgrad_out^T @ J_p: (*lead, 1, M) @ (*lead, M, 3) -> (*lead, 3)
                term = torch.matmul(
                    dgrad_out.reshape(*lead, 1, m),
                    j_vec.reshape(*lead, m, 3),
                ).squeeze(-2)

                out = term if out is None else out + term

            return out

        dv = torch.zeros_like(vec) if dvec is None else dvec
        dg = torch.zeros_like(grad_out) if dgrad_out is None else dgrad_out
        vjp_fn = functools.partial(_raw_vjp, fn=ctx.fn)
        return _safe_jvp(vjp_fn, (vec, grad_out), (dv, dg))[1]

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_g: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, None]:
        if grad_g is None:
            return None, None, None

        vec, grad_out = ctx.saved_tensors
        vjp_fn = functools.partial(_raw_vjp, fn=ctx.fn)
        _, pullback = torch.func.vjp(vjp_fn, vec, grad_out)
        g_vec, g_grad_out = pullback(grad_g)
        return g_vec, g_grad_out, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        vec: Tensor,
        grad_out: Tensor,
        fn: Callable[[Tensor], Tensor],
    ) -> tuple[Tensor, int | None]:
        del info
        bdim_v, bdim_g, _ = in_dims
        if bdim_v is None and bdim_g is None:
            return _raw_vjp(vec, grad_out, fn), None

        vjp_fn = functools.partial(_raw_vjp, fn=fn)
        return (
            torch.func.vmap(vjp_fn, in_dims=(bdim_v, bdim_g))(vec, grad_out),
            0,
        )


def _eval_pair_local(
    vec: Tensor,
    fn: Callable[[Tensor], Tensor],
    pg: GroupPrimitives,
    grp: AngularGroupPlan | None = None,
) -> Tensor:
    """
    Evaluate pair-local ``fn(vec)``, using 3-axis pure AD under batched JVP.

    :class:`_PairLocal` only pays off, and is only correct, in a narrow case.
    ``fn(vec)`` is evaluated directly when

    - ``torch.compile`` traces the call;
    - no multi-tangent forward-mode transform (``jacfwd``) is active;
    - a transform wraps the primitive data ``pg`` or the pair plan ``grp``
      (``vmap`` batching, or ``torch.func.grad`` taken with the System as
      an argument), or ``pg`` tracks derivatives (e.g., parameter
      gradients): the Function's AD and ``vmap`` rules only see ``vec`` as
      an input, and its forward runs below all transform levels, where a
      wrapper captured in ``fn`` is no longer valid;
    - ``vec`` does not track derivatives (nothing to compress).

    Parameters
    ----------
    vec : Tensor
        Pair displacement vectors of shape ``(npairs, 3)``.
    fn : Callable[[Tensor], Tensor]
        Pair-local block function of ``vec``.
    pg : GroupPrimitives
        Primitive-pair data that ``fn`` closes over.
    grp : AngularGroupPlan | None, optional
        Angular group plan that ``fn`` closes over.

    Returns
    -------
    Tensor
        ``fn(vec)``.
    """
    if (
        is_compiling()
        or not has_batched_jvp()
        or inputs_are_functorch_wrapped((pg, grp))
        or inputs_track_derivatives(pg)
        or not tracks_derivatives(vec)
    ):
        return fn(vec)

    return _PairLocal.apply(vec, fn)


def _eval_group_ket_from_vec(
    vec: Tensor,
    grp: AngularGroupPlan,
    pg: GroupPrimitives,
    kernel: Kernel1D,
    emax: int,
    comps: tuple[tuple[int, int, int], ...],
) -> Tensor:
    r"""
    Evaluate weighted ket-centered and bra-centered multipole blocks from
    relative displacements :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b`.

    The 1D kernel computes ket-centered blocks :math:`S^{(k)}`, :math:`D^{(k)}`,
    and :math:`Q^{(k)}` about :math:`\mathbf{R}_k`. For the mirror entry
    :math:`(\nu_k, \mu_b)` (whose ket sits on atom :math:`b`), symmetry of the
    integrand yields the transpose of the bra-centered block via
    :math:`\mathbf{r} - \mathbf{R}_b = (\mathbf{r} - \mathbf{R}_k) + \mathbf{r}_{bk}`:

    .. math::

        \begin{align}
            D^{(b)}_\alpha &= D^{(k)}_\alpha + r_{bk,\alpha}\, S^{(k)} , \\
            Q^{(b)}_{\alpha\beta} &= Q^{(k)}_{\alpha\beta}
                + r_{bk,\beta}\, D^{(k)}_\alpha
                + r_{bk,\alpha}\, D^{(k)}_\beta
                + r_{bk,\alpha} r_{bk,\beta}\, S^{(k)} .
        \end{align}

    Parameters
    ----------
    vec : Tensor
        Pair displacement vectors :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b`,
        shape ``(npairs, 3)``.
    grp : AngularGroupPlan
        Canonical ``lb >= lk`` angular-momentum group plan.
    pg : GroupPrimitives
        Precomputed primitive-pair tensors for ``grp``.
    kernel : Kernel1D
        1D Cartesian multipole recurrence kernel.
    emax : int
        Maximum per-axis multipole order (``0``, ``1``, or ``2``).
    comps : tuple[tuple[int, int, int], ...]
        Requested Cartesian multipole component tuples.

    Returns
    -------
    Tensor
        Weighted blocks of shape ``(npairs, n_out, 2*lb + 1, 2*lk + 1)``,
        packing ``[S]`` (``n_out = 1``), ``[S, D^(k), D^(b)]`` (``n_out = 7``),
        or ``[S, D^(k), D^(b), Q^(k), Q^(b)]`` (``n_out = 19``).
    """
    # Build the component indices inside fn(vec) so that functorch never
    # captures grad-scoped tensors in ctx.fn
    comp_axes = _component_axes(comps, vec.device)
    sph = _contract_group_blocks(vec, grp, pg, kernel, emax, comp_axes)

    # same-shell blocks are complete: halve them for the symmetrization
    w = grp.weight.to(dtype=vec.dtype)
    if emax == 0:
        return sph * w

    s_k = sph[:, 0:1]
    d_k = sph[:, 1:4]

    # D^(b)_a = D^(k)_a + r_{bk,a} S^(k)
    d_b = d_k + vec[:, :, None, None] * s_k
    if emax == 1:
        return torch.cat((s_k, d_k, d_b), dim=1) * w

    q_k = sph[:, 4:10]
    va = vec[:, _AXIS_A, None, None]
    vb = vec[:, _AXIS_B, None, None]

    # Q^(b)_ab = Q^(k)_ab + r_{bk,b} D^(k)_a + r_{bk,a} D^(k)_b + r_{bk,a} r_{bk,b} S^(k)
    q_b = q_k + vb * d_k[:, _AXIS_A] + va * d_k[:, _AXIS_B] + (va * vb) * s_k
    return torch.cat((s_k, d_k, d_b, q_k, q_b), dim=1) * w


def evaluate_moments(
    setup: PytorchIntegralSetup,
    positions: Tensor,
    intlevel: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    r"""
    Evaluate the normalized overlap and ket-centered dipole and quadrupole
    integrals (not yet traceless; see
    :func:`~dxtb._src.integral.evaluation.evaluate_integrals`).

    Every canonical shell pair :math:`(b, k)` is evaluated once from its
    relative displacement :math:`\mathbf{r}_{bk} = \mathbf{R}_k - \mathbf{R}_b`
    and scattered into its unique AO slot ``idx_bk`` :math:`= (\text{row}_b,
    \text{col}_k)` (same-shell blocks carry weight ``0.5``). Adding the
    transposed bra-centered mirror channels yields the full AO matrices:

    .. math::

        S = M_S + M_S^T , \qquad
        D = M_{D^{(k)}} + M_{D^{(b)}}^T , \qquad
        Q = M_{Q^{(k)}} + M_{Q^{(b)}}^T .

    Parameters
    ----------
    setup : PytorchIntegralSetup
        Precomputed PyTorch integral setup containing the structural
        :class:`PairPlan` and primitive parameters.
    positions : Tensor
        Atomic Cartesian coordinates of shape ``(nat, 3)``.
    intlevel : int
        Integral level (``INTLEVEL_OVERLAP``, ``INTLEVEL_DIPOLE``, or
        ``INTLEVEL_QUADRUPOLE``).

    Returns
    -------
    tuple[Tensor, Tensor | None, Tensor | None]
        ``(overlap, dipole, quadrupole)`` with shapes ``(nao, nao)``,
        ``(3, nao, nao)``, and ``(6, nao, nao)`` (lower-triangle order
        xx, yx, yy, zx, zy, zz); higher moments are ``None`` when not
        requested by ``intlevel``.
    """
    plan = setup.pair_plan
    kernel = get_kernel(setup.algorithm)

    # Output channels per pair (see _eval_group_ket_from_vec):
    # [S] (1), [S, D^(k), D^(b)] (7), or [S, D^(k), D^(b), Q^(k), Q^(b)] (19)
    if intlevel >= labels.INTLEVEL_QUADRUPOLE:
        comps = _ALL_10_COMPONENTS
        emax = 2
        n_out = 19
    elif intlevel >= labels.INTLEVEL_DIPOLE:
        comps = _OVERLAP_DIPOLE_COMPONENTS
        emax = 1
        n_out = 7
    else:
        comps = OVERLAP_COMPONENTS
        emax = 0
        n_out = 1

    nao = plan.nao
    all_idx: list[Tensor] = []
    all_val: list[Tensor] = []
    for grp, pg in zip(plan.groups, setup.groups):
        vec = positions.index_select(0, grp.atom_k) - positions.index_select(
            0, grp.atom_b
        )
        group_fn = functools.partial(
            _eval_group_ket_from_vec,
            grp=grp,
            pg=pg,
            kernel=kernel,
            emax=emax,
            comps=comps,
        )
        blocks = _eval_pair_local(vec, group_fn, pg, grp)
        all_idx.append(grp.idx_bk)
        all_val.append(blocks.permute(1, 0, 2, 3).reshape(n_out, -1))

    flat = positions.new_zeros((n_out, nao * nao))
    if all_idx:
        # A single out-of-place scatter; every AO pair occurs at most once,
        # so no accumulation is needed and the backward is a gather.
        flat = flat.index_copy(1, torch.cat(all_idx), torch.cat(all_val, dim=1))

    mat = flat.reshape(n_out, nao, nao)

    # S = M_S + M_S^T, D = M_{D^(k)} + M_{D^(b)}^T, Q = M_{Q^(k)} + M_{Q^(b)}^T
    overlap = mat[0] + mat[0].mT
    if intlevel < labels.INTLEVEL_DIPOLE:
        return overlap, None, None

    dipole = mat[1:4] + mat[4:7].mT
    if intlevel < labels.INTLEVEL_QUADRUPOLE:
        return overlap, dipole, None

    quadrupole = mat[7:13] + mat[13:19].mT
    return overlap, dipole, quadrupole
