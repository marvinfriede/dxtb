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
"""Gauge-invariant spectral matrices and overlap orthogonalization for SCF."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from tad_mctc.autograd import attach_gradient, nested_jvp
from tad_mctc.storch.linsolve import dense_solve
from tad_mctc.tools.compile import is_compiling
from torch.utils import _pytree as pytree

from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor

if TYPE_CHECKING:
    from dxtb._src.wavefunction.filling import _FermiCoreState

__all__ = [
    "aufbau_density_matrix",
    "fermi_density_and_free_energy",
    "fermi_density_matrix",
    "fermi_free_energy_trace",
    "inputs_track_derivatives",
    "stop_gradient",
    "stop_gradient_tree",
    "symmetric_inverse_sqrt",
]

_LN2 = math.log(2.0)
_FERMI_MAX_SCALE_POWER = 30
_FERMI_MAX_SCALED_NORM = 4.0
_MAX_DIFF_STEP_KT = 3.0


def _align_vmap(t: Tensor, bdim: int | None, n: int) -> Tensor:
    """Move ``bdim`` to leading dimension 0 or broadcast unbatched ``t``."""
    return (
        t.unsqueeze(0).expand(n, *t.shape)
        if bdim is None
        else t.movedim(bdim, 0)
    )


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
    """Return ``x`` with reverse and forward AD stopped while keeping ``vmap``."""
    if not (x.is_floating_point() or x.is_complex()):
        return x
    return x.detach() if is_compiling() else _StopGradient.apply(x)


def _stop_leaf(leaf: Any) -> Any:
    """Apply ``stop_gradient`` to tensor leaves of a PyTree."""
    return stop_gradient(leaf) if isinstance(leaf, Tensor) else leaf


def stop_gradient_tree(tree: Any) -> Any:
    """Stop reverse and forward AD on every floating tensor leaf in ``tree``."""
    return pytree.tree_map(_stop_leaf, tree)


class _SylvesterSolve(torch.autograd.Function):
    """Solve ``Y Z + Z Y = B`` from ``Y = U diag(sqrt_evals) U^T``."""

    @staticmethod
    def forward(
        y: Tensor, b: Tensor, evecs: Tensor, sqrt_evals: Tensor
    ) -> Tensor:
        del y
        b_sym = 0.5 * (b + b.mT)
        z = (
            evecs
            @ (
                (evecs.mT @ b_sym @ evecs)
                / (sqrt_evals.unsqueeze(-1) + sqrt_evals.unsqueeze(-2))
            )
            @ evecs.mT
        )
        return 0.5 * (z + z.mT)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        y, _b, evecs, sqrt_evals = inputs
        ctx.save_for_backward(y, output, evecs, sqrt_evals)
        ctx.save_for_forward(y, output, evecs, sqrt_evals)

    @staticmethod
    @nested_jvp
    def jvp(  # type: ignore[override]
        ctx: Any,
        dy: Tensor | None,
        db: Tensor | None,
        _du: Tensor | None,
        _ds: Tensor | None,
    ) -> Tensor:
        del _du, _ds
        y, z, evecs, sqrt_evals = ctx.saved_for_forward
        rhs = torch.zeros_like(z) if db is None else db
        if dy is not None:
            rhs = rhs - (dy @ z + z @ dy)
        return _SylvesterSolve.apply(y, rhs, evecs, sqrt_evals)

    @staticmethod
    def backward(ctx: Any, dz: Tensor) -> tuple[Tensor, Tensor, None, None]:  # type: ignore[override]
        y, z, evecs, sqrt_evals = ctx.saved_tensors
        w = _SylvesterSolve.apply(y, 0.5 * (dz + dz.mT), evecs, sqrt_evals)
        wz = w @ z + z @ w
        return -0.5 * (wz + wz.mT), w, None, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        y: Tensor,
        b: Tensor,
        evecs: Tensor,
        sqrt_evals: Tensor,
    ) -> tuple[Tensor, int]:
        n = info.batch_size
        args = [
            _align_vmap(t, d, n)
            for t, d in zip((y, b, evecs, sqrt_evals), in_dims)
        ]
        return _SylvesterSolve.apply(*args), 0


class _SymmetricInverseSqrt(torch.autograd.Function):
    """Exact ``S^{-1/2}`` via ``eigh(S)`` and Daleckii-Krein Sylvester AD."""

    @staticmethod
    def forward(overlap: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s_sym = 0.5 * (overlap + overlap.mT)
        fin = torch.isfinite(s_sym).all(dim=(-1, -2))
        eye = torch.eye(
            s_sym.shape[-1], dtype=s_sym.dtype, device=s_sym.device
        ).expand_as(s_sym)
        evals, evecs = torch.linalg.eigh(
            torch.where(fin[..., None, None], s_sym, eye)
        )
        valid = fin & (evals > 0.0).all(dim=-1)
        clamped = evals.clamp_min(torch.finfo(s_sym.dtype).tiny)
        x = (evecs * clamped.rsqrt().unsqueeze(-2)) @ evecs.mT
        return (
            torch.where(valid[..., None, None], 0.5 * (x + x.mT), float("nan")),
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
        s_sym, ds_sym = 0.5 * (ovlp + ovlp.mT), 0.5 * (ds + ds.mT)
        dx = _SylvesterSolve.apply(
            0.5 * (s_sym @ x + x @ s_sym), -(x @ ds_sym @ x), evecs, sqrt_evals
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
        s_sym = 0.5 * (ovlp + ovlp.mT)
        w = _SylvesterSolve.apply(
            0.5 * (s_sym @ x + x @ s_sym), 0.5 * (dx + dx.mT), evecs, sqrt_evals
        )
        gs = -(x @ w @ x)
        return 0.5 * (gs + gs.mT)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], overlap: Tensor
    ) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[int, int, int]]:
        return _SymmetricInverseSqrt.apply(
            _align_vmap(overlap, in_dims[0], info.batch_size)
        ), (0, 0, 0)


def symmetric_inverse_sqrt(overlap: Tensor) -> Tensor:
    """Return ``S^{-1/2}`` via ``eigh(S)`` with arbitrary-order smooth AD."""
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
    matrix = 0.5 * (matrix + matrix.mT)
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


def _max_scale_power_host(scale_power: Tensor) -> int | None:
    """Read the maximum scaling power on CPU so unused doubling steps are skipped."""
    if scale_power.device.type != "cpu":
        return None
    raw = unwrap_functorch_tensor(scale_power, allow_vmap=True)
    if raw is None or raw.numel() == 0:
        return None
    with disable_functorch():
        return int(raw.amax().item())


def _matrix_fermi(
    matrix: Tensor, shift: Tensor, kt: Tensor, active: Tensor
) -> Tensor:
    """Evaluate the symmetric matrix Fermi function via scaling and tanh-doubling."""
    eye = torch.eye(
        matrix.shape[-1], dtype=matrix.dtype, device=matrix.device
    ).expand(matrix.shape)
    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    act_any = active.any(-1)
    fin_mat = torch.where(pair, torch.isfinite(matrix), True).all(dim=(-1, -2))
    fin_in = fin_mat & torch.where(
        act_any, torch.isfinite(shift) & torch.isfinite(kt) & (kt > 0.0), True
    )
    s_mat = torch.where(
        fin_in[..., None, None], torch.where(pair, matrix, 0.0), 0.0
    )
    s_sh, s_kt = torch.where(fin_in & act_any, shift, 0.0), torch.where(
        fin_in & act_any, kt, 1.0
    )

    # Detect only a genuinely overflowing diagonal subtraction. Large
    # absolute energies that cancel against the chemical-potential shift can
    # still have a small, supported exponent and must remain usable.
    diag, sh_d = s_mat.diagonal(dim1=-2, dim2=-1), s_sh.unsqueeze(-1)
    opp = ((diag < 0.0) & (sh_d > 0.0)) | ((diag > 0.0) & (sh_d < 0.0))
    ovf = (
        active & opp & (diag.abs() > torch.finfo(matrix.dtype).max - sh_d.abs())
    ).any(-1)
    ok = fin_in & ~ovf
    s_mat = torch.where(ok[..., None, None], s_mat, 0.0)
    s_sh, s_kt = torch.where(ok, s_sh, 0.0), torch.where(ok, s_kt, 1.0)

    # Select a scaling schedule from a detached bound on the active spectrum.
    # This prevents wide finite-temperature spectra from overflowing during
    # the matrix exponential while leaving the physical derivative unchanged.
    diff = s_mat - s_sh[..., None, None] * eye
    max_exp = _FERMI_MAX_SCALED_NORM * float(2**_FERMI_MAX_SCALE_POWER)
    ok = ok & ((diff.abs().amax(dim=(-1, -2)) / max_exp <= s_kt) | ~act_any)
    s_kt = torch.where(ok, s_kt, 1.0)
    exp_m = torch.where(
        pair,
        torch.where(ok[..., None, None], diff, 0.0) / s_kt[..., None, None],
        0.0,
    )
    req_pow = torch.ceil(
        torch.log2(
            exp_m.detach().abs().sum(-1).amax(-1).clamp_min(1.0)
            / _FERMI_MAX_SCALED_NORM
        )
    ).to(torch.long)

    in_rng = ok & (req_pow <= _FERMI_MAX_SCALE_POWER)
    exp_m = torch.where(in_rng[..., None, None], exp_m, 0.0)
    spow = torch.maximum(torch.where(s_kt < 5.0e-4, 22, 11), req_pow).clamp(
        0, _FERMI_MAX_SCALE_POWER
    )
    expm1_s = _matrix_expm1(
        2.0 * exp_m / torch.pow(exp_m.new_tensor(2.0), spow)[..., None, None]
    )
    tan = dense_solve(expm1_s + 2.0 * eye, expm1_s)

    mp = _max_scale_power_host(spow)
    steps = (
        _FERMI_MAX_SCALE_POWER - 1
        if mp is None
        else max(0, min(_FERMI_MAX_SCALE_POWER, mp) - 1)
    )
    for idx in range(steps):
        doubled = 2.0 * dense_solve(eye + tan @ tan, tan)
        tan = torch.where((idx < (spow - 1))[..., None, None], doubled, tan)
    d = torch.where(pair, 0.25 * (2.0 * eye - tan - tan.mT), 0.0)
    return torch.where(in_rng[..., None, None], d, float("nan"))


def _matrix_expm1(matrix: Tensor) -> Tensor:
    """Evaluate symmetric matrix ``expm1`` via Taylor series and squaring."""
    eye = torch.eye(
        matrix.shape[-1], dtype=matrix.dtype, device=matrix.device
    ).expand(matrix.shape)
    pre = torch.isfinite(matrix).all(dim=(-1, -2)) & (
        matrix.detach().abs().amax(dim=(-1, -2)) <= 64.0
    )
    s_mat = torch.where(pre[..., None, None], matrix, 0.0)
    req = torch.ceil(
        torch.log2(s_mat.detach().abs().sum(-1).amax(-1).clamp_min(0.25) / 0.25)
    ).to(torch.long)
    ok, spow = pre & (req <= 8), req.clamp(0, 8)
    sc = (
        torch.where(ok[..., None, None], s_mat, 0.0)
        / torch.pow(matrix.new_tensor(2.0), spow)[..., None, None]
    )

    sq = sc @ sc
    cu, fo = sq @ sc, sq @ sq
    b0 = eye + 0.5 * sc + (1.0 / 6.0) * sq + (1.0 / 24.0) * cu
    b1 = (
        (1.0 / 120.0) * eye
        + (1.0 / 720.0) * sc
        + (1.0 / 5040.0) * sq
        + (1.0 / 40320.0) * cu
    )
    b2 = (
        (1.0 / 362880.0) * eye
        + (1.0 / 3628800.0) * sc
        + (1.0 / 39916800.0) * sq
        + (1.0 / 479001600.0) * cu
    )
    res = sc @ ((b2 @ fo + b1) @ fo + b0)
    res = 0.5 * (res + res.mT)

    mp = _max_scale_power_host(spow)
    for idx in range(8 if mp is None else min(8, max(0, mp))):
        dbl = res @ (res + 2.0 * eye)
        res = torch.where(
            (idx < spow)[..., None, None], 0.5 * (dbl + dbl.mT), res
        )
    return torch.where(ok[..., None, None], res, float("nan"))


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
    occ = torch.where(
        gap[..., None, None], _projector(matrix, spectral, active, rank), 0.0
    )
    act_p = torch.diag_embed(active.to(matrix.dtype))
    virt = act_p - occ
    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device).expand(
        matrix.shape
    )
    pad = eye - act_p

    ev = torch.linalg.eigvalsh(spectral.detach())
    homo = ev.gather(-1, (rank - 1).clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    lumo = ev.gather(-1, rank.clamp(0, n - 1).unsqueeze(-1)).squeeze(-1)
    sc = (ev.abs().amax(-1) + homo.abs() + lumo.abs() + 1.0)[..., None, None]

    v_tail = (
        torch.matrix_exp(
            -(
                virt @ (spectral - lumo[..., None, None] * eye) @ virt
                + sc * (occ + pad)
            )
            / kt
        )
        @ virt
    )
    o_tail = (
        torch.matrix_exp(
            -(
                occ @ (homo[..., None, None] * eye - spectral) @ occ
                + sc * (virt + pad)
            )
            / kt
        )
        @ occ
    )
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


def _tracks_derivatives(x: Tensor) -> bool:
    """Return whether ``x`` carries reverse-AD or forward-AD tangents (peeling ``vmap``)."""
    if is_compiling():
        return True
    try:
        ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
        raw = ft.get_interpreter_stack()
        stack = {} if raw is None else {i.level(): i.key() for i in raw}
        cur = x
        while True:
            if ft.is_batchedtensor(cur):
                cur = ft.get_unwrapped(cur)
                continue
            if torch.is_grad_enabled() and cur.requires_grad:
                return True
            lvl = ft.maybe_get_level(cur)
            if lvl == -1:
                return (
                    torch.autograd.forward_ad.unpack_dual(cur).tangent
                    is not None
                )
            if stack.get(lvl) in (ft.TransformType.Jvp, ft.TransformType.Grad):
                return True
            if not ft.is_functorch_wrapped_tensor(cur):
                return False
            cur = ft.get_unwrapped(cur)
    except (AttributeError, RuntimeError):
        return True


def inputs_track_derivatives(tree: Any) -> bool:
    """Return whether any floating tensor leaf of ``tree`` tracks derivatives."""
    return any(
        _tracks_derivatives(leaf)
        for leaf in pytree.tree_leaves(tree)
        if isinstance(leaf, Tensor)
        and (leaf.is_floating_point() or leaf.is_complex())
    )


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

    for step in range(diff_steps):
        d = _matrix_fermi(rel, shift, s_kt, act)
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

    occ = _matrix_fermi(rel, shift, s_kt, act)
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
    cd = s.target - s.target.detach()
    if _tracks_derivatives(nel) or _tracks_derivatives(cd):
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
    ht = 0.5 * (0.5 * ident - s.occupation + (0.5 * ident - s.occupation).mT)
    act_n = s.active.sum(-1).to(torch.float64)
    ent = (
        (s.x * ht.mT).sum((-2, -1))
        - attach_gradient(_trace_logcosh, s.x, ht)
        - _LN2 * act_n
    )
    cd = s.target - s.target.detach()
    if _tracks_derivatives(nel) or _tracks_derivatives(cd):
        # Retain linear electron-count response weighted by (mu - epsilon)
        # across wide gaps where thermal tails fall below machine precision.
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
    else:
        gterm = torch.zeros_like(s.shift)

    q = s.safe_kt * ent
    sb = s.x.abs().sum(-1).masked_fill(~s.active, 0.0).amax(-1)
    q = (
        torch.where(s.gap_mask & (sb > 1.0e4), 0.0, q)
        + (s.safe_kt * cd) * gterm
    )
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
    # matrix-Fermi and Newton-Schulz work in half.
    if nel.ndim < 1 or nel.shape[-1] != 2 or _tracks_derivatives(nel):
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
    """Compute smooth Fermi AO density and free-energy trace from one shared setup."""
    collapse = _can_collapse_spin_channels(nel, state)
    nel_eff = nel[..., :1] if collapse else nel
    state_eff = _slice_state_channel0(state) if collapse else state
    s = _fermi_free_energy_setup(
        hamiltonian, nel_eff, kt, state_eff, l_inv, mask, diff_steps
    )
    cd = s.target - s.target.detach()
    gap_resp = (
        _gap_electron_response_and_mu(
            s.h, s.spectral, s.active, s.below, s.gap_mask, s.safe_kt
        )
        if (_tracks_derivatives(nel_eff) or _tracks_derivatives(cd))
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
    """Build a gauge-invariant Fermi density matrix from shared primal state."""
    collapse = _can_collapse_spin_channels(nel, state)
    nel_eff = nel[..., :1] if collapse else nel
    state_eff = _slice_state_channel0(state) if collapse else state
    s = _fermi_free_energy_setup(
        hamiltonian, nel_eff, kt, state_eff, l_inv, mask, diff_steps
    )
    d = _fermi_density_from_setup(s, nel_eff, hamiltonian.dtype)
    return 2.0 * d if collapse else d


def fermi_free_energy_trace(
    hamiltonian: Tensor,
    nel: Tensor,
    kt: Tensor,
    state: _FermiCoreState,
    *,
    l_inv: Tensor | None = None,
    mask: Tensor | None = None,
    diff_steps: int = 2,
) -> Tensor:
    """Return exact smooth electronic free-energy trace via ``_trace_logcosh``."""
    collapse = _can_collapse_spin_channels(nel, state)
    nel_eff = nel[..., :1] if collapse else nel
    state_eff = _slice_state_channel0(state) if collapse else state
    s = _fermi_free_energy_setup(
        hamiltonian, nel_eff, kt, state_eff, l_inv, mask, diff_steps
    )
    fe = _fermi_free_energy_from_setup(s, state_eff, nel_eff, hamiltonian.dtype)
    return 2.0 * fe if collapse else fe


def _projector(
    matrix: Tensor, spectral: Tensor, active: Tensor, rank: Tensor
) -> Tensor:
    """Evaluate a fixed-rank projector using a 14-step Newton-Schulz sign map."""
    n, act_cnt = matrix.shape[-1], active.sum(-1)
    ev = torch.linalg.eigvalsh(spectral.detach())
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
    mu = (0.5 * (e_lo + e_hi)).detach()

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
    x = ((h - mu[..., None, None] * eye) / scale[..., None, None]) * torch.sqrt(
        2.0 * scale / torch.where(bnd, 1.0, gap)
    )[..., None, None]
    x = torch.where(((~bnd) & (gap == 0.0))[..., None, None], 0.0, x)
    x = torch.where(
        zrk[..., None, None], eye, torch.where(frk[..., None, None], -eye, x)
    )
    # Newton-Schulz sign iteration: fixed step count avoids data-dependent
    # control flow under vmap, while the detached spectral-gap preconditioner
    # balances the smallest and largest magnitudes without squaring cond(x).
    for _ in range(14):
        x = 0.5 * (x + torch.linalg.inv(x))
    return torch.where(
        active.unsqueeze(-1) & active.unsqueeze(-2), 0.5 * (eye - x), 0.0
    )


def aufbau_density_matrix(
    hamiltonian: Tensor,
    nel: Tensor,
    *,
    l_inv: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Build a spin-channel Aufbau density without eigenvector derivatives."""
    collapse = _can_collapse_spin_channels(nel)
    nel_eff = nel[..., :1] if collapse else nel
    h = hamiltonian.to(torch.float64)
    li = None if l_inv is None else l_inv.to(torch.float64)
    h, spec, act = _prepare_matrix(h, li, mask)
    h = h.unsqueeze(-3).expand(*nel_eff.shape, *h.shape[-2:])
    spec = spec.unsqueeze(-3).expand_as(h)
    act = act.unsqueeze(-2).expand(*nel_eff.shape, act.shape[-1])
    pair = act.unsqueeze(-1) & act.unsqueeze(-2)
    if li is not None:
        li = torch.where(pair, li.unsqueeze(-3).expand_as(h), 0.0)

    act_cnt = act.sum(-1)
    cnt = act_cnt.to(h.dtype)
    el = nel_eff.to(dtype=h.dtype, device=h.device)
    eff = torch.where(el < 0.0, 0.0, torch.where(el >= cnt, cnt, el))
    rk = torch.minimum(eff.detach().floor().to(torch.long), act_cnt)
    occ = _projector(h, spec, act, rk)
    frt = _projector(h, spec, act, torch.minimum(rk + 1, act_cnt))
    d = occ + (eff - rk.to(h.dtype))[..., None, None] * (frt - occ)
    if li is not None:
        d = li.mT @ d @ li
    out = torch.where(pair, d, 0.0).sum(-3).to(hamiltonian.dtype)
    return 2.0 * out if collapse else out
