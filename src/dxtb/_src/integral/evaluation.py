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
"""Pure setup and evaluation of the overlap and multipole integrals."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from tad_mctc.autograd import is_functorch_tensor
from tad_mctc.tools import is_compiling
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper, labels
from dxtb._src.basis.bas import Basis
from dxtb._src.integral.driver.libcint import (
    LibcintIntegralSetup,
    contract_libcint_gradients,
    contract_libcint_hessian,
    evaluate_libcint_moments_with_derivatives,
)
from dxtb._src.integral.driver.libcint import (
    evaluate_moments as evaluate_libcint_moments,
)
from dxtb._src.integral.driver.libcint import setup_libcint
from dxtb._src.integral.driver.pytorch import (
    PytorchIntegralSetup,
    contract_pytorch_grad_and_hessian,
    contract_pytorch_gradients,
    contract_pytorch_hessian,
)
from dxtb._src.integral.driver.pytorch import (
    evaluate_moments as evaluate_pytorch_moments,
)
from dxtb._src.integral.driver.pytorch import (
    evaluate_pytorch_moments_with_derivatives,
    setup_integrals,
)
from dxtb._src.param import ParamModule
from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import (
    disable_functorch,
    normalize_device,
    unwrap_functorch_tensor,
)

__all__ = [
    "IntegralSetup",
    "contract_integral_gradients",
    "contract_integral_hessian",
    "evaluate_integrals",
    "evaluate_integrals_with_derivatives",
    "setup_integral_evaluation",
]


class IntegralSetup(Node):
    """Authoritative setup Node selected for one integral backend."""

    driver_type: int = context()
    intlevel: int = context()
    logical_device: torch.device | None = context(default=None)
    backend: PytorchIntegralSetup | LibcintIntegralSetup | None = child(
        default=None
    )

    def _normalize(self) -> dict[str, object]:
        if self.logical_device is not None:
            normalized = normalize_device(self.logical_device)
            assert isinstance(normalized, torch.device)
            if normalized != self.logical_device:
                return {"logical_device": normalized}
            return {}
        device = (
            torch.device("cpu") if self.backend is None else self.backend.device
        )
        return {"logical_device": device}

    def _validate(self) -> None:
        """Require a supported level and a backend matching the driver."""
        if not labels.INTLEVEL_OVERLAP <= self.intlevel <= labels.INTLEVEL_MAX:
            raise ValueError(
                f"Unsupported integral level '{self.intlevel}'. The "
                "quadrupole integral is the highest supported moment."
            )
        expected_backend = {
            labels.INTDRIVER_PYTORCH: PytorchIntegralSetup,
            labels.INTDRIVER_LIBCINT: LibcintIntegralSetup,
        }.get(self.driver_type)
        if expected_backend is None:
            raise ValueError(
                f"Unsupported integral driver '{self.driver_type}'."
            )
        if self.backend is not None and not isinstance(
            self.backend, expected_backend
        ):
            raise TypeError(
                "Integral backend Node does not match driver "
                f"'{self.driver_type}'."
            )

    @property
    def device(self) -> torch.device:
        """Return the logical System device while allowing CPU-resident backend leaves."""
        assert self.logical_device is not None
        return self.logical_device

    @property
    def pytorch(self) -> PytorchIntegralSetup | None:
        """Return the PyTorch backend setup when selected."""
        if self.driver_type == labels.INTDRIVER_PYTORCH:
            return self.backend  # type: ignore[return-value]
        return None

    @property
    def libcint(self) -> LibcintIntegralSetup | None:
        """Return the libcint backend setup when selected."""
        if self.driver_type == labels.INTDRIVER_LIBCINT:
            return self.backend  # type: ignore[return-value]
        return None

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> IntegralSetup:
        """Return backend setup data converted without retaining call state."""
        result = super().to(device=device, dtype=dtype)
        if device is not None:
            logical_device = normalize_device(device)
            assert isinstance(logical_device, torch.device)
            if result.logical_device != logical_device:
                result = result.replace(logical_device=logical_device)
        return result


def setup_integral_evaluation(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    driver_type: int,
    intlevel: int,
    algorithm: str | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> IntegralSetup | None:
    """
    Gather immutable backend data for later per-geometry matrix builds.

    Note
    ----
    The returned :class:`IntegralSetup` captures setup-time CGTO ``alphas`` and
    ``coeffs`` derived from ``par``. Reusing one setup across geometries
    supports repeated independent backward passes with respect to ``positions``
    without ``retain_graph=True``. For repeated independent backward passes or
    :mod:`torch.func` transforms (``jvp``, ``jacfwd``, ``jacrev``) with respect
    to basis parameters (such as ``element.*.slater``), rebuild a fresh setup
    from the active parameter tensors on each evaluation (for example via
    :meth:`~dxtb._src.calculators.model.Model.setup_functional` or
    :class:`~dxtb.Calculator`).
    """
    if not isinstance(par, ParamModule):
        raise TypeError(
            "setup_integral_evaluation requires a ParamModule instance, "
            f"got {type(par).__name__}."
        )
    if intlevel < labels.INTLEVEL_OVERLAP:
        return None
    if ihelp.batch_mode != 0:
        raise ValueError(
            "setup_integral_evaluation requires a single System "
            "(batch_mode == 0)."
        )
    if driver_type not in (labels.INTDRIVER_PYTORCH, labels.INTDRIVER_LIBCINT):
        raise ValueError(f"Unknown integral driver '{driver_type}'.")

    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    if numbers.device != target_device:
        raise ValueError(
            f"Atomic numbers are on {numbers.device}, not on the requested "
            f"device {target_device}."
        )
    target_dtype = par.dtype if dtype is None else dtype

    # Gaussians on the device of the inputs; libcint moves them to the CPU
    expansion = Basis(numbers, par, ihelp, dtype=target_dtype).expand()

    backend: PytorchIntegralSetup | LibcintIntegralSetup
    if driver_type == labels.INTDRIVER_PYTORCH:
        backend = setup_integrals(
            expansion,
            ihelp,
            **({} if algorithm is None else {"algorithm": algorithm}),
        )
    else:
        backend = setup_libcint(numbers, ihelp, expansion)

    return IntegralSetup(
        driver_type=driver_type,
        intlevel=intlevel,
        logical_device=target_device,
        backend=backend,
    )


def _make_quadrupole_traceless(quadrupole: Tensor) -> Tensor:
    r"""
    Convert the ket-centered quadrupole integral into the traceless form used
    by the xTB methods (as in tblite).

    .. math::

        \Theta_{ab} = \frac{3}{2} Q_{ab} - \frac{1}{2} \delta_{ab}
                      \left( Q_{xx} + Q_{yy} + Q_{zz} \right)

    Parameters
    ----------
    quadrupole : Tensor
        Six-component quadrupole integral in the order xx, yx, yy, zx, zy, zz
        (shape: ``(..., 6, nao, nao)``).

    Returns
    -------
    Tensor
        Traceless quadrupole integral in the same order and shape.
    """
    # half of the trace: (Q_xx + Q_yy + Q_zz) / 2
    half_trace = 0.5 * (
        quadrupole[..., 0, :, :]
        + quadrupole[..., 2, :, :]
        + quadrupole[..., 5, :, :]
    )

    # 3/2 Q_ab, minus the half trace on the diagonal components only
    return torch.stack(
        [
            1.5 * quadrupole[..., 0, :, :] - half_trace,  # xx
            1.5 * quadrupole[..., 1, :, :],  # yx
            1.5 * quadrupole[..., 2, :, :] - half_trace,  # yy
            1.5 * quadrupole[..., 3, :, :],  # zx
            1.5 * quadrupole[..., 4, :, :],  # zy
            1.5 * quadrupole[..., 5, :, :] - half_trace,  # zz
        ],
        dim=-3,
    )


def _evaluate_integrals_primal(
    setup: IntegralSetup,
    positions: Tensor,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Evaluate overlap, ket-dipole, and traceless ket-quadrupole directly."""
    backend = setup.backend
    if isinstance(backend, PytorchIntegralSetup):
        moments = evaluate_pytorch_moments(backend, positions, setup.intlevel)
    elif isinstance(backend, LibcintIntegralSetup):
        moments = evaluate_libcint_moments(backend, positions, setup.intlevel)
    else:
        raise RuntimeError("Integral backend setup is missing.")

    overlap, dipole, quadrupole = moments

    # Both drivers return the plain ket-centered quadrupole; xTB methods use
    # its traceless form.
    if quadrupole is not None:
        quadrupole = _make_quadrupole_traceless(quadrupole)

    # libcint evaluates on CPU; return on the device of positions.
    device = positions.device
    return (
        overlap.to(device=device),
        None if dipole is None else dipole.to(device=device),
        None if quadrupole is None else quadrupole.to(device=device),
    )


def _make_quadrupole_traceless_dim0(quadrupole: Tensor) -> Tensor:
    """Convert detached ``(6, ...)`` quadrupole derivative to traceless form."""
    out = quadrupole * 1.5
    half_trace = 0.5 * (quadrupole[0] + quadrupole[2] + quadrupole[5])
    out[0] -= half_trace
    out[2] -= half_trace
    out[5] -= half_trace
    return out


def evaluate_integrals_with_derivatives(
    setup: IntegralSetup,
    positions: Tensor,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor | None,
    Tensor | None,
]:
    """
    Evaluate overlap, ket-centered multipoles, and their 1st nuclear derivatives.

    Uses analytical ``ipovlp``/``ipj``/``ipjj`` integrals without ``vmap`` for
    ``libcint``, and 3-tangent translation-invariant pair differentiation for
    ``pytorch``.

    Parameters
    ----------
    setup : IntegralSetup
        Backend setup from :func:`setup_integral_evaluation`.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).

    Returns
    -------
    tuple[Tensor, Tensor | None, Tensor | None, Tensor, Tensor | None, Tensor | None]
        ``(overlap, dipole, quadrupole, d_overlap, d_dipole, d_quadrupole)`` on
        ``positions.device``, with derivative shapes ``(nao, nao, nat * 3)``,
        ``(3, nao, nao, nat * 3)``, and ``(6, nao, nao, nat * 3)`` (traceless).
        Moments and derivatives above ``setup.intlevel`` are ``None``.
    """
    backend = setup.backend
    if isinstance(backend, PytorchIntegralSetup):
        ovlp, dip, quad_raw, ds, dd, dq_raw = (
            evaluate_pytorch_moments_with_derivatives(
                backend, positions, setup.intlevel
            )
        )
    elif isinstance(backend, LibcintIntegralSetup):
        ovlp, dip, quad_raw, ds, dd, dq_raw = (
            evaluate_libcint_moments_with_derivatives(
                backend, positions, setup.intlevel
            )
        )
    else:
        raise RuntimeError("Integral backend setup is missing.")

    quad = None if quad_raw is None else _make_quadrupole_traceless(quad_raw)
    dq = None if dq_raw is None else _make_quadrupole_traceless_dim0(dq_raw)

    dev = positions.device
    return (
        ovlp.to(device=dev),
        None if dip is None else dip.to(device=dev),
        None if quad is None else quad.to(device=dev),
        ds.to(device=dev),
        None if dd is None else dd.to(device=dev),
        None if dq is None else dq.to(device=dev),
    )


def contract_integral_gradients(
    setup: IntegralSetup,
    positions: Tensor,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad: Tensor | None = None,
) -> Tensor:
    r"""
    Contract AO weight matrices into nuclear integral gradients.

    Computes

    .. math::

        \frac{\partial}{\partial \mathbf{R}}
        \left(
            \langle W_S, S \rangle
            + \langle W_D, D_{\mathrm{ket}} \rangle
            + \langle W_\Theta, \Theta_{\mathrm{ket}} \rangle
        \right)

    Because the 6-component traceless projector :math:`T: Q \mapsto \Theta` on
    ``[xx, yx, yy, zx, zy, zz]`` is real symmetric (:math:`T^T = T`), the
    adjoint weight with respect to the raw ket-centered quadrupole :math:`Q` is
    ``_make_quadrupole_traceless(w_quad)``.

    Parameters
    ----------
    setup : IntegralSetup
        Backend setup from :func:`setup_integral_evaluation`.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    w_ovlp : Tensor
        Overlap weight matrix of shape ``(..., nao, nao)``.
    w_dip : Tensor | None, optional
        Ket-dipole weight tensor of shape ``(..., 3, nao, nao)``.
    w_quad : Tensor | None, optional
        Traceless ket-quadrupole weight tensor of shape ``(..., 6, nao, nao)``.

    Returns
    -------
    Tensor
        Nuclear gradient of shape ``(..., nat, 3)`` on ``positions.device``.
    """
    wd = w_dip if setup.intlevel >= labels.INTLEVEL_DIPOLE else None
    wq_raw = (
        _make_quadrupole_traceless(w_quad)
        if w_quad is not None and setup.intlevel >= labels.INTLEVEL_QUADRUPOLE
        else None
    )
    backend = setup.backend
    if isinstance(backend, PytorchIntegralSetup):
        grad = contract_pytorch_gradients(
            backend, positions, setup.intlevel, w_ovlp, wd, wq_raw
        )
    elif isinstance(backend, LibcintIntegralSetup):
        grad = contract_libcint_gradients(
            backend, positions, setup.intlevel, w_ovlp, wd, wq_raw
        )
    else:
        raise RuntimeError("Integral backend setup is missing.")
    return grad.to(device=positions.device)


def contract_integral_hessian(
    setup: IntegralSetup,
    positions: Tensor,
    w_ovlp: Tensor,
    w_dip: Tensor | None = None,
    w_quad: Tensor | None = None,
) -> Tensor:
    r"""
    Contract AO weight matrices into the 2nd-order nuclear integral Hessian.

    Computes

    .. math::

        \frac{\partial^2}{\partial \mathbf{R}^2}
        \left(
            \langle W_S, S \rangle
            + \langle W_D, D_{\mathrm{ket}} \rangle
            + \langle W_\Theta, \Theta_{\mathrm{ket}} \rangle
        \right)

    in zero ``vmap`` calls (``ipipovlp``/``ipipj``/``ipipjj`` for ``libcint``,
    or 3-direction pair-local differentiation on ``vec = R_B - R_A`` for
    ``pytorch``).

    Parameters
    ----------
    setup : IntegralSetup
        Backend setup from :func:`setup_integral_evaluation`.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    w_ovlp : Tensor
        Overlap weight matrix of shape ``(nao, nao)``.
    w_dip : Tensor | None, optional
        Ket-dipole weight tensor of shape ``(3, nao, nao)``.
    w_quad : Tensor | None, optional
        Traceless ket-quadrupole weight tensor of shape ``(6, nao, nao)``.

    Returns
    -------
    Tensor
        Nuclear Hessian of shape ``(nat, 3, nat, 3)`` on ``positions.device``.
    """
    wd = w_dip if setup.intlevel >= labels.INTLEVEL_DIPOLE else None
    wq_raw = (
        _make_quadrupole_traceless(w_quad)
        if w_quad is not None and setup.intlevel >= labels.INTLEVEL_QUADRUPOLE
        else None
    )
    backend = setup.backend
    if isinstance(backend, PytorchIntegralSetup):
        hess = contract_pytorch_hessian(
            backend, positions, setup.intlevel, w_ovlp, wd, wq_raw
        )
    elif isinstance(backend, LibcintIntegralSetup):
        hess = contract_libcint_hessian(
            backend, positions, setup.intlevel, w_ovlp, wd, wq_raw
        )
    else:
        raise RuntimeError("Integral backend setup is missing.")
    return hess.to(device=positions.device)


def _setup_tracks_ad(setup: IntegralSetup) -> bool:
    """Return ``True`` when any basis exponent or contraction leaf tracks AD."""
    backend = setup.backend
    if backend is None:
        return False
    return any(
        t.requires_grad or is_functorch_tensor(t)
        for t in (*backend.alphas, *backend.coeffs)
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


def _outer_ad_active(inner_level: int, raw_pos_req: bool) -> bool:
    """Return ``True`` when an outer AD pass will differentiate ``backward``.

    ``grad(f)`` keeps its ``Grad`` interpreter on the stack during ``backward``,
    whereas ``jacrev(f)`` / ``vjp(f)`` pops its ``Grad`` interpreter after
    ``forward`` and runs ``vjp_fn`` under ``[Vmap]``. Checking
    ``ci.level() < inner_level`` detects outer ``Grad``/``Jvp`` transforms
    uniformly across ``jacrev(grad)`` and ``jacrev(jacrev)``.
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


def _max_vmap_batch_size(tensors: tuple[Tensor, ...]) -> int:
    """Return largest outermost ``vmap`` batch size across ``tensors``."""
    ft = getattr(torch._C, "_functorch", None)
    if ft is None:
        return 0
    max_b = 0
    for tensor in tensors:
        if ft.is_batchedtensor(tensor):
            unwrapped = ft.get_unwrapped(tensor)
            bdim = ft.maybe_get_bdim(tensor)
            max_b = max(max_b, int(unwrapped.shape[bdim]))
    return max_b


def _can_use_fast_integral_ad(setup: IntegralSetup, positions: Tensor) -> bool:
    """Return ``True`` when ``torch.func`` AD can use direct derivative rules."""
    if is_compiling() or positions.ndim != 2 or _setup_tracks_ad(setup):
        return False
    raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
    if raw_pos is None:
        return False
    ad_keys, _ = _functorch_ad_info()
    ft = torch._C._functorch
    if len(ad_keys) == 2 and ad_keys[1] == ft.TransformType.Grad:
        return not (torch.is_grad_enabled() and raw_pos.requires_grad)
    if len(ad_keys) == 1 and setup.driver_type == labels.INTDRIVER_LIBCINT:
        return True
    return False


def _contract_cached_1st_derivs(
    derivs: tuple[Tensor, Tensor | None, Tensor | None],
    nat: int,
    w_ovlp: Tensor,
    w_dip: Tensor | None,
    w_quad: Tensor | None,
) -> Tensor:
    """Contract ``(w_ovlp, w_dip, w_quad)`` with cached ``(ds, dd, dq)``."""
    ds, dd, dq = derivs
    dof = nat * 3
    nao = ds.shape[0]
    lead = w_ovlp.shape[:-2]
    grad = w_ovlp.reshape(*lead, nao * nao) @ ds.reshape(nao * nao, dof)
    if dd is not None and w_dip is not None:
        grad = grad + (
            w_dip.reshape(*lead, 3 * nao * nao) @ dd.reshape(3 * nao * nao, dof)
        )
    if dq is not None and w_quad is not None:
        grad = grad + (
            w_quad.reshape(*lead, 6 * nao * nao)
            @ dq.reshape(6 * nao * nao, dof)
        )
    return grad.reshape(*lead, nat, 3)


def _unwrap_detached(tensor: Tensor) -> Tensor:
    """Return a plain detached tensor stripped of functorch AD wrappers."""
    raw = unwrap_functorch_tensor(tensor, allow_vmap=False)
    return (tensor if raw is None else raw).detach()


class _DerivBox:
    """Opaque non-PyTree holder for detached 1st/2nd integral derivatives."""

    __slots__ = ("derivs", "hess")

    def __init__(self) -> None:
        self.derivs: tuple[Tensor, Tensor | None, Tensor | None] | None = None
        self.hess: Tensor | None = None


class _FastIntegralsGrad(torch.autograd.Function):
    """Differentiable 1st-order integral contraction with zero-vmap 2nd-order rule."""

    @staticmethod
    def forward(
        positions: Tensor,
        w_ovlp: Tensor,
        w_dip_t: Tensor,
        w_quad_t: Tensor,
        setup: IntegralSetup,
        has_dip: bool,
        has_quad: bool,
        box: _DerivBox,
    ) -> Tensor:
        pos_d = _unwrap_detached(positions)
        ws_d = _unwrap_detached(w_ovlp)
        wd_d = _unwrap_detached(w_dip_t) if has_dip else None
        wq_d = _unwrap_detached(w_quad_t) if has_quad else None
        if isinstance(setup.backend, PytorchIntegralSetup):
            wd_eff = wd_d if setup.intlevel >= labels.INTLEVEL_DIPOLE else None
            wq_raw = (
                _make_quadrupole_traceless(wq_d)
                if wq_d is not None
                and setup.intlevel >= labels.INTLEVEL_QUADRUPOLE
                else None
            )
            grad_pos, hess_pos = contract_pytorch_grad_and_hessian(
                setup.backend, pos_d, setup.intlevel, ws_d, wd_eff, wq_raw
            )
            box.hess = hess_pos.to(device=pos_d.device)
            return grad_pos.to(device=pos_d.device)
        grad_pos = contract_integral_gradients(setup, pos_d, ws_d, wd_d, wq_d)
        box.hess = contract_integral_hessian(setup, pos_d, ws_d, wd_d, wq_d)
        return grad_pos

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        (
            positions,
            w_ovlp,
            w_dip_t,
            w_quad_t,
            setup,
            has_dip,
            has_quad,
            box,
        ) = inputs
        if any(ctx.needs_input_grad[1:4]) and box.derivs is None:
            pos_d = _unwrap_detached(positions)
            _, _, _, ds, dd, dq = evaluate_integrals_with_derivatives(
                setup, pos_d
            )
            box.derivs = (ds, dd, dq)
        ctx.box = box
        ctx.has_dip = has_dip
        ctx.has_quad = has_quad
        ctx.nao = w_ovlp.shape[-1]
        ctx.dip_shape = w_dip_t.shape
        ctx.quad_shape = w_quad_t.shape

    @staticmethod
    def backward(ctx: Any, v_pos: Tensor) -> tuple[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        None,
        None,
        None,
        None,
    ]:
        hess_pos = ctx.box.hess
        assert hess_pos is not None
        nat = hess_pos.shape[0]
        dof = nat * 3
        lead = v_pos.shape[:-2]
        vf = v_pos.reshape(*lead, dof)
        d_pos = (vf @ hess_pos.reshape(dof, dof)).reshape_as(v_pos)

        dw_s: Tensor | None = None
        dw_d: Tensor | None = None
        dw_q: Tensor | None = None
        if any(ctx.needs_input_grad[1:4]):
            assert ctx.box.derivs is not None
            ds, dd, dq = ctx.box.derivs
            nao = ctx.nao
            if ctx.needs_input_grad[1]:
                dw_s = (vf @ ds.reshape(nao * nao, dof).mT).reshape(
                    *lead, nao, nao
                )
            if ctx.needs_input_grad[2] and ctx.has_dip and dd is not None:
                dw_d = (vf @ dd.reshape(3 * nao * nao, dof).mT).reshape(
                    *lead, 3, nao, nao
                )
            if ctx.needs_input_grad[3] and ctx.has_quad and dq is not None:
                dw_q = (vf @ dq.reshape(6 * nao * nao, dof).mT).reshape(
                    *lead, 6, nao, nao
                )
        return d_pos, dw_s, dw_d, dw_q, None, None, None, None

    @staticmethod
    def jvp(
        ctx: Any,
        d_pos: Tensor | None,
        dw_s: Tensor | None,
        dw_d: Tensor | None,
        dw_q: Tensor | None,
        *_unused: Any,
    ) -> Tensor:
        hess_pos = ctx.box.hess
        assert hess_pos is not None
        nat = hess_pos.shape[0]
        dof = nat * 3
        out: Tensor | None = None
        if d_pos is not None:
            df = d_pos.reshape(*d_pos.shape[:-2], dof)
            out = (df @ hess_pos.reshape(dof, dof).mT).reshape_as(d_pos)
        if dw_s is not None or dw_d is not None or dw_q is not None:
            assert ctx.box.derivs is not None
            ds, dd, dq = ctx.box.derivs
            nao = ctx.nao
            ref = (
                dw_s
                if dw_s is not None
                else (dw_d if dw_d is not None else dw_q)
            )
            assert ref is not None
            lead = ref.shape[:-2] if ref is dw_s else ref.shape[:-3]
            w_term = ref.new_zeros((*lead, dof))
            if dw_s is not None:
                w_term = w_term + (
                    dw_s.reshape(*lead, nao * nao) @ ds.reshape(nao * nao, dof)
                )
            if dw_d is not None and ctx.has_dip and dd is not None:
                w_term = w_term + (
                    dw_d.reshape(*lead, 3 * nao * nao)
                    @ dd.reshape(3 * nao * nao, dof)
                )
            if dw_q is not None and ctx.has_quad and dq is not None:
                w_term = w_term + (
                    dw_q.reshape(*lead, 6 * nao * nao)
                    @ dq.reshape(6 * nao * nao, dof)
                )
            w_term = w_term.reshape(*lead, nat, 3)
            out = w_term if out is None else (out + w_term)
        assert out is not None
        return out

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        positions: Tensor,
        w_ovlp: Tensor,
        w_dip_t: Tensor,
        w_quad_t: Tensor,
        setup: IntegralSetup,
        has_dip: bool,
        has_quad: bool,
        box: _DerivBox,
    ) -> tuple[Tensor, int | None]:
        if all(d is None for d in in_dims[:4]):
            out = _FastIntegralsGrad.apply(
                positions,
                w_ovlp,
                w_dip_t,
                w_quad_t,
                setup,
                has_dip,
                has_quad,
                box,
            )
            return out, None
        if in_dims[0] is None and info.batch_size == 1:
            ws_0 = (
                w_ovlp if in_dims[1] is None else w_ovlp.select(in_dims[1], 0)
            )
            wd_0 = (
                w_dip_t
                if (not has_dip or in_dims[2] is None)
                else w_dip_t.select(in_dims[2], 0)
            )
            wq_0 = (
                w_quad_t
                if (not has_quad or in_dims[3] is None)
                else w_quad_t.select(in_dims[3], 0)
            )
            out = _FastIntegralsGrad.apply(
                positions,
                ws_0,
                wd_0,
                wq_0,
                setup,
                has_dip,
                has_quad,
                box,
            )
            return out.unsqueeze(0), 0
        raise NotImplementedError("Batched primal inputs use pure evaluation.")


def _eval_moments_tuple(
    pos: Tensor, *, setup: IntegralSetup
) -> tuple[Tensor, ...]:
    """Evaluate active primal integral moments as a non-None tuple for VJP."""
    ovlp, dip, quad = _evaluate_integrals_primal(setup, pos)
    if dip is None:
        return (ovlp,)
    if quad is None:
        return (ovlp, dip)
    return (ovlp, dip, quad)


class _FastIntegrals(torch.autograd.Function):
    """Route 1st/2nd-order ``torch.func`` integral AD to fast contractions."""

    @staticmethod
    def forward(
        positions: Tensor,
        setup: IntegralSetup,
        need_1st_derivs: bool,
        inner_level: int,
        raw_pos_req: bool,
        box: _DerivBox,
    ) -> tuple[Tensor, ...]:
        pos_d = _unwrap_detached(positions)
        if need_1st_derivs:
            ovlp, dip, quad, ds, dd, dq = evaluate_integrals_with_derivatives(
                setup, pos_d
            )
            box.derivs = (ds, dd, dq)
        else:
            with disable_functorch(), torch.no_grad():
                ovlp, dip, quad = _evaluate_integrals_primal(setup, pos_d)
        if dip is None:
            return (ovlp,)
        if quad is None:
            return (ovlp, dip)
        return (ovlp, dip, quad)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
    ) -> None:
        positions, setup, _, inner_level, raw_pos_req, box = inputs
        ctx.save_for_backward(positions)
        ctx.setup = setup
        ctx.inner_level = inner_level
        ctx.raw_pos_req = raw_pos_req
        ctx.box = box

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Tensor, None, None, None, None, None]:
        (positions,) = ctx.saved_tensors
        w_ovlp = grad_outputs[0]
        w_dip = grad_outputs[1] if len(grad_outputs) >= 2 else None
        w_quad = grad_outputs[2] if len(grad_outputs) >= 3 else None

        if not _outer_ad_active(ctx.inner_level, ctx.raw_pos_req):
            if ctx.box.derivs is not None:
                grad_pos = _contract_cached_1st_derivs(
                    ctx.box.derivs,
                    positions.shape[-2],
                    w_ovlp,
                    w_dip,
                    w_quad,
                )
            else:
                grad_pos = contract_integral_gradients(
                    ctx.setup, positions, w_ovlp, w_dip, w_quad
                )
            return grad_pos, None, None, None, None, None

        if _max_vmap_batch_size(grad_outputs) > 1:
            fn = partial(_eval_moments_tuple, setup=ctx.setup)
            _, vjp_fn = torch.func.vjp(fn, positions)
            (grad_pos,) = vjp_fn(grad_outputs)
            return grad_pos, None, None, None, None, None

        w_dip_t = w_ovlp.new_empty((0,)) if w_dip is None else w_dip
        w_quad_t = w_ovlp.new_empty((0,)) if w_quad is None else w_quad
        grad_pos = _FastIntegralsGrad.apply(
            positions,
            w_ovlp,
            w_dip_t,
            w_quad_t,
            ctx.setup,
            w_dip is not None,
            w_quad is not None,
            ctx.box,
        )
        return grad_pos, None, None, None, None, None

    @staticmethod
    def jvp(ctx: Any, dpos: Tensor, *_unused: Any) -> tuple[Tensor, ...]:
        assert ctx.box.derivs is not None
        ds, dd, dq = ctx.box.derivs
        nao = ds.shape[0]
        dof = ds.shape[-1]
        lead = dpos.shape[:-2]
        df = dpos.reshape(*lead, dof)
        d_ovlp = (df @ ds.reshape(nao * nao, dof).mT).reshape(*lead, nao, nao)
        if dd is None:
            return (d_ovlp,)
        d_dip = (df @ dd.reshape(3 * nao * nao, dof).mT).reshape(
            *lead, 3, nao, nao
        )
        if dq is None:
            return (d_ovlp, d_dip)
        d_quad = (df @ dq.reshape(6 * nao * nao, dof).mT).reshape(
            *lead, 6, nao, nao
        )
        return (d_ovlp, d_dip, d_quad)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        positions: Tensor,
        setup: IntegralSetup,
        need_1st_derivs: bool,
        inner_level: int,
        raw_pos_req: bool,
        box: _DerivBox,
    ) -> tuple[tuple[Tensor, ...], tuple[int | None, ...]]:
        if in_dims[0] is None:
            out = _FastIntegrals.apply(
                positions,
                setup,
                need_1st_derivs,
                inner_level,
                raw_pos_req,
                box,
            )
            return out, tuple(None for _ in out)
        raise NotImplementedError("Batched positions use primal evaluation.")


def evaluate_integrals(
    setup: IntegralSetup,
    positions: Tensor,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """
    Evaluate the overlap and the multipole integrals for one geometry.

    Parameters
    ----------
    setup : IntegralSetup
        Backend setup from :func:`setup_integral_evaluation`.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).

    Returns
    -------
    tuple[Tensor, Tensor | None, Tensor | None]
        Normalized overlap ``(nao, nao)``, ket-centered dipole
        ``(3, nao, nao)`` and ket-centered traceless quadrupole
        ``(6, nao, nao)`` on the device of ``positions``. Moments above
        ``setup.intlevel`` are ``None``.
    """
    if _can_use_fast_integral_ad(setup, positions):
        ad_keys, inner_level = _functorch_ad_info()
        raw_pos = unwrap_functorch_tensor(positions, allow_vmap=False)
        assert raw_pos is not None
        ft = torch._C._functorch
        # Precompute 1st derivatives in forward when JVP or 1st-order libcint
        # jacrev/jacfwd may run backward/jvp under Vmap.
        need_1st = len(ad_keys) == 1 or (ft.TransformType.Jvp in ad_keys)
        out = _FastIntegrals.apply(
            positions,
            setup,
            need_1st,
            inner_level,
            bool(raw_pos.requires_grad),
            _DerivBox(),
        )
        ovlp = out[0]
        dip = out[1] if len(out) >= 2 else None
        quad = out[2] if len(out) >= 3 else None
        return ovlp, dip, quad

    return _evaluate_integrals_primal(setup, positions)
