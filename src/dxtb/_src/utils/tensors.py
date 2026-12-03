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
Utility: Tensor Ops
===================

Collection of utility functions for matrices/tensors.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from tad_mctc.autograd.checks import is_gradtracking
from tad_mctc.tools.compile import is_compiling
from torch.utils._pytree import tree_leaves

try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode
except ImportError:  # pragma: no cover
    _get_current_dispatch_mode = None  # type: ignore[assignment]

from dxtb._src.typing import Tensor

__all__ = [
    "disable_functorch",
    "has_batched_jvp",
    "has_functorch_ad",
    "has_functorch_interpreter",
    "inputs_track_derivatives",
    "is_batched",
    "normalize_device",
    "structure_charge",
    "t2int",
    "tensor_id",
    "tracks_derivatives",
    "unwrap_functorch_tensor",
    "unwrap_if_dead",
]


def has_functorch_interpreter() -> bool:
    """Return ``True`` when any ``torch.func`` interpreter layer is active."""
    ft = getattr(torch._C, "_functorch", None)
    peek = getattr(ft, "peek_interpreter_stack", None)
    return peek is not None and peek() is not None


def has_batched_jvp() -> bool:
    """Return ``True`` when both ``vmap`` and ``jvp`` layers are active.

    This is the signature of multi-tangent forward-mode transforms such as
    ``torch.func.jacfwd`` (including ``jacfwd(grad(...))``), where compressing
    local pair Jacobians avoids ``O(3N)`` tangent broadcasts.
    """
    ft = getattr(torch._C, "_functorch", None)
    if ft is None or not hasattr(ft, "get_interpreter_stack"):
        return False
    stack = ft.get_interpreter_stack()
    if not stack:
        return False
    keys = {ci.key() for ci in stack}
    return ft.TransformType.Jvp in keys and ft.TransformType.Vmap in keys


def has_functorch_ad() -> bool:
    """Return ``True`` when an outer ``torch.func`` AD interpreter is active."""
    if is_compiling():
        return True
    ft = getattr(torch._C, "_functorch", None)
    if ft is None or not hasattr(ft, "get_interpreter_stack"):
        return False
    stack = ft.get_interpreter_stack()
    if stack is None:
        return False
    ad_types = (ft.TransformType.Grad, ft.TransformType.Jvp)
    return any(ci.key() in ad_types for ci in stack)


def unwrap_if_dead(tensor: Tensor) -> Tensor:
    """Strip expired functorch wrappers from a saved tensor inside ``backward``."""
    ft = getattr(torch._C, "_functorch", None)
    fn = getattr(ft, "unwrap_if_dead", None)
    if fn is None:
        return tensor
    return fn(tensor)


def tracks_derivatives(tensor: Tensor) -> bool:
    """Return ``True`` if ``tensor`` carries active reverse AD or a live JVP tangent.

    Distinguishes live top-level ``Jvp`` tangents from empty ``tangent=None``
    wrappers that PyTorch's ``jacfwd`` attaches to constant tensors, while
    conservatively returning ``True`` for outer ``Jvp`` levels below another
    transform or under ``torch.compile``.
    """
    if not tensor.is_floating_point():
        return False
    if is_compiling():
        return True
    if torch.is_grad_enabled() and tensor.requires_grad:
        return True
    ft = getattr(torch._C, "_functorch", None)
    if ft is None:
        return torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    raw_stack = ft.get_interpreter_stack()
    stack = (
        {} if raw_stack is None else {ci.level(): ci.key() for ci in raw_stack}
    )
    top_lvl = max(stack) if stack else -1
    cur = unwrap_if_dead(tensor)
    for _ in range(16):
        if ft.is_batchedtensor(cur):
            cur = unwrap_if_dead(ft.get_unwrapped(cur))
            continue
        if torch.is_grad_enabled() and cur.requires_grad:
            return True
        lvl = ft.maybe_get_level(cur)
        if lvl == -1:
            return (
                torch.autograd.forward_ad.unpack_dual(cur).tangent is not None
            )
        kind = stack.get(lvl)
        if kind == ft.TransformType.Jvp:
            # Top-level Jvp layers wrap constant tensors with tangent=None;
            # outer Jvp layers below another transform are kept conservatively.
            if (
                lvl != top_lvl
                or torch.autograd.forward_ad.unpack_dual(cur).tangent
                is not None
            ):
                return True
        elif not ft.is_functorch_wrapped_tensor(cur):
            return False
        cur = unwrap_if_dead(ft.get_unwrapped(cur))
    return True


def inputs_track_derivatives(inputs: Any) -> bool:
    """Return ``True`` if any floating tensor leaf of ``inputs`` tracks AD."""
    return any(
        isinstance(leaf, Tensor) and tracks_derivatives(leaf)
        for leaf in tree_leaves(inputs)
    )


def disable_functorch() -> AbstractContextManager[Any]:
    """Return a context manager disabling ``torch.func`` dispatch if supported.

    Standard ``torch.no_grad()`` and ``Tensor.detach()`` only suspend
    PyTorch's autograd tape, not active ``torch.func`` interpreter layers
    (``jvp``, ``vjp``, ``jacfwd``, ``jacrev``, ``vmap``). When executing
    strictly primal or structural host operations on already-unwrapped
    ``torch.Tensor`` instances, ``torch._C._DisableFuncTorch()`` prevents
    the active functorch interpreter stack from intercepting those calls.
    Falls back to a no-op context manager if the private C++ binding is
    absent.
    """
    ctx_cls = getattr(torch._C, "_DisableFuncTorch", None)
    if callable(ctx_cls):
        return ctx_cls()
    return nullcontext()


def unwrap_functorch_tensor(
    tensor: Tensor, *, allow_vmap: bool = False
) -> Tensor | None:
    """Unwrap ``torch.func`` tensor wrappers to a plain ``torch.Tensor``.

    Parameters
    ----------
    tensor : Tensor
        Input tensor that may be wrapped by ``GradTrackingTensor``
        (``jvp``, ``vjp``, ``jacfwd``, ``jacrev``, ``grad``),
        ``BatchedTensor`` (``vmap``), or ``FunctionalTensor``.
    allow_vmap : bool, optional
        If ``False`` (default), returns ``None`` whenever a
        ``BatchedTensor`` layer is encountered so ``vmap`` batching remains
        on the wrapped path. If ``True``, also unwraps ``BatchedTensor``
        layers to expose the underlying storage tensor across all lanes
        (used only for non-differentiable host schedule bounds).
        ``FunctionalTensor`` layers are always rejected regardless of
        ``allow_vmap``.

    Returns
    -------
    Tensor | None
        The unwrapped plain ``torch.Tensor``, or ``None`` when compiling,
        tracing, inside a Python dispatch mode, carrying a
        ``__torch_function__`` override, encountering ``FunctionalTensor``
        or a disallowed ``BatchedTensor``, exceeding the 16-layer peel
        bound, or if private ``torch._C._functorch`` bindings are
        unavailable.
    """
    try:
        if (
            is_compiling()
            or torch.jit.is_tracing()
            or (
                _get_current_dispatch_mode is not None
                and _get_current_dispatch_mode() is not None
            )
            or torch.overrides.has_torch_function_unary(tensor)
        ):
            return None
        if not callable(getattr(torch._C, "_DisableFuncTorch", None)):
            return None
        ft = getattr(torch._C, "_functorch", None)
        if ft is None:
            return None
        raw = tensor
        for _ in range(16):
            if ft.is_functionaltensor(raw):
                return None
            if ft.is_batchedtensor(raw):
                if not allow_vmap:
                    return None
                raw = ft.get_unwrapped(raw)
                continue
            if ft.is_gradtrackingtensor(raw):
                raw = ft.get_unwrapped(raw)
                continue
            break
        if ft.is_functorch_wrapped_tensor(raw):
            return None
    except AttributeError:
        return None
    return raw if type(raw) is Tensor else None


def t2int(x: Tensor) -> int:
    """
    Convert tensor to int.

    Parameters
    ----------
    x : Tensor
        Tensor to convert.

    Returns
    -------
    int
        Integer value of the tensor.
    """
    return int(x.item())


def is_batched(x: Tensor) -> bool:
    """
    Check if the tensor is a ``vmap`` batched tensor (only the outermost
    functorch layer). Formerly provided by ``tad_mctc.autograd.checks``.
    """
    return torch._C._functorch.is_batchedtensor(x)


def structure_charge(charge: Tensor, numbers: Tensor) -> Tensor:
    """
    Shape the total charge as ``tad_mctc.Structure`` expects it: a scalar or
    one value per system, i.e., ``numbers.shape[:-1]``. dxtb passes the charge
    of a batch as ``(nbatch, 1)``.
    """
    if charge.ndim >= numbers.ndim:
        return charge.reshape(numbers.shape[:-1])
    return charge


def tensor_id(x: Tensor) -> str:
    """
    Generate an identifier for a tensor based on its data pointer and version.
    """
    grad = int(x.requires_grad)
    v = x._version
    dtype = x.dtype

    # Data pointer easily accessible without functorch
    if not is_gradtracking(x):
        return f"tensor(ptr={x.data_ptr()},v={v},grad={grad},dtype={dtype})"

    # functorch dual tensors have no storage
    if is_batched(x):
        return f"batched_tensor(id={id(x)},v={v},grad={grad},dtype={dtype})"

    # Peel off gradtracking layers to get to the underlying tensor
    while is_gradtracking(x):
        x = torch._C._functorch.get_unwrapped(x)

        if is_batched(x):
            return f"batched_tensor(id={id(x)},v={v},grad={grad},dtype={dtype})"

    return f"tensor(ptr={x.data_ptr()},v={v},grad={grad},dtype={dtype})"


def normalize_device(
    device: torch.device | str | int | None,
) -> torch.device | None:
    """
    Convert a device specification to the :class:`torch.device` that tensors
    created on it report.

    Strings (``"cpu"``) and CUDA devices without index (``"cuda"``) do not
    compare equal to ``tensor.device`` (``torch.device("cpu")``,
    ``torch.device("cuda:0")``), which made device checks fail.

    Parameters
    ----------
    device : torch.device | str | int | None
        Device specification. ``None`` is returned unchanged.

    Returns
    -------
    torch.device | None
        Normalized device (an invalid specification is returned unchanged).
    """
    if device is None:
        return None

    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError):
        # invalid specification: leave it to the caller's device check
        return device  # type: ignore[return-value]

    if dev.type == "cuda" and dev.index is None:
        index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        dev = torch.device("cuda", index)
    return dev
