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
"""Implicit fixed-point attachment over PyTree-flattened ``SCFInputs(Node)``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from tad_mctc.storch.implicit import implicit_fixed_point
from torch.utils import _pytree as pytree

from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.typing import Any, Tensor

from .data import (
    PotentialLayout,
    SCFInputs,
    SCFStep,
    pack_potential,
    potential_layout,
    unpack_potential,
)
from .map import evaluate_potential, potential_from_charges, potential_map
from .spectral import (
    inputs_track_derivatives,
    stop_gradient,
    stop_gradient_tree,
)

__all__ = ["attach_potential_root", "flatten_scf_inputs", "implicit_root"]

RawMap = Callable[..., Tensor]
_LINEAR_SOLVE_RTOL = 1.0e-10
_LINEAR_SOLVE_ATOL = 1.0e-12


def implicit_root(
    root_x: Tensor,
    *parameters: Any,
    raw_map: RawMap,
    rtol: float = _LINEAR_SOLVE_RTOL,
    atol: float = _LINEAR_SOLVE_ATOL,
    maxiter: int | None = None,
) -> Tensor:
    """Attach Krylov implicit fixed-point differentiation at ``root_x``."""
    eff_atol = max(atol, 10.0 * torch.finfo(root_x.dtype).eps)
    return implicit_fixed_point(
        raw_map,
        stop_gradient(root_x),
        *parameters,
        method="bicgstab",
        rtol=rtol,
        atol=eff_atol,
        maxiter=maxiter,
    )


def flatten_scf_inputs(
    inputs: SCFInputs,
) -> tuple[tuple[Any, ...], pytree.TreeSpec]:
    """Flatten ``inputs`` into contiguous floating leaves and a ``TreeSpec``."""
    leaves, spec = pytree.tree_flatten(inputs)
    cloned = tuple(
        (
            leaf.contiguous().clone()
            if isinstance(leaf, Tensor) and leaf.is_floating_point()
            else leaf
        )
        for leaf in leaves
    )
    return cloned, spec


@dataclass(frozen=True)
class _ImplicitPotentialMap:
    """Callable wrapper reconstructing ``SCFInputs`` inside ``implicit_fixed_point``."""

    spec: pytree.TreeSpec
    layout: PotentialLayout

    def evaluate(self, x: Tensor, *parameters: Any) -> SCFStep:
        """Evaluate the full ``SCFStep`` for ``x`` and flattened ``parameters``."""
        return potential_map(
            x, pytree.tree_unflatten(parameters, self.spec), self.layout
        )

    def __call__(self, x: Tensor, *parameters: Any) -> Tensor:
        """Return the mapped packed potential tensor ``F(x, parameters)``."""
        return potential_map(
            x,
            pytree.tree_unflatten(parameters, self.spec),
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
    """Evaluate the converged root with fast primal singlepoint or implicit AD."""
    if not inputs_track_derivatives(inputs):
        pot_root = potential_from_charges(converged_charges, inputs)
        step = evaluate_potential(pot_root, inputs, primal=True)
        return potential_from_charges(step.charges, inputs), step

    pot_root = potential_from_charges(
        stop_gradient_tree(converged_charges), stop_gradient_tree(inputs)
    )
    layout = potential_layout(pot_root)
    root_v = stop_gradient(pack_potential(pot_root, layout))
    params, spec = flatten_scf_inputs(inputs)
    attached = implicit_root(
        root_v,
        *params,
        raw_map=_ImplicitPotentialMap(spec, layout),
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
    )
    step = evaluate_potential(unpack_potential(attached, layout), inputs)
    return potential_from_charges(step.charges, inputs), step
