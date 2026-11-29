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
"""Canonical ``torch.func`` property calculator backed by ``BatchPlan``."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch

from dxtb import OutputHandler, timer
from dxtb._src.calculators.batch import (
    evaluate_batch_plan,
    normalize_batch_inputs,
)
from dxtb._src.calculators.properties import functional as _fn
from dxtb._src.constants import defaults
from dxtb._src.typing import Any, Tensor
from dxtb._src.utils.tensors import has_functorch_ad

from ..properties.vibration import IRResult, RamanResult, VibResult
from .energy import (
    DERIVATIVE_PROPERTIES,
    PROPERTY_METHODS,
    EnergyCalculator,
    check_singlepoint_options,
)

__all__ = ["AutogradCalculator"]

Scalar = Tensor | float | int


def _require_field_grad(field_grad: Any) -> None:
    if field_grad is None:
        raise RuntimeError(
            "An electric field gradient is required; pass field_grad=."
        )
    if not isinstance(field_grad, Tensor):
        raise TypeError(
            f"field_grad must be a Tensor or None, not {type(field_grad).__name__}."
        )


class AutogradCalculator(EnergyCalculator):
    """Calculator evaluating analytical and response properties via ``torch.func``."""

    implemented_properties = (
        EnergyCalculator.implemented_properties + DERIVATIVE_PROPERTIES
    )

    def _f0(self, field: Tensor | None) -> Tensor:
        return torch.zeros(3, **self.dd) if field is None else field

    def _eval(
        self,
        kernel: Callable[..., Tensor],
        pos: Tensor,
        chrg: Scalar,
        spin: Scalar | None,
        field: Tensor | None,
        fgrad: Tensor | None,
        *,
        axes: tuple[int, ...] = (),
        graph: bool = True,
        kw: dict[str, Any] | None = None,
    ) -> Tensor:
        old = timer.cuda_sync
        if kw and "cuda_sync_in_scf" in kw:
            timer.cuda_sync = bool(kw["cuda_sync_in_scf"])
        keep_grad = (graph and torch.is_grad_enabled()) or has_functorch_ad()
        ctx = contextlib.nullcontext() if keep_grad else torch.no_grad()
        try:
            with ctx:
                plan = self._active_plan()
                norm = normalize_batch_inputs(
                    plan, pos, chrg, spin, field, fgrad
                )
                out = evaluate_batch_plan(plan, kernel, *norm, atom_axes=axes)
        finally:
            timer.cuda_sync = old
        self._ncalcs += 1
        return out.contiguous()

    def forces(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        *,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        create_graph: bool = False,
        retain_graph: bool | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Calculate nuclear forces ``-dE/dR`` of shape ``(..., nat, 3)``."""
        del retain_graph
        check_singlepoint_options(kwargs, "forces")
        OutputHandler.write_stdout("\nForces\n------\n", v=5)
        timer.start("Forces")
        try:
            return self._eval(
                _fn.system_forces,
                positions,
                chrg,
                spin,
                field,
                field_grad,
                axes=(0,),
                graph=bool(create_graph),
                kw=kwargs,
            )
        finally:
            timer.stop("Forces")

    def hessian(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        *,
        matrix: bool = False,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        create_graph: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Calculate nuclear Hessian ``d^2E/dR^2`` of shape ``(..., nat, 3, nat, 3)``."""
        check_singlepoint_options(kwargs, "hessian")
        h = self._eval(
            _fn.system_hessian,
            positions,
            chrg,
            spin,
            field,
            field_grad,
            axes=(0, 2),
            graph=bool(create_graph),
            kw=kwargs,
        )
        dof = 3 * self._plan.max_nat
        return h.reshape(*h.shape[:-4], dof, dof) if matrix else h

    def vibration(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        *,
        project_translational: bool = True,
        project_rotational: bool = True,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> VibResult:
        """Perform vibrational analysis for 1D or right-padded 2D structures."""
        check_singlepoint_options(kwargs, "vibration")
        h = self.hessian(
            positions,
            chrg,
            spin,
            matrix=False,
            field=field,
            field_grad=field_grad,
            **kwargs,
        )
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        return _fn.batch_vibration_from_hessian(self._plan, positions, h, **pkw)

    def dipole(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Calculate electric dipole moment ``-dE/dF`` of shape ``(..., 3)``."""
        return self._eval(
            _fn.system_dipole,
            positions,
            chrg,
            spin,
            self._f0(field),
            field_grad,
        )

    def quadrupole(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field_grad: Tensor | None = None,
        field: Tensor | None = None,
    ) -> Tensor:
        """Calculate packed quadrupole moment ``-3 dE/dG`` of shape ``(..., 6)``."""
        _require_field_grad(field_grad)
        return self._eval(
            _fn.system_quadrupole, positions, chrg, spin, field, field_grad
        )

    def dipole_deriv(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        *,
        create_graph: bool = True,
        **kwargs: Any,
    ) -> Tensor:
        """Calculate Cartesian dipole derivative ``d(mu)/dR`` of shape ``(..., 3, nat, 3)``."""
        check_singlepoint_options(kwargs, "dipole_deriv")
        return self._eval(
            _fn.system_dipole_deriv,
            positions,
            chrg,
            spin,
            self._f0(field),
            field_grad,
            axes=(1,),
            graph=bool(create_graph),
            kw=kwargs,
        )

    dipole_derivatives = dipole_deriv

    def polarizability(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Calculate static polarizability ``-d^2E/dF^2`` of shape ``(..., 3, 3)``."""
        return self._eval(
            _fn.system_polarizability,
            positions,
            chrg,
            spin,
            self._f0(field),
            field_grad,
        )

    def pol_deriv(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        *,
        create_graph: bool = True,
        **kwargs: Any,
    ) -> Tensor:
        """Calculate polarizability derivative ``d(alpha)/dR`` of shape ``(..., 3, 3, nat, 3)``."""
        check_singlepoint_options(kwargs, "pol_deriv")
        f = self._f0(field)
        return self._eval(
            _fn.system_pol_deriv,
            positions,
            chrg,
            spin,
            f,
            field_grad,
            axes=(2,),
            graph=bool(create_graph),
            kw=kwargs,
        )

    polarizability_derivatives = pol_deriv

    def hyperpolarizability(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        *,
        create_graph: bool = True,
    ) -> Tensor:
        """Calculate static hyperpolarizability ``-d^3E/dF^3`` of shape ``(..., 3, 3, 3)``."""
        f = self._f0(field)
        return self._eval(
            _fn.system_hyperpolarizability,
            positions,
            chrg,
            spin,
            f,
            field_grad,
            graph=bool(create_graph),
        )

    def ir(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        *,
        project_translational: bool = True,
        project_rotational: bool = True,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> IRResult:
        """Calculate IR frequencies and intensities for 1D or 2D batches."""
        check_singlepoint_options(kwargs, "ir")
        OutputHandler.write_stdout("\nIR Spectrum\n-----------", v=4)
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        vr = self.vibration(
            positions,
            chrg,
            spin,
            field=field,
            field_grad=field_grad,
            **pkw,
            **kwargs,
        )
        dmu = self.dipole_deriv(
            positions,
            chrg,
            spin,
            self._f0(field),
            field_grad,
            create_graph=False,
            **kwargs,
        )
        return _fn.batch_ir_from_tensors(self._plan, vr, dmu)

    def raman(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        *,
        project_translational: bool = True,
        project_rotational: bool = True,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> RamanResult:
        """Calculate Raman frequencies, intensities, and depolarization ratios."""
        check_singlepoint_options(kwargs, "raman")
        OutputHandler.write_stdout("\nRaman Spectrum\n--------------", v=4)
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        vr = self.vibration(
            positions,
            chrg,
            spin,
            field=field,
            field_grad=field_grad,
            **pkw,
            **kwargs,
        )
        da = self.pol_deriv(
            positions,
            chrg,
            spin,
            self._f0(field),
            field_grad,
            create_graph=False,
            **kwargs,
        )
        return _fn.batch_raman_from_tensors(self._plan, vr, da)

    def _calculate_methods(self, properties: list[str]) -> list[str]:
        req = set(properties)
        return [name for names, name in PROPERTY_METHODS if req & names]

    def calculate(
        self,
        properties: list[str],
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Calculate requested properties via ``torch.func`` and return them."""
        vals = EnergyCalculator.calculate(
            self, properties, positions, chrg, spin, **kwargs
        )
        return self._dispatch_derivative_properties(
            vals, properties, positions, chrg, spin, kwargs, suffix=""
        )
