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
"""Finite-difference reference calculator backed by ``BatchPlan``."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, wraps
from typing import TypeVar, cast

import torch

from dxtb import OutputHandler
from dxtb._src.calculators.properties import functional as _fn
from dxtb._src.constants import defaults
from dxtb._src.typing import Any, Tensor

from ..properties import vibration as vib
from .autograd import Scalar, _require_field_grad
from .energy import (
    DERIVATIVE_PROPERTIES,
    PROPERTY_METHODS,
    EnergyCalculator,
    check_singlepoint_options,
)

__all__ = ["NumericalCalculator"]

_F = TypeVar("_F", bound=Callable[..., Any])


def _numerical(func: _F) -> _F:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with torch.no_grad():
            return func(*args, **kwargs)

    return cast(_F, wrapper)


def _fd_pos(
    pos: Tensor,
    nat: int,
    h: float | int,
    fn: Callable[[Tensor], Tensor],
    mid: tuple[int, ...],
    dd: dict[str, Any],
) -> Tensor:
    out = torch.zeros((*pos.shape[:-2], *mid, nat, 3), **dd)
    w = pos.detach().clone()
    with OutputHandler.with_verbosity(0):
        for i in range(nat):
            for j in range(3):
                w[..., i, j] += h
                gr = fn(w)
                w[..., i, j] -= 2 * h
                gl = fn(w)
                w[..., i, j] += h
                out[..., i, j] = 0.5 * (gr - gl) / h
    return out


def _fd_field(
    field: Tensor,
    lead: tuple[int, ...],
    h: float | int,
    fn: Callable[..., Tensor],
    mid: tuple[int, ...],
    dd: dict[str, Any],
) -> Tensor:
    out = torch.zeros((*lead, *mid, 3), **dd)
    with OutputHandler.with_verbosity(0):
        for i in range(3):
            d = torch.zeros_like(field)
            d[..., i] = 1.0
            out[..., i] = (
                0.5 * (fn(field=field + h * d) - fn(field=field - h * d)) / h
            )
    return out


class NumericalCalculator(EnergyCalculator):
    """Calculator providing finite-difference molecular properties."""

    implemented_properties = (
        EnergyCalculator.implemented_properties + DERIVATIVE_PROPERTIES
    )

    def _f0(self, field: Tensor | None) -> Tensor:
        if field is None:
            return torch.zeros((*self.numbers.shape[:-1], 3), **self.dd)
        if not isinstance(field, Tensor):
            raise TypeError(
                f"field must be a Tensor or None, not {type(field).__name__}."
            )
        return field

    @_numerical
    def forces_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Numerically calculate nuclear forces ``-dE/dR`` of shape ``(..., nat, 3)``."""
        kwargs.pop("linebreak", None)
        check_singlepoint_options(kwargs, "forces_numerical")
        fn = partial(
            self.energy,
            chrg=chrg,
            spin=spin,
            field=field,
            field_grad=field_grad,
            **kwargs,
        )
        return -_fd_pos(
            positions, self._plan.max_nat, step_size, fn, (), self.dd
        )

    @_numerical
    def hessian_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        matrix: bool = False,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate Hessian ``d^2E/dR^2`` for 1D or 2D batches."""
        nat = self._plan.max_nat
        forces_fn = getattr(self, "forces", None)
        if callable(forces_fn):
            fn = partial(
                forces_fn,
                chrg=chrg,
                spin=spin,
                field=field,
                field_grad=field_grad,
            )
        else:
            fn = partial(
                self.forces_numerical,
                chrg=chrg,
                spin=spin,
                step_size=step_size,
                field=field,
                field_grad=field_grad,
            )
        h = -_fd_pos(positions, nat, step_size, fn, (nat, 3), self.dd)
        return (
            h.reshape(*positions.shape[:-2], 3 * nat, 3 * nat) if matrix else h
        )

    @_numerical
    def vibration_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        project_translational: bool = True,
        project_rotational: bool = True,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> vib.VibResult:
        """Perform vibrational analysis via numerical Hessian for 1D or 2D batches."""
        h = self.hessian_numerical(
            positions, chrg, spin, step_size, False, field, field_grad
        )
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        return _fn.batch_vibration_from_hessian(self._plan, positions, h, **pkw)

    @_numerical
    def dipole_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate electric dipole moment ``-dE/dF`` of shape ``(..., 3)``."""
        fn = partial(self.energy, positions, chrg, spin, field_grad=field_grad)
        return -_fd_field(
            self._f0(field), self.numbers.shape[:-1], step_size, fn, (), self.dd
        )

    @_numerical
    def quadrupole_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field_grad: Tensor | None = None,
        field: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate packed quadrupole ``-3 dE/dG`` of shape ``(..., 6)``."""
        _require_field_grad(field_grad)
        assert field_grad is not None
        out = torch.zeros((*self.numbers.shape[:-1], 6), **self.dd)
        rows, cols = torch.tril_indices(3, 3).unbind()
        with OutputHandler.with_verbosity(0):
            for k, (i, j) in enumerate(zip(rows.tolist(), cols.tolist())):
                d = torch.zeros_like(field_grad)
                d[..., i, j] = 1.0
                gr = self.energy(
                    positions, chrg, spin, field, field_grad + step_size * d
                )
                gl = self.energy(
                    positions, chrg, spin, field, field_grad - step_size * d
                )
                out[..., k] = 0.5 * (gr - gl) / step_size
        return -3.0 * out

    @_numerical
    def dipole_deriv_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Numerically calculate dipole derivative ``d(mu)/dR`` of shape ``(..., 3, nat, 3)``."""
        check_singlepoint_options(kwargs, "dipole_deriv_numerical")
        fn = partial(
            self.dipole_numerical,
            chrg=chrg,
            spin=spin,
            step_size=step_size,
            field=self._f0(field),
            field_grad=field_grad,
        )
        return _fd_pos(
            positions, self._plan.max_nat, step_size, fn, (3,), self.dd
        )

    dipole_derivatives_numerical = dipole_deriv_numerical

    @_numerical
    def polarizability_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate static polarizability ``d(mu)/dF`` of shape ``(..., 3, 3)``."""
        fn = partial(
            self.dipole_numerical,
            positions,
            chrg,
            spin,
            step_size=step_size,
            field_grad=field_grad,
        )
        return _fd_field(
            self._f0(field),
            self.numbers.shape[:-1],
            step_size,
            fn,
            (3,),
            self.dd,
        )

    @_numerical
    def pol_deriv_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = 2e-4,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate polarizability derivative ``d(alpha)/dR``."""
        fn = partial(
            self.polarizability_numerical,
            chrg=chrg,
            spin=spin,
            step_size=step_size,
            field=self._f0(field),
            field_grad=field_grad,
        )
        return _fd_pos(
            positions, self._plan.max_nat, step_size, fn, (3, 3), self.dd
        )

    polarizability_derivatives_numerical = pol_deriv_numerical

    @_numerical
    def hyperpolarizability_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = 2e-4,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Tensor:
        """Numerically calculate hyperpolarizability ``d(alpha)/dF`` of shape ``(..., 3, 3, 3)``."""
        fn = partial(
            self.polarizability_numerical,
            positions,
            chrg,
            spin,
            step_size=step_size,
            field_grad=field_grad,
        )
        return _fd_field(
            self._f0(field),
            self.numbers.shape[:-1],
            step_size,
            fn,
            (3, 3),
            self.dd,
        )

    @_numerical
    def ir_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> vib.IRResult:
        """Numerically calculate IR frequencies and intensities for 1D or 2D batches."""
        vr = self.vibration_numerical(
            positions, chrg, spin, step_size, field=field, field_grad=field_grad
        )
        dmu = self.dipole_deriv_numerical(
            positions, chrg, spin, step_size, self._f0(field), field_grad
        )
        return _fn.batch_ir_from_tensors(self._plan, vr, dmu)

    @_numerical
    def raman_numerical(
        self,
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        step_size: int | float = defaults.STEP_SIZE,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> vib.RamanResult:
        """Numerically calculate Raman frequencies, intensities, and depolarization ratios."""
        vr = self.vibration_numerical(
            positions, chrg, spin, step_size, field=field, field_grad=field_grad
        )
        ps = 2e-4 if step_size == defaults.STEP_SIZE else step_size
        da = self.pol_deriv_numerical(
            positions, chrg, spin, ps, self._f0(field), field_grad
        )
        return _fn.batch_raman_from_tensors(self._plan, vr, da)

    def _calculate_methods(self, properties: list[str]) -> list[str]:
        req = set(properties)
        return [
            f"{name}_numerical"
            for names, name in PROPERTY_METHODS
            if req & names
        ]

    def calculate(
        self,
        properties: list[str],
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Calculate requested properties via finite differences and return them."""
        vals = super().calculate(properties, positions, chrg, spin, **kwargs)
        return self._dispatch_derivative_properties(
            vals, properties, positions, chrg, spin, kwargs, suffix="_numerical"
        )
