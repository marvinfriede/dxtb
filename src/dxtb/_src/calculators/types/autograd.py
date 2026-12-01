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
Calculators: Autograd
=====================

Calculator for the extended tight-binding Method evaluating analytical and
response properties via :mod:`torch.func` and variational response.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch
from tad_mctc.exceptions import DeviceError, DtypeError

from dxtb import OutputHandler, timer
from dxtb._src.calculators.batch import evaluate_batch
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


def _check_real_tensor(
    name: str,
    val: Any,
    dev: torch.device,
    dt: torch.dtype,
    *,
    optional: bool = False,
) -> None:
    if optional and val is None:
        return
    if not isinstance(val, Tensor):
        exp = "Tensor or None" if optional else "torch.Tensor"
        raise TypeError(f"{name} must be a {exp}, not {type(val).__name__}.")
    if val.dtype is torch.bool or val.is_complex():
        raise TypeError(
            f"{name} must be a real floating tensor, got '{val.dtype}'."
        )
    if val.device != dev:
        raise DeviceError(
            f"Device mismatch: expected '{dev}', got '{val.device}' for {name}."
        )
    if val.dtype != dt:
        raise DtypeError(
            f"Dtype mismatch: expected '{dt}', got '{val.dtype}' for {name}."
        )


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
    """
    Parametrized calculator defining the extended tight-binding Method.

    This class provides molecular properties and vibrational spectra via
    automatic differentiation and variational SCF response.
    """

    # Names of implemented methods of the Calculator.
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
        _check_real_tensor("positions", pos, self.device, self.dtype)
        _check_real_tensor(
            "field", field, self.device, self.dtype, optional=True
        )
        _check_real_tensor(
            "field_grad", fgrad, self.device, self.dtype, optional=True
        )
        old = timer.cuda_sync
        if kw and "cuda_sync_in_scf" in kw:
            timer.cuda_sync = bool(kw["cuda_sync_in_scf"])
        keep_grad = (graph and torch.is_grad_enabled()) or has_functorch_ad()
        ctx = contextlib.nullcontext() if keep_grad else torch.no_grad()
        try:
            with ctx:
                plan = self._active_plan()
                out = evaluate_batch(
                    plan, kernel, pos, chrg, spin, field, fgrad, atom_axes=axes
                )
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
        r"""
        Calculate the nuclear forces :math:`f` via AD.

        .. math::

            f = -\dfrac{\partial E}{\partial R}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        create_graph : bool, optional
            If ``True``, graph of the derivative will be constructed, allowing
            to compute higher-order derivative products. Defaults to ``False``.
        retain_graph : bool | None, optional
            Whether to retain the computation graph (ignored by functional
            ``torch.func`` evaluation). Defaults to ``None``.

        Returns
        -------
        Tensor
            Atomic forces of shape ``(..., nat, 3)``.
        """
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
        r"""
        Calculate the nuclear Hessian :math:`H` via AD.

        .. math::

            H = \dfrac{\partial^2 E}{\partial R^2}
              = -\dfrac{\partial f}{\partial R}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        matrix : bool, optional
            Whether to reshape the Hessian to a 2D matrix of shape
            ``(..., nat*3, nat*3)``. Defaults to ``False``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        create_graph : bool, optional
            If ``True``, retain higher-order derivative graph. Defaults to
            ``False``.

        Returns
        -------
        Tensor
            Hessian of shape ``(..., nat, 3, nat, 3)`` or
            ``(..., nat*3, nat*3)``.
        """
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
        # reshape (..., nat, 3, nat, 3) to (..., nat*3, nat*3) when requested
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
        """
        Perform vibrational analysis. This calculates the Hessian matrix and
        diagonalizes the mass-weighted Hessian to obtain the vibrational
        frequencies and normal modes.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        project_translational : bool, optional
            Project out translational modes. Defaults to ``True``.
        project_rotational : bool, optional
            Project out rotational modes. Defaults to ``True``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.

        Returns
        -------
        VibResult
            Result container with vibrational frequencies (shape:
            ``(..., nfreqs)``) and normal modes (shape:
            ``(..., nat*3, nfreqs)``).
        """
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
        r"""
        Calculate the electric dipole moment :math:`\mu` via AD.

        .. math::

            \mu = -\dfrac{\partial E}{\partial F}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None`` (zero field).
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.

        Returns
        -------
        Tensor
            Electric dipole moment of shape ``(..., 3)``.
        """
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
        r"""
        Calculate the traceless electric quadrupole moment :math:`\Theta` via
        AD.

        .. math::

            \Theta_{ij} = -3 \, \dfrac{\partial E}{\partial G_{ij}}

        where :math:`G` is the electric field gradient passed via
        ``field_grad=``. The result is packed in lower-triangular order
        ``xx, yx, yy, zx, zy, zz``.

        .. note::

            This is the derivative of a rotation-covariant energy. It agrees
            with the analytical quadrupole moment for the diagonal elements,
            whereas the off-diagonal elements of the analytical result double
            the contribution of the point charges and dipoles (following
            ``tblite``).

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``
            (required).
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.

        Returns
        -------
        Tensor
            Traceless quadrupole moment of shape ``(..., 6)``.
        """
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
        r"""
        Calculate the Cartesian dipole derivative :math:`\mu'`.

        .. math::

            \mu' = \dfrac{\partial \mu}{\partial R}
                 = -\dfrac{\partial^2 E}{\partial F \partial R}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None`` (zero field).
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        create_graph : bool, optional
            If ``True`` (default), retain higher-order derivative graph when
            outer gradients are enabled.

        Returns
        -------
        Tensor
            Cartesian dipole derivative of shape ``(..., 3, nat, 3)``.
        """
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
        r"""
        Calculate the static polarizability tensor :math:`\alpha`.

        .. math::

            \alpha = \dfrac{\partial \mu}{\partial F}
                   = -\dfrac{\partial^2 E}{\partial F^2}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None`` (zero field).
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.

        Returns
        -------
        Tensor
            Polarizability tensor of shape ``(..., 3, 3)``.
        """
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
        r"""
        Calculate the Cartesian polarizability derivative (Raman susceptibility)
        :math:`\chi`.

        .. math::

            \chi = \alpha'
                 = \dfrac{\partial \alpha}{\partial R}
                 = -\dfrac{\partial^3 E}{\partial F^2 \partial R}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None`` (zero field).
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        create_graph : bool, optional
            If ``True`` (default), constructs and retains the higher-order
            derivative graph when outer gradients are enabled; if ``False``,
            returns a terminal third-order tensor.

        Returns
        -------
        Tensor
            Polarizability derivative of shape ``(..., 3, 3, nat, 3)``.
        """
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
        r"""
        Calculate the static first hyperpolarizability tensor :math:`\beta`.

        .. math::

            \beta = \dfrac{\partial \alpha}{\partial F}
                  = \dfrac{\partial^2 \mu}{\partial F^2}
                  = -\dfrac{\partial^3 E}{\partial F^3}

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None`` (zero field).
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        create_graph : bool, optional
            If ``True`` (default), constructs and retains the higher-order
            derivative graph when outer gradients are enabled; if ``False``,
            returns a terminal third-order tensor.

        Returns
        -------
        Tensor
            Hyperpolarizability tensor of shape ``(..., 3, 3, 3)``.
        """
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

    # SPECTRA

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
        """
        Calculate the frequencies and intensities of IR spectra.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        project_translational : bool, optional
            Project out translational modes. Defaults to ``True``.
        project_rotational : bool, optional
            Project out rotational modes. Defaults to ``True``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.

        Returns
        -------
        IRResult
            Result container with frequencies (shape: ``(..., nfreqs)``) and
            intensities (shape: ``(..., nfreqs)``) of IR spectra.
        """
        check_singlepoint_options(kwargs, "ir")
        OutputHandler.write_stdout("\nIR Spectrum\n-----------", v=4)
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        # run vibrational analysis first
        vr = self.vibration(
            positions,
            chrg,
            spin,
            field=field,
            field_grad=field_grad,
            **pkw,
            **kwargs,
        )
        # calculate nuclear dipole derivative dmu/dR: (..., 3, nat, 3)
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
        """
        Calculate the frequencies, static intensities, and depolarization ratio
        of Raman spectra.

        Formula taken from `here <https://doi.org/10.1080/00268970701516412>`__.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        project_translational : bool, optional
            Project out translational modes. Defaults to ``True``.
        project_rotational : bool, optional
            Project out rotational modes. Defaults to ``True``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.

        Returns
        -------
        RamanResult
            Result container with frequencies (shape: ``(..., nfreqs)``),
            intensities (shape: ``(..., nfreqs)``), and depolarization ratios
            (shape: ``(..., nfreqs)``) of Raman spectra.
        """
        check_singlepoint_options(kwargs, "raman")
        OutputHandler.write_stdout("\nRaman Spectrum\n--------------", v=4)
        pkw = {
            "project_translational": project_translational,
            "project_rotational": project_rotational,
        }
        # run vibrational analysis first
        vr = self.vibration(
            positions,
            chrg,
            spin,
            field=field,
            field_grad=field_grad,
            **pkw,
            **kwargs,
        )
        # d(..., 3, 3) / d(..., nat, 3) -> (..., 3, 3, nat, 3)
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
