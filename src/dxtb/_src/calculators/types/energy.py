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
Calculators: Energy
===================

Base calculator for single-point energy, SCF wavefunction/charge outputs, and
Wiberg bond orders of an extended tight-binding Method.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
from tad_mctc.typing import Tensor

from dxtb import OutputHandler, labels, timer
from dxtb._src.calculators.batch import pad_atom_axes
from dxtb._src.calculators.model import System
from dxtb._src.calculators.singlepoint import singlepoint
from dxtb._src.constants import defaults
from dxtb._src.wavefunction.wiberg import get_bond_order

from ..result import Result
from .base import BaseCalculator

__all__ = ["EnergyCalculator"]

SINGLEPOINT_OPTIONS = frozenset(
    {
        "write_overlap",
        "write_dipole",
        "write_quadrupole",
        "write_hcore",
        "cuda_sync_in_scf",
    }
)
_CALL_OPTS = SINGLEPOINT_OPTIONS | {"field", "field_grad"}
_ENERGY_KWARGS = _CALL_OPTS | {"keepdim"}

DERIVATIVE_PROPERTIES: list[str] = [
    "forces",
    "hessian",
    "vibration",
    "normal_modes",
    "frequencies",
    "dipole",
    "quadrupole",
    "dipole_deriv",
    "dipole_derivatives",
    "polarizability",
    "pol_deriv",
    "polarizability_derivatives",
    "hyperpolarizability",
    "ir",
    "ir_intensity",
    "ir_intensities",
    "raman",
    "raman_intensity",
    "raman_intensities",
    "rama_depol",
    "raman_depol",
]

_RAMAN_ALIASES = frozenset(
    {
        "raman",
        "raman_intensities",
        "raman_intensity",
        "raman_depol",
        "rama_depol",
    }
)
PROPERTY_METHODS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"forces"}), "forces"),
    (frozenset({"hessian"}), "hessian"),
    (frozenset({"vibration", "frequencies", "normal_modes"}), "vibration"),
    (frozenset({"dipole"}), "dipole"),
    (frozenset({"quadrupole"}), "quadrupole"),
    (frozenset({"polarizability"}), "polarizability"),
    (frozenset({"hyperpolarizability"}), "hyperpolarizability"),
    (frozenset({"dipole_derivatives", "dipole_deriv"}), "dipole_deriv"),
    (frozenset({"polarizability_derivatives", "pol_deriv"}), "pol_deriv"),
    (frozenset({"ir", "ir_intensities", "ir_intensity"}), "ir"),
    (_RAMAN_ALIASES, "raman"),
)


def _write_integrals(
    result: Result, system: System, kwargs: dict[str, Any]
) -> None:
    """Persist requested integral matrices using the ``write_*`` options."""
    sfx = (
        "libcint"
        if system.config.ints.driver == labels.INTDRIVER_LIBCINT
        else "pytorch"
    )
    hmap = {
        labels.GFN0_XTB: "gfn0hamiltonian.pt",
        labels.GFN1_XTB: "gfn1hamiltonian.pt",
        labels.GFN2_XTB: "gfn2hamiltonian.pt",
    }
    hc_dflt = hmap.get(system.config.method, "hamiltonian.pt")
    for key, mat, dflt in (
        ("write_overlap", result.overlap, f"overlap{sfx}.pt"),
        ("write_dipole", result.dipole_integrals, f"dipole{sfx}.pt"),
        (
            "write_quadrupole",
            result.quadrupole_integrals,
            f"quadrupole{sfx}.pt",
        ),
        ("write_hcore", result.hcore, hc_dflt),
    ):
        path = kwargs.get(key, False)
        if path is not False and mat is not None:
            torch.save(mat, dflt if path in (None, True) else path)


def check_singlepoint_options(kwargs: dict[str, Any], owner: str) -> None:
    """Raise ``TypeError`` for unknown keyword arguments."""
    unknown = sorted(set(kwargs) - SINGLEPOINT_OPTIONS)
    if unknown:
        raise TypeError(
            f"{owner}() got an unexpected keyword argument {unknown[0]!r}"
        )


def accepted_kwargs(method: Any) -> frozenset[str]:
    """Return keyword arguments accepted by ``method``."""
    params = inspect.signature(method).parameters.values()
    kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    names = {p.name for p in params if p.kind in kinds} - {
        "self",
        "positions",
        "chrg",
        "spin",
    }
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        names |= SINGLEPOINT_OPTIONS

    return frozenset(names)


def kwargs_for(method: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Select keyword arguments accepted by ``method``."""
    names = accepted_kwargs(method)
    return {k: v for k, v in kwargs.items() if k in names}


class EnergyCalculator(BaseCalculator):
    """
    Parametrized calculator defining the extended tight-binding Method.

    This class provides single-point calculations, total energies, SCF
    orbital/charge quantities, and Wiberg bond orders.
    """

    implemented_properties: list[str] = [
        "bond_orders",
        "energy",
        "coefficients",
        "charges",
        "density",
        "iterations",
        "mo_energies",
        "occupation",
        "potential",
    ]

    def singlepoint(
        self,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> Result:
        """
        Entry point for performing single-point calculations.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0 (also for batched calculations). May
            be fractional. At finite electronic temperature, the energy is
            differentiable with respect to it.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        field : Tensor | None, optional
            External homogeneous electric field of shape ``(..., 3)``.
            Defaults to ``None``.
        field_grad : Tensor | None, optional
            External electric field gradient of shape ``(..., 3, 3)``.
            Defaults to ``None``.
        **kwargs : Any
            ``write_overlap``, ``write_dipole``, ``write_quadrupole``, and
            ``write_hcore`` write the matrix to the given path;
            ``cuda_sync_in_scf`` synchronizes CUDA in the SCF timer. Any other
            keyword argument raises a ``TypeError``.

        Returns
        -------
        Result
            Single-point result container.
        """
        check_singlepoint_options(kwargs, "singlepoint")
        OutputHandler.write_stdout("Singlepoint ", v=3)
        old = timer.cuda_sync
        if "cuda_sync_in_scf" in kwargs:
            timer.cuda_sync = bool(kwargs["cuda_sync_in_scf"])

        try:
            runner = self._active_runner()
            res = runner.run(
                singlepoint,
                positions,
                chrg,
                spin,
                field,
                field_grad,
                pack=Result.pack,
            )
            if kwargs:
                _write_integrals(res, runner.systems[0], kwargs)
        finally:
            timer.cuda_sync = old

        self._ncalcs += 1
        return res

    def energy(
        self,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        keepdim: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """
        Calculate the total energy :math:`E` of the Structure.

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
        keepdim : bool, optional
            Keep the summed atom dimension. Defaults to ``False``.
        **kwargs : Any
            Single-point options (see :meth:`singlepoint`).

        Returns
        -------
        Tensor
            Total energy of shape ``()`` (or ``(B,)`` when batched).
        """
        res = self.singlepoint(
            positions, chrg, spin, field, field_grad, **kwargs
        )
        return res.energy.sum(-1, keepdim=keepdim)

    def _f0(self, field: Tensor | None) -> Tensor:
        if field is None:
            return torch.zeros(3, **self.dd)

        if not isinstance(field, Tensor):
            raise TypeError(
                f"field must be a Tensor or None, not {type(field).__name__}."
            )

        return field

    def _bond_orders_from_result(self, result: Result) -> Tensor:
        if result.overlap is None or result.density is None:
            raise RuntimeError(
                "Bond orders require overlap and density matrices."
            )

        if self.batch_mode in (0, 2):
            return get_bond_order(
                result.overlap, result.density, self._runner.systems[0].ihelp
            )

        items = [
            get_bond_order(
                result.overlap[b, : sys_b.ihelp.nao, : sys_b.ihelp.nao],
                result.density[b, : sys_b.ihelp.nao, : sys_b.ihelp.nao],
                sys_b.ihelp,
            )
            for b, sys_b in enumerate(self._runner.systems)
        ]
        return pad_atom_axes(items, int(self.numbers.shape[-1]), (0, 1))

    def bond_orders(
        self,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Calculate the (Wiberg) bond order matrix.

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
        **kwargs : Any
            Single-point options (see :meth:`singlepoint`).

        Returns
        -------
        Tensor
            Bond order matrix of shape ``(..., nat, nat)``.
        """
        res = self.singlepoint(
            positions, chrg, spin, field, field_grad, **kwargs
        )
        return self._bond_orders_from_result(res)

    def _calculate_methods(self, properties: list[str]) -> list[str]:
        return []

    def _dispatch_derivative_properties(
        self,
        values: dict[str, Any],
        properties: list[str],
        positions: Tensor,
        chrg: Tensor | float | int,
        spin: Tensor | float | int | None,
        kwargs: dict[str, Any],
        suffix: str = "",
    ) -> dict[str, Any]:
        req = set(properties)

        def call(base: str) -> Any:
            fn = getattr(self, f"{base}{suffix}")
            return fn(positions, chrg, spin, **kwargs_for(fn, kwargs))

        direct = (
            "forces",
            "hessian",
            "dipole",
            "quadrupole",
            "polarizability",
            "hyperpolarizability",
        )
        for name in direct:
            if name in req:
                values[name] = call(name)

        if {"vibration", "frequencies", "normal_modes"} & req:
            vr = call("vibration")
            for k, v in (
                ("vibration", vr),
                ("frequencies", vr.freqs),
                ("normal_modes", vr.modes),
            ):
                if k in req:
                    values[k] = v

        for aliases, base in (
            (("dipole_derivatives", "dipole_deriv"), "dipole_deriv"),
            (("polarizability_derivatives", "pol_deriv"), "pol_deriv"),
        ):
            if set(aliases) & req:
                val = call(base)
                for k in aliases:
                    if k in req:
                        values[k] = val

        if {"ir", "ir_intensities", "ir_intensity"} & req:
            ir_r = call("ir")
            if "ir" in req:
                values["ir"] = ir_r

            for k in ("ir_intensities", "ir_intensity"):
                if k in req:
                    values[k] = ir_r.ints

        if _RAMAN_ALIASES & req:
            rm_r = call("raman")
            if "raman" in req:
                values["raman"] = rm_r

            for k in ("raman_intensities", "raman_intensity"):
                if k in req:
                    values[k] = rm_r.ints

            for k in ("raman_depol", "rama_depol"):
                if k in req:
                    values[k] = rm_r.depol

        return values

    def calculate(
        self,
        properties: list[str],
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Calculate the requested properties. This is a dispatcher method that
        calls the appropriate methods of the Calculator.

        Parameters
        ----------
        properties : list[str]
            List of properties to calculate.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        **kwargs : Any
            Keyword arguments of the property methods. Each method (and the
            single point for the energy and the Result fields) receives the
            ones it takes; every keyword argument must be taken by at least
            one requested property.

        Returns
        -------
        dict[str, Any]
            Values for the requested properties, returned explicitly.

        Raises
        ------
        TypeError
            A keyword argument is taken by none of the requested properties.
        """
        values: dict[str, Any] = {}
        rfields = {
            "charges": "charges",
            "coefficients": "coefficients",
            "density": "density",
            "iterations": "iterations",
            "mo_energies": "emo",
            "occupation": "occupation",
            "potential": "potential",
        }
        needs_res = bool(
            set(properties) & (set(rfields) | {"energy", "bond_orders"})
        )
        accepted = (
            set(_ENERGY_KWARGS)
            if "energy" in properties
            else (set(_CALL_OPTS) if needs_res else set())
        )
        for name in self._calculate_methods(properties):
            accepted |= accepted_kwargs(getattr(self, name))

        unknown = sorted(set(kwargs) - accepted)
        if unknown:
            raise TypeError(
                f"calculate() got an unexpected keyword argument {unknown[0]!r} "
                "(none of the requested properties takes it)"
            )

        sp_kw = {k: v for k, v in kwargs.items() if k in _CALL_OPTS}
        res = (
            self.singlepoint(positions, chrg, spin, **sp_kw)
            if needs_res
            else None
        )
        if res is not None:
            for name in properties:
                if name in rfields:
                    values[name] = getattr(res, rfields[name])
                elif name == "energy":
                    values[name] = res.energy.sum(
                        -1, keepdim=kwargs.get("keepdim", False)
                    )

            if "bond_orders" in properties:
                values["bond_orders"] = self._bond_orders_from_result(res)

        return values
