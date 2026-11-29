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
Calculators: Base Class
=======================

A base class for all calculators owning a fixed :class:`Model` and a
precomputed :class:`BatchPlan`. All calculators inherit from this class and
implement :meth:`calculate`, the corresponding property methods, and
:attr:`implemented_properties`.
"""

from __future__ import annotations

import contextlib
from abc import abstractmethod
from collections.abc import Sequence

import torch
from tad_mctc.exceptions import DtypeError
from tad_mctc.typing import TensorLike

from dxtb import IndexHelper, OutputHandler, labels
from dxtb._src.calculators.batch import BatchPlan, build_batch_plan
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.properties.vibration import (
    IRResult,
    RamanResult,
    VibResult,
)
from dxtb._src.calculators.result import ChargeResult, PotentialResult
from dxtb._src.components.classicals import Classical, ClassicalList
from dxtb._src.components.interactions import Interaction, InteractionList
from dxtb._src.constants import defaults
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.timing import timer
from dxtb._src.typing import Any, Self, Tensor, override
from dxtb._src.utils.tensors import normalize_device
from dxtb.config import Config

from .abc import GetPropertiesMixin, PropertyNotImplementedError

__all__ = ["BaseCalculator"]


def _as_comp_list(val: Any, cls: type, name: str) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, cls):
        return [val]
    if isinstance(val, (list, tuple)):
        return list(val)
    raise TypeError(
        f"Expected '{name}' to be None, {cls.__name__}, or list/tuple, "
        f"got '{type(val).__name__}'."
    )


def _normalize_components(
    classical: Any, interaction: Any, extra: Any
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    cls_list = _as_comp_list(classical, Classical, "classical")
    int_list = _as_comp_list(interaction, Interaction, "interaction")
    if extra is not None:
        items = (
            [extra]
            if isinstance(extra, (Classical, Interaction))
            else list(extra) if isinstance(extra, (list, tuple)) else None
        )
        if items is None:
            raise TypeError(
                f"Expected 'extra' to be None, Component, or list/tuple, got '{type(extra).__name__}'."
            )
        for item in items:
            if isinstance(item, Classical):
                cls_list.append(item)
            elif isinstance(item, Interaction):
                int_list.append(item)
            else:
                raise TypeError(
                    f"All 'extra' entries must inherit from Classical or Interaction, got '{type(item).__name__}'."
                )
    return tuple(cls_list), tuple(int_list)


class BaseCalculator(GetPropertiesMixin, TensorLike):
    """Base calculator for the extended tight-binding (xTB) models."""

    numbers: Tensor
    """Atomic numbers of the atoms in the system or right-padded batch."""

    opts: Config
    """Normalized calculator configuration."""

    model: Model
    """Underlying stateless xTB :class:`Model` definition."""

    _plan: BatchPlan
    _canonical_plan: BatchPlan
    _plan_sig: tuple[Any, ...]
    _ncalcs: int

    __slots__ = [
        "numbers",
        "opts",
        "model",
        "_plan",
        "_canonical_plan",
        "_plan_sig",
        "_ncalcs",
    ]

    def __init__(
        self,
        numbers: Tensor,
        par: Param | ParamModule,
        *,
        classical: Sequence[Classical] | Classical | None = None,
        interaction: Sequence[Interaction] | Interaction | None = None,
        extra: (
            Sequence[Classical | Interaction] | Classical | Interaction | None
        ) = None,
        opts: dict[str, Any] | Config | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Instantiate the Calculator object.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        par : Param | ParamModule
            Parametrization of an extended tight-binding (xTB) Method. Decides
            the built-in classical and interaction components.
        classical : Sequence[Classical] | Classical | None, optional
            Additional classical contributions. Defaults to ``None``.
        interaction : Sequence[Interaction] | Interaction | None, optional
            Additional self-consistent contributions (interactions).
            Defaults to ``None``.
        extra : Sequence[Classical | Interaction] | Classical | Interaction | None, optional
            Additional classical or self-consistent components automatically
            dispatched by base class. Defaults to ``None``.
        opts : dict[str, Any] | Config | None, optional
            Calculator options. If ``None`` (default) is given, default options
            are used automatically.
        device : torch.device | None, optional
            Device to store setup tensors on. If ``None`` (default), the device
            of ``numbers`` is used.
        dtype : torch.dtype | None, optional
            Floating-point data type. If ``None`` (default), inferred from
            ``par``.
        **kwargs : Any
            Additional keyword arguments:

            - ``auto_int_level``: Automatically promote the integral level to
              satisfy the parametrization and interactions. Defaults to ``True``.
            - ``batch_mode``: Batching mode (``0`` for 1D, ``1`` for padded 2D,
              ``2`` for conformers).
            - ``timer``: Enable global timing instrumentation. Defaults to
              ``False``.
        """
        auto_int_level = kwargs.pop("auto_int_level", True)
        enable_timer = kwargs.pop("timer", False)
        batch_mode = kwargs.pop("batch_mode", None)
        if kwargs:
            raise TypeError(
                f"Calculator() got an unexpected keyword argument {next(iter(kwargs))!r}"
            )

        if not timer.enabled and enable_timer:
            timer.enable()
        timer.start("Calculator", parent_uid="Setup")

        opts = {} if opts is None else opts
        if isinstance(opts, dict):
            opts = dict(opts)
            OutputHandler.verbosity = opts.pop("verbosity", 1)
            batch_mode = opts.pop("batch_mode", batch_mode)

        OutputHandler.write_stdout("Setup Calculator", v=4)
        if not isinstance(numbers, Tensor):
            raise TypeError("Atomic numbers must be a torch.Tensor.")
        allowed = (torch.int16, torch.int32, torch.int64)
        if numbers.dtype not in allowed:
            raise DtypeError(
                f"Dtype of atomic numbers must be in {allowed}, got '{numbers.dtype}'."
            )

        init_ctx = (
            torch.inference_mode(False)
            if torch.is_inference_mode_enabled()
            else contextlib.nullcontext()
        )
        with init_ctx:
            if numbers.is_inference():
                numbers = numbers.clone()
            dev = normalize_device(numbers.device if device is None else device)
            par_mod = as_param_module(par, device=dev, dtype=dtype)
            super().__init__(dev, dtype or par_mod.dtype)

            if isinstance(opts, dict):
                if (
                    "method" not in opts
                    and par_mod.meta is not None
                    and par_mod.meta.name is not None
                ):
                    opts["method"] = par_mod.meta.name.casefold()
                opts = Config.create(**opts)

            cls_tuple, int_tuple = _normalize_components(
                classical, interaction, extra
            )
            self.model = Model(
                par=par_mod,
                config=opts,
                classical=cls_tuple,
                interaction=int_tuple,
                auto_int_level=auto_int_level,
            )
            canon_dt = (
                par_mod.dtype if par_mod.dtype == torch.float64 else self.dtype
            )
            self._canonical_plan = build_batch_plan(
                numbers,
                self.model,
                batch_mode=batch_mode,
                dd={"device": self.device, "dtype": canon_dt},
            )
            self._plan = (
                self._canonical_plan
                if canon_dt == self.dtype
                else self._canonical_plan.to(dtype=self.dtype)
            )
            self._plan_sig = self._param_sig()
            self.numbers = self._plan.numbers
            self.opts = self._plan.groups[0].system.config

        self._ncalcs = 0
        timer.stop("Calculator")

    def _param_sig(self) -> tuple[Any, ...]:
        return (id(self.model), self.model.par.state_signature())

    @property
    def plan(self) -> BatchPlan:
        """Precomputed :class:`BatchPlan` for this Calculator."""
        return self._plan

    @property
    def batch_mode(self) -> int:
        """Batch mode (``0`` for 1D, ``1`` for padded 2D, ``2`` for conformers)."""
        return self._plan.batch_mode

    @property
    def system(self) -> System:
        """Single-molecule 1D :class:`System` (only defined when ``batch_mode == 0``)."""
        if self._plan.is_batched:
            raise AttributeError(
                "Batched Calculator holds per-composition 1D Systems in `calc.plan`."
            )
        return self._plan.groups[0].system

    @property
    def ihelp(self) -> IndexHelper:
        """Single-molecule :class:`IndexHelper` (only defined when ``batch_mode == 0``)."""
        return self.system.ihelp

    @property
    def classicals(self) -> ClassicalList:
        """Read-only :class:`ClassicalList` view of configured classical terms."""
        return self._plan.groups[0].system.classicals

    @property
    def interactions(self) -> InteractionList:
        """Read-only :class:`InteractionList` view of configured interaction terms."""
        return self._plan.groups[0].system.interactions

    def _refresh_canonical_plan(self) -> None:
        canon_dt = (
            self.model.par.dtype
            if self.model.par.dtype == torch.float64
            else self._canonical_plan.groups[0].system.dtype
        )
        self._canonical_plan = self._canonical_plan.with_live_parameters(
            self.model, {"device": self.device, "dtype": canon_dt}
        )
        self._plan = (
            self._canonical_plan
            if canon_dt == self.dtype
            else self._canonical_plan.to(dtype=self.dtype)
        )
        self._plan_sig = self._param_sig()

    def _active_plan(self) -> BatchPlan:
        """Return ``self._plan`` or refresh when ``model`` / ``par`` changes."""
        if torch.is_grad_enabled() and self.model.par.has_grad_parameters():
            return self._canonical_plan.with_live_parameters(
                self.model, self.dd
            )
        if self._param_sig() != self._plan_sig:
            self._refresh_canonical_plan()
        return self._plan

    @abstractmethod
    def calculate(
        self,
        properties: list[str],
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Calculate the requested properties and return them in a dictionary.

        Parameters
        ----------
        properties : list[str]
            List of property names to calculate.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.

        Returns
        -------
        dict[str, Any]
            Values for the requested properties, returned explicitly.
        """

    def get_property(
        self,
        name: str,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        allow_calculation: bool = True,
        return_clone: bool = False,
        **kwargs: Any,
    ) -> (
        Tensor
        | ChargeResult
        | PotentialResult
        | VibResult
        | IRResult
        | RamanResult
        | None
    ):
        """
        Get the named property.

        Parameters
        ----------
        name : str
            Name of the property to get.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        chrg : Tensor | float | int, optional
            Total charge. Defaults to 0.
        spin : Tensor | float | int | None, optional
            Number of unpaired electrons. Defaults to ``None``.
        allow_calculation : bool, optional
            If ``False``, return ``None`` without evaluating. Defaults to
            ``True``.
        return_clone : bool, optional
            If ``True`` and the value is a tensor, return a fresh clone.
            Defaults to ``False``.

        Returns
        -------
        Tensor | ChargeResult | PotentialResult | VibResult | IRResult | RamanResult | None
            The requested value from the calculation, or ``None`` if
            ``allow_calculation`` is ``False``.
        """
        if name not in self.implemented_properties:
            raise PropertyNotImplementedError(
                f"Property '{name}' not implemented. Use one of: {self.implemented_properties}."
            )
        if allow_calculation is False:
            return None
        values = self.calculate(
            [name], positions, chrg=chrg, spin=spin, **kwargs
        )
        if not isinstance(values, dict) or name not in values:
            raise PropertyNotImplementedError(
                f"Property '{name}' was not returned by the Calculator."
            )
        res = values[name]
        return res.clone() if return_clone and isinstance(res, Tensor) else res

    @override
    def type(self, dtype: torch.dtype) -> Self:
        """Convert the calculator and its ``BatchPlan`` in place to ``dtype``."""
        if self.dtype == dtype:
            return self
        if not self.__slots__:
            raise RuntimeError(
                f"Missing `__slots__` on '{self.__class__.__name__}'."
            )
        if dtype not in self.allowed_dtypes:
            raise DtypeError(
                f"Only '{self.allowed_dtypes}' allowed (got '{dtype}')."
            )
        if self._param_sig() != self._plan_sig:
            self._refresh_canonical_plan()
        canon_dt = self._canonical_plan.groups[0].system.dtype
        self._plan = (
            self._canonical_plan
            if dtype == canon_dt
            else self._canonical_plan.to(dtype=dtype)
        )
        self.override_dtype(dtype)
        return self

    @override
    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Return a converted copy of the calculator on ``device`` / ``dtype``."""
        if device is None and dtype is None:
            return self
        dev = self.device if device is None else normalize_device(device)
        dt = self.dtype if dtype is None else dtype
        if dev == self.device and dt == self.dtype:
            return self
        if not self.__slots__:
            raise RuntimeError(
                f"Missing `__slots__` on '{self.__class__.__name__}'."
            )
        if dt not in self.allowed_dtypes:
            raise DtypeError(
                f"Only '{self.allowed_dtypes}' allowed (got '{dt}')."
            )

        if self._param_sig() != self._plan_sig:
            self._refresh_canonical_plan()
        obj = self.__class__.__new__(self.__class__)
        obj.override_device(dev)
        obj.override_dtype(dt)
        obj.model = self.model
        canon = (
            self._canonical_plan
            if dev == self.device
            else self._canonical_plan.to(device=dev)
        )
        obj._canonical_plan = canon
        canon_dt = canon.groups[0].system.dtype
        obj._plan = canon if dt == canon_dt else canon.to(dtype=dt)
        obj.numbers = obj._plan.numbers
        obj.opts = self.opts
        obj._ncalcs = self._ncalcs
        obj._plan_sig = obj._param_sig()
        return obj

    def __str__(self) -> str:  # pragma: no cover
        ints: list[str] = []
        if self.opts.ints.level >= labels.INTLEVEL_OVERLAP:
            ints.extend(["hcore", "overlap"])
        if self.opts.ints.level >= labels.INTLEVEL_DIPOLE:
            ints.append("dipole")
        if self.opts.ints.level >= labels.INTLEVEL_QUADRUPOLE:
            ints.append("quadrupole")
        return (
            f"{self.__class__.__name__}(\n"
            f"  Number of Atoms: {self.numbers.shape[-1]}\n"
            f"  Device: {self.device}\n"
            f"  Data Type: {self.dtype}\n"
            f"  Calculations Performed: {self._ncalcs}\n"
            f"  Classical Contributions: {len(self.classicals)} {self.classicals.labels}\n"
            f"  Interactions: {len(self.interactions)} {self.interactions.labels}\n"
            f"  Integrals: {len(ints)} {ints}\n"
            f")"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)
