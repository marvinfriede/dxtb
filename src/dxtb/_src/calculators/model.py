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
"""Molecule-independent ``Model`` and strictly 1D ``System(Node)``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, wraps
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any, Callable, Self
from weakref import WeakKeyDictionary

import torch
from tad_mctc.exceptions import StructureError
from tad_mctc.tree import ModuleNode, Node, child, context
from torch import nn

from dxtb import IndexHelper, OutputHandler, labels
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical, ClassicalList
from dxtb._src.components.classicals.list import ClassicalListCache
from dxtb._src.components.custom import (
    CustomClassicalCoreSetup,
    validate_setup_data,
)
from dxtb._src.components.interactions import (
    Interaction,
    InteractionList,
)
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.components.interactions.base import (
    validate_unique_interaction_labels,
)
from dxtb._src.components.interactions.dispersion import (
    DispersionD4SC,
    new_d4sc,
    setup_d4sc,
)
from dxtb._src.components.interactions.field import efield
from dxtb._src.components.interactions.field import efieldgrad as efield_grad
from dxtb._src.components.interactions.solvation.alpb import (
    GeneralizedBorn,
    setup_generalized_born,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    setup_integral_evaluation,
)
from dxtb._src.param import ParamModule
from dxtb._src.timing import timer
from dxtb._src.typing import DD, Tensor
from dxtb._src.utils.tensors import normalize_device, unwrap_functorch_tensor
from dxtb._src.xtb import h0 as _h0
from dxtb._src.xtb.h0 import H0Setup
from dxtb.config import Config

if TYPE_CHECKING:
    from dxtb._src.calculators.result import Result

__all__ = [
    "BUILTIN_CLASSICAL_TYPES",
    "BUILTIN_INTERACTION_TYPES",
    "ClassicalTermDescriptor",
    "InteractionTermDescriptor",
    "Model",
    "ModelParameterNode",
    "System",
]

_PARAM_SETUP_LOCKS: WeakKeyDictionary[ParamModule, RLock] = WeakKeyDictionary()
_PARAM_SETUP_LOCKS_GUARD = Lock()

BUILTIN_CLASSICAL_TYPES = (
    _cls.DispersionD3,
    _cls.DispersionD4,
    _cls.Halogen,
    _cls.IES,
    _cls.Repulsion,
    _cls.ShortRangeBond,
)
BUILTIN_INTERACTION_TYPES = (
    _coul.AES2,
    _coul.ES2,
    _coul.ES3,
    DispersionD4SC,
    GeneralizedBorn,
)

_CLASSICAL_SPECS: dict[type, tuple[str, bool]] = {
    _cls.DispersionD3: ("d3", False),
    _cls.Repulsion: ("repulsion", False),
    _cls.ShortRangeBond: ("srb", False),
    _cls.DispersionD4: ("d4", True),
    _cls.IES: ("ies", True),
    _cls.Halogen: ("halogen", False),
}


def _require_instances(items: Sequence[Any], cls: type, kind: str) -> None:
    bad = [c for c in items if not isinstance(c, cls)]
    if bad:
        names = ", ".join(
            f"{type(c).__module__}.{type(c).__qualname__}" for c in bad
        )
        raise TypeError(
            f"All {kind} Components must inherit from {cls.__name__}; got {names}."
        )


def _custom_int_level(inter: Interaction) -> int:
    cls = type(inter)
    if (
        cls.get_quadrupole_atom_potential
        is not Interaction.get_quadrupole_atom_potential
        or cls.get_quadrupole_atom_energy
        is not Interaction.get_quadrupole_atom_energy
    ):
        return labels.INTLEVEL_QUADRUPOLE
    if (
        cls.get_dipole_atom_potential
        is not Interaction.get_dipole_atom_potential
        or cls.get_dipole_atom_energy is not Interaction.get_dipole_atom_energy
    ):
        return labels.INTLEVEL_DIPOLE
    return 0


def _parameter_setup_lock(par: ParamModule) -> RLock:
    with _PARAM_SETUP_LOCKS_GUARD:
        return _PARAM_SETUP_LOCKS.setdefault(par, RLock())


def _serialize_parameter_setup(fn: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(fn)
    def wrapped(self: Model, *args: Any, **kwargs: Any) -> Any:
        with _parameter_setup_lock(self.par):
            return fn(self, *args, **kwargs)

    return wrapped


def _with_int_level(config: Config, level: int) -> Config:
    return replace(config, ints=replace(config.ints, level=level))


class _TermNode(Node):
    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        key = "component" if name == "setup" else name
        return super()._convert_child(key, value, device, dtype)


class ClassicalTermDescriptor(_TermNode):
    """Ordered single-molecule classical term pairing component and setup."""

    component: Classical = child()
    setup: Any = child(keep_dtype=True)
    kind: str = context()
    label: str = context()
    charge_dependent: bool = context()


class InteractionTermDescriptor(_TermNode):
    """Ordered single-molecule interaction term pairing component and setup."""

    component: Interaction = child()
    setup: Any = child(default=None, keep_dtype=True)
    kind: str = context()
    label: str = context()


class ModelParameterNode(Node):
    """Registered Model-level parameter and buffer tree."""

    parameters: ModuleNode = child()
    config: Config = context()
    auto_int_level: bool = context()


class _ModelSetupAdapter(nn.Module):
    def __init__(self, model: Model) -> None:
        super().__init__()
        self.par = model.par
        self.__dict__["_model"] = model

    def forward(
        self,
        numbers: Tensor,
        *,
        batch_mode: int | None = None,
        dd: DD | None = None,
    ) -> System:
        return self._model.setup(numbers, batch_mode=batch_mode, dd=dd)


def _cls_prop(kind: str, slot: int) -> property:
    def getter(self: System) -> Any:
        return self._classical_pair(kind)[slot]

    return property(getter)


def _int_prop(kind: str, slot: int) -> property:
    def getter(self: System) -> Any:
        return self._interaction_pair(kind)[slot]

    return property(getter)


def _func_method(fn_name: str, doc: str) -> Callable[..., Any]:
    def method(
        self: System, positions: Tensor, *args: Any, **kwargs: Any
    ) -> Any:
        from dxtb._src.calculators.properties import functional

        return getattr(functional, fn_name)(self, positions, *args, **kwargs)

    method.__name__ = fn_name.removeprefix("system_")
    method.__doc__ = doc
    return method


class System(Node):
    """Immutable PyTree setup of a single 1D molecule (``batch_mode == 0``)."""

    numbers: Tensor = child(keep_dtype=True)
    ihelp: IndexHelper = child(keep_dtype=True)
    config: Config = context()
    _dtype: torch.dtype = context(default=torch.float64)
    integral_setup: IntegralSetup | None = child(default=None)
    h0_setup: H0Setup | None = child(default=None)
    classical_terms: tuple[ClassicalTermDescriptor, ...] = child(default=())
    interaction_terms: tuple[InteractionTermDescriptor, ...] = child(default=())

    def _validate(self) -> None:
        super()._validate()
        if self.integral_setup is not None and normalize_device(
            self.integral_setup.logical_device
        ) != normalize_device(self.numbers.device):
            raise RuntimeError(
                "System and IntegralSetup are on different devices."
            )

    @property
    def index(self) -> IndexHelper:
        return self.ihelp

    @property
    def batch_mode(self) -> int:
        return 0

    @property
    def dtype(self) -> torch.dtype:
        try:
            return super().dtype
        except AttributeError:
            return self._dtype

    @property
    def effective_dtype(self) -> torch.dtype:
        return self.dtype

    @property
    def dd(self) -> DD:
        return {"device": self.device, "dtype": self.dtype}

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Convert dynamic setup leaves and preserve logical integral device."""
        res = super().to(device=device, dtype=dtype)
        if dtype is not None and res._dtype != dtype:
            res = res.replace(_dtype=dtype)
        if (
            res.integral_setup is not None
            and res.integral_setup.logical_device != res.numbers.device
        ):
            iset = res.integral_setup.replace(logical_device=res.numbers.device)
            res = res.replace(integral_setup=iset)
        return res

    @cached_property
    def classicals(self) -> ClassicalList:
        return ClassicalList(*(t.component for t in self.classical_terms))

    @cached_property
    def interactions(self) -> InteractionList:
        return InteractionList(*(t.component for t in self.interaction_terms))

    @property
    def classical_cache(self) -> ClassicalListCache:
        cache = ClassicalListCache()
        for t in self.classical_terms:
            cache[t.label] = (
                t.setup.cache
                if isinstance(t.setup, CustomClassicalCoreSetup)
                else t.setup
            )
        return cache

    def _classical_pair(self, kind: str) -> tuple[Any, Any]:
        return next(
            (
                (t.component, t.setup)
                for t in self.classical_terms
                if t.kind == kind
            ),
            (None, None),
        )

    def _interaction_pair(self, kind: str) -> tuple[Any, Any]:
        return next(
            (
                (t.component, t.setup)
                for t in self.interaction_terms
                if t.kind == kind
            ),
            (None, None),
        )

    repulsion_classical = _cls_prop("repulsion", 0)
    repulsion_setup = _cls_prop("repulsion", 1)
    srb_classical = _cls_prop("srb", 0)
    srb_setup = _cls_prop("srb", 1)
    d4_classical = _cls_prop("d4", 0)
    d4_setup = _cls_prop("d4", 1)
    ies_classical = _cls_prop("ies", 0)
    ies_setup = _cls_prop("ies", 1)
    halogen_classical = _cls_prop("halogen", 0)
    halogen_setup = _cls_prop("halogen", 1)

    @property
    def d3_setups(self) -> tuple[tuple[Any, Any], ...]:
        return tuple(
            (t.component, t.setup)
            for t in self.classical_terms
            if t.kind == "d3"
        )

    @property
    def d3_setup(self) -> Any:
        pairs = self.d3_setups
        return pairs[0][1] if len(pairs) == 1 else None

    es2_interaction = _int_prop("es2", 0)
    es2_setup = _int_prop("es2", 1)
    es3_interaction = _int_prop("es3", 0)
    es3_setup = _int_prop("es3", 1)
    aes2_interaction = _int_prop("aes2", 0)
    aes2_setup = _int_prop("aes2", 1)
    d4sc_interaction = _int_prop("d4sc", 0)
    d4sc_setup = _int_prop("d4sc", 1)
    generalized_born_interaction = _int_prop("generalized_born", 0)
    generalized_born_setup = _int_prop("generalized_born", 1)

    def classical_setup(self, component: Classical) -> Any:
        return next(
            (
                t.setup
                for t in self.classical_terms
                if t.component is component and t.kind != "custom"
            ),
            None,
        )

    def interaction_setup(self, component: Interaction) -> Any:
        return next(
            (
                t.setup
                for t in self.interaction_terms
                if t.component is component and t.kind != "custom"
            ),
            None,
        )

    def singlepoint(
        self,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Result:
        """Evaluate this System through the fixed-trip transform-safe core."""
        from dxtb._src.calculators.singlepoint import system_singlepoint

        return system_singlepoint(
            self, positions, chrg, spin, field, field_grad
        )

    energy = _func_method("system_energy", "Evaluate scalar total energy.")
    forces = _func_method(
        "system_forces", "Evaluate nuclear forces ``-dE/dR``."
    )
    hessian = _func_method(
        "system_hessian", "Evaluate nuclear Hessian ``d^2E/dR^2``."
    )
    dipole = _func_method(
        "system_dipole", "Evaluate electric dipole ``-dE/dF``."
    )
    quadrupole = _func_method(
        "system_quadrupole", "Evaluate packed quadrupole ``-3 dE/dG``."
    )
    polarizability = _func_method(
        "system_polarizability", "Evaluate polarizability ``-d^2E/dF^2``."
    )
    dipole_deriv = _func_method(
        "system_dipole_deriv", "Evaluate dipole derivative ``d(mu)/dR``."
    )
    pol_deriv = _func_method(
        "system_pol_deriv",
        "Evaluate polarizability derivative ``d(alpha)/dR``.",
    )
    hyperpolarizability = _func_method(
        "system_hyperpolarizability",
        "Evaluate hyperpolarizability ``-d^3E/dF^3``.",
    )
    third_order_directional = _func_method(
        "system_third_order_directional",
        "Evaluate third directional derivative.",
    )
    bond_orders = _func_method(
        "system_bond_orders", "Evaluate Wiberg bond order matrix."
    )
    vibration = _func_method(
        "system_vibration", "Perform vibrational analysis."
    )
    ir = _func_method("system_ir", "Calculate IR frequencies and intensities.")
    raman = _func_method("system_raman", "Calculate Raman spectrum.")


def _make_interaction_term(
    inter: Interaction, numbers: Tensor, ihelp: IndexHelper
) -> InteractionTermDescriptor:
    if type(inter) is _coul.ES2:
        kw = {
            "lhubbard": inter.lhubbard,
            "gexp": inter.gexp,
            "average": inter.average,
            "shell_resolved": inter.shell_resolved,
        }
        s, k = _coul.setup_es2(numbers, inter.hubbard, ihelp, **kw), "es2"
    elif type(inter) is _coul.ES3:
        s = _coul.setup_es3(
            inter.hubbard_derivs, ihelp, shell_scale=inter.shell_scale
        )
        k = "es3"
    elif type(inter) is _coul.AES2:
        s, k = _coul.setup_aes2(inter, numbers, ihelp), "aes2"
    elif type(inter) is DispersionD4SC:
        s, k = setup_d4sc(inter, numbers), "d4sc"
    elif type(inter) is GeneralizedBorn:
        s, k = setup_generalized_born(inter, numbers), "generalized_born"
    else:
        s, k = None, "custom"
    return InteractionTermDescriptor(
        component=inter, setup=s, kind=k, label=inter.label
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class Model:
    """Molecule-independent parametrization, configuration, and extra components."""

    par: ParamModule
    config: Config = field(default_factory=Config)
    classical: tuple[Classical, ...] = ()
    interaction: tuple[Interaction, ...] = ()
    auto_int_level: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.par, ParamModule):
            raise TypeError(
                f"The parameters must be a `ParamModule`, got '{type(self.par)}'."
            )
        if not isinstance(self.classical, tuple):
            raise TypeError("The additional classicals must be a tuple.")
        if not isinstance(self.interaction, tuple):
            raise TypeError("The additional interactions must be a tuple.")

    @property
    @_serialize_parameter_setup
    def parameter_tree(self) -> ModelParameterNode:
        pnode = ModuleNode.from_module(self.par)
        return ModelParameterNode(
            parameters=pnode,
            config=self.config,
            auto_int_level=self.auto_int_level,
        )

    @_serialize_parameter_setup
    def setup_functional(
        self,
        numbers: Tensor,
        parameter_tree: ModelParameterNode,
        *,
        batch_mode: int | None = None,
        dd: DD | None = None,
    ) -> System:
        """Build a 1D ``System`` while substituted parameter leaves are active."""
        if not isinstance(parameter_tree, ModelParameterNode):
            raise TypeError(
                "Functional parameter tree must be a ModelParameterNode."
            )
        if not isinstance(parameter_tree.parameters, ModuleNode):
            raise TypeError(
                "Functional parameter tree parameters must be a ModuleNode."
            )
        if parameter_tree.parameters.module is not self.par:
            raise ValueError(
                "Functional parameter tree does not belong to this ParamModule."
            )
        if parameter_tree.config is not self.config:
            raise ValueError(
                "Functional parameter tree uses a different Config object."
            )
        if parameter_tree.auto_int_level != self.auto_int_level:
            raise ValueError(
                "Functional parameter tree has incompatible auto_int_level."
            )

        vals = dict(parameter_tree.parameters.params)
        entries = (*self.par.named_parameters(), *self.par.named_buffers())
        exp = {k: (tuple(v.shape), v.dtype) for k, v in entries}
        if set(vals) != set(exp):
            miss, unexp = sorted(set(exp) - set(vals)), sorted(
                set(vals) - set(exp)
            )
            raise ValueError(
                f"Functional parameter tree keys mismatch (missing={miss}, unexpected={unexp})."
            )
        s_dev: torch.device | None = None
        f_dt: torch.dtype | None = None
        for name, val in vals.items():
            if not isinstance(val, Tensor):
                raise TypeError(
                    f"Functional state entry '{name}' must be a Tensor."
                )
            s_dev = val.device if s_dev is None else s_dev
            if normalize_device(val.device) != normalize_device(s_dev):
                raise ValueError(
                    "Functional parameter tree state tensors must share one device."
                )
            e_shp, e_dt = exp[name]
            if tuple(val.shape) != e_shp:
                raise ValueError(
                    f"Functional state entry '{name}' shape {tuple(val.shape)} != {e_shp}."
                )
            if e_dt.is_floating_point:
                if not val.is_floating_point() or val.is_complex():
                    raise TypeError(
                        f"Functional state entry '{name}' must have a real floating dtype."
                    )
                f_dt = val.dtype if f_dt is None else f_dt
                if val.dtype != f_dt:
                    raise TypeError(
                        "Functional parameter tree floating state tensors must share one dtype."
                    )
            elif val.dtype != e_dt:
                raise TypeError(
                    f"Functional state entry '{name}' must preserve dtype {e_dt}."
                )

        state = {f"par.{k}": v for k, v in vals.items()}
        kw = {"batch_mode": batch_mode, "dd": dd}
        return torch.func.functional_call(
            _ModelSetupAdapter(self), state, (numbers,), kw, strict=True
        )

    @_serialize_parameter_setup
    def setup(
        self,
        numbers: Tensor,
        *,
        batch_mode: int | None = None,
        dd: DD | None = None,
    ) -> System:
        """Set up an immutable 1D single-molecule :class:`System` for ``numbers``."""
        if not isinstance(numbers, Tensor):
            raise TypeError("Atomic numbers must be a torch.Tensor.")
        if batch_mode not in (None, 0):
            raise ValueError(
                f"Invalid batch mode {batch_mode!r}; Model.setup supports 1D Systems only."
            )
        if numbers.ndim != 1 or numbers.numel() == 0:
            raise ValueError(
                f"Model.setup requires 1D numbers (nat,), got {tuple(numbers.shape)}."
            )
        if (
            numbers.is_floating_point()
            or numbers.is_complex()
            or numbers.dtype is torch.bool
        ):
            raise TypeError("Atomic numbers must have an integer dtype.")

        par = self.par
        if not torch.is_inference_mode_enabled() and any(
            t.is_inference() for t in (*par.parameters(), *par.buffers())
        ):
            entries = (*par.named_parameters(), *par.named_buffers())
            for name, val in entries:
                if val.is_inference() and val.requires_grad:
                    raise RuntimeError(
                        f"ParamModule entry '{name}' is an inference tensor with requires_grad."
                    )
            state = {
                f"par.{k}": (v.detach().clone() if v.is_inference() else v)
                for k, v in entries
            }
            kw = {"batch_mode": batch_mode, "dd": dd}
            return torch.func.functional_call(
                _ModelSetupAdapter(self), state, (numbers,), kw, strict=True
            )

        config = self.config
        raw = unwrap_functorch_tensor(numbers, allow_vmap=False)
        if raw is not None and raw.device.type != "meta":
            lo, hi = int(raw.min().item()), int(raw.max().item())
            if lo < 1:
                raise StructureError("Atomic number smaller than 1 found.")
            if hi > config.max_element:
                raise StructureError(
                    f"Atomic number larger than {config.max_element} found."
                )

        r_dev = None if dd is None else dd.get("device")
        r_dt = None if dd is None else dd.get("dtype")
        dev = normalize_device(par.device if r_dev is None else r_dev)
        rdd: DD = {"device": dev, "dtype": par.dtype if r_dt is None else r_dt}
        if normalize_device(numbers.device) != dev:
            raise ValueError("All input tensors must be on the same device")

        exc = set(config.exclude)
        numbers = numbers.clone()
        uniq = torch.unique(numbers)

        if (
            self.auto_int_level
            and par.meta is not None
            and par.meta.name is not None
        ):
            mname = par.meta.name.casefold()
            if "gfn0" in mname or "gfn1" in mname:
                config = _with_int_level(
                    config, max(labels.INTLEVEL_HCORE, config.ints.level)
                )
            elif "gfn2" in mname:
                config = _with_int_level(
                    config, max(labels.INTLEVEL_QUADRUPOLE, config.ints.level)
                )

        ihelp = IndexHelper.from_numbers(numbers, par, batch_mode=0)

        OutputHandler.write_stdout_nf(" - Interactions      ... ", v=4)
        _require_instances(self.interaction, Interaction, "Interaction")
        if any(
            type(i) in (efield.ElectricField, efield_grad.ElectricFieldGrad)
            for i in self.interaction
        ):
            raise ValueError(
                "Pass field= or field_grad= instead of storing field interactions on Model."
            )
        extra_int = tuple(
            c.to(device=dev, dtype=rdd["dtype"]) for c in self.interaction
        )
        interactions = InteractionList(
            None if {"all", "es2"} & exc else _coul.new_es2(uniq, par, **rdd),
            None if {"all", "aes2"} & exc else _coul.new_aes2(uniq, par, **rdd),
            None if {"all", "es3"} & exc else _coul.new_es3(uniq, par, **rdd),
            (
                None
                if {"all", "d4sc", "disp"} & exc
                else new_d4sc(numbers, par, **rdd)
            ),
            *extra_int,
        )
        _require_instances(interactions.components, Interaction, "Interaction")
        validate_unique_interaction_labels(interactions.components)

        ic = interactions.components
        if any(
            i.label == efield.LABEL_EFIELD
            and type(i) is not efield.ElectricField
            for i in ic
        ):
            config = _with_int_level(
                config, max(labels.INTLEVEL_DIPOLE, config.ints.level)
            )
        if any(
            i.label == efield_grad.LABEL_EFIELD_GRAD
            and type(i) is not efield_grad.ElectricFieldGrad
            for i in ic
        ):
            config = _with_int_level(
                config, max(labels.INTLEVEL_QUADRUPOLE, config.ints.level)
            )
        if self.auto_int_level:
            req = max(
                (
                    _custom_int_level(i)
                    for i in ic
                    if type(i) not in BUILTIN_INTERACTION_TYPES
                ),
                default=0,
            )
            if req > config.ints.level:
                config = _with_int_level(config, req)

        int_terms = tuple(
            _make_interaction_term(inter, numbers, ihelp) for inter in ic
        )
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Classicals        ... ", v=4)
        _require_instances(self.classical, Classical, "Classical")
        extra_cls = tuple(
            c.to(device=dev, dtype=rdd["dtype"])
            for c in {id(c): c for c in self.classical}.values()
        )
        c0 = torch.tensor(defaults.CHRG, **rdd)
        classicals = ClassicalList(
            (
                None
                if {"all", "hal"} & exc
                else _cls.new_halogen(uniq, par, **rdd)
            ),
            None if {"all", "ies"} & exc else _cls.new_ies(numbers, par, **rdd),
            (
                None
                if {"all", "disp"} & exc
                else _cls.new_dispersion(numbers, par, charge=c0, **rdd)
            ),
            (
                None
                if {"all", "rep"} & exc
                else _cls.new_repulsion(uniq, par, **rdd)
            ),
            None if {"all", "srb"} & exc else _cls.new_srb(uniq, par, **rdd),
            *extra_cls,
        )
        _require_instances(classicals.components, Classical, "Classical")

        seen: dict[str, Classical] = {}
        for comp in classicals.components:
            if seen.get(comp.label) not in (None, comp):
                raise ValueError(
                    f"Distinct classical contributions share label '{comp.label}'."
                )
            seen[comp.label] = comp
        singletons = (
            _cls.Repulsion,
            _cls.ShortRangeBond,
            _cls.IES,
            _cls.Halogen,
            _cls.DispersionD4,
        )
        for cls_type in singletons:
            if sum(type(c) is cls_type for c in classicals.components) > 1:
                raise ValueError(
                    f"A single System supports at most one exact {cls_type.__name__}."
                )

        cls_terms: list[ClassicalTermDescriptor] = []
        for comp in classicals.components:
            timer.start(comp.label, parent_uid="Classicals")
            raw_s = comp.get_cache(numbers, ihelp)
            spec = _CLASSICAL_SPECS.get(type(comp))
            if spec is not None:
                c_setup, (c_kind, c_qdep) = raw_s, spec
            else:
                validate_setup_data(comp, raw_s)
                c_setup = CustomClassicalCoreSetup(
                    component=comp, cache=raw_s
                ).to(**rdd)
                c_kind, c_qdep = "custom", True
            timer.stop(comp.label)
            cls_terms.append(
                ClassicalTermDescriptor(
                    component=comp,
                    setup=c_setup,
                    kind=c_kind,
                    label=comp.label,
                    charge_dependent=c_qdep,
                )
            )
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Integrals         ... ", v=4)
        h0_s: H0Setup | None = None
        int_s: IntegralSetup | None = None
        if config.ints.level >= labels.INTLEVEL_OVERLAP:
            h0_s = _h0.setup_h0(numbers, par, ihelp, **rdd)
            ikw = {
                "driver_type": config.ints.driver,
                "intlevel": config.ints.level,
                "algorithm": config.ints.algorithm,
                **rdd,
            }
            int_s = setup_integral_evaluation(numbers, par, ihelp, **ikw)
        OutputHandler.write_stdout("done\n", v=4)

        return System(
            numbers=numbers,
            ihelp=ihelp,
            config=config,
            _dtype=rdd["dtype"],
            integral_setup=int_s,
            h0_setup=h0_s,
            classical_terms=tuple(cls_terms),
            interaction_terms=int_terms,
        )
