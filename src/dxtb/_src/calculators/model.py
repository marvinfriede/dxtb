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

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Callable

import torch
from tad_mctc.exceptions import StructureError
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper, OutputHandler, labels
from dxtb._src import xtb as _xtb
from dxtb._src.components import classicals as _cls
from dxtb._src.components.base import validate_custom_cache
from dxtb._src.components.classicals import Classical, ClassicalList
from dxtb._src.components.interactions import (
    Interaction,
    InteractionList,
)
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.components.interactions.dispersion import DispersionD4SC
from dxtb._src.components.interactions.field import efield
from dxtb._src.components.interactions.field import efieldgrad as efield_grad
from dxtb._src.components.interactions.solvation.alpb import GeneralizedBorn
from dxtb._src.constants import defaults
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    setup_integral_evaluation,
)
from dxtb._src.param import ParamModule
from dxtb._src.timing import timer
from dxtb._src.typing import DD, Self, Tensor
from dxtb._src.utils.tensors import normalize_device, unwrap_functorch_tensor
from dxtb._src.xtb import assemble_xtb_components
from dxtb._src.xtb.h0 import H0Setup
from dxtb.config import Config

if TYPE_CHECKING:
    from dxtb._src.calculators.result import Result

__all__ = ["Model", "System", "Term"]

# Default integral level of each method. Interactions can raise it (see
# `_required_int_level`); GFN2 keeps the multipole integrals also without AES2.
_METHOD_INT_LEVEL = {
    "gfn0": labels.INTLEVEL_HCORE,
    "gfn1": labels.INTLEVEL_HCORE,
    "gfn2": labels.INTLEVEL_QUADRUPOLE,
}

# Built-in components, matched by exact type: a subclass is a custom component.
_BUILTIN_INTERACTIONS = (
    _coul.ES2,
    _coul.ES3,
    _coul.AES2,
    DispersionD4SC,
    GeneralizedBorn,
)
_BUILTIN_CLASSICALS = (
    _cls.DispersionD3,
    _cls.Repulsion,
    _cls.ShortRangeBond,
    _cls.DispersionD4,
    _cls.IES,
    _cls.Halogen,
)


def _required_int_level(inter: Interaction) -> int:
    """
    Integral level an interaction needs: quadrupole or dipole integrals if it
    overrides the corresponding atom-resolved energy or potential of
    :class:`Interaction`, else 0.
    """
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


class Term(Node):
    """
    Component of a :class:`System` with its setup.

    The setup is converted like its component. It is ``None`` for a custom
    interaction, which builds its cache for each geometry with ``get_cache``.
    """

    component: Classical | Interaction = child()
    """Classical or interaction component."""

    setup: Any = child(default=None, keep_dtype=True)
    """Setup of the component for the System's atomic numbers."""

    label: str = context()
    """Label of the component."""

    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        key = "component" if name == "setup" else name
        return super()._convert_child(key, value, device, dtype)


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
    """Immutable PyTree setup of a single 1D molecule."""

    numbers: Tensor = child(keep_dtype=True)
    ihelp: IndexHelper = child(keep_dtype=True)
    config: Config = context()
    _dtype: torch.dtype = context(default=torch.float64)
    integral_setup: IntegralSetup | None = child(default=None)
    h0_setup: H0Setup | None = child(default=None)
    refocc: Tensor | None = child(default=None)
    classical_terms: tuple[Term, ...] = child(default=())
    interaction_terms: tuple[Term, ...] = child(default=())

    def _validate(self) -> None:
        super()._validate()
        if (
            self.integral_setup is not None
            and self.integral_setup.logical_device != self.numbers.device
        ):
            raise RuntimeError(
                "System and IntegralSetup are on different devices."
            )

    @property
    def dtype(self) -> torch.dtype:
        try:
            return super().dtype
        except AttributeError:
            return self._dtype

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

    def terms(self, cls: type) -> tuple[Term, ...]:
        """
        Get all terms whose component has exactly the type ``cls``.

        A subclass of a built-in component is a custom component and is not
        matched by the built-in class.

        Parameters
        ----------
        cls : type
            Component class, e.g.,
            :class:`~dxtb.components.repulsion.Repulsion`.

        Returns
        -------
        tuple[Term, ...]
            Matching classical and interaction terms in evaluation order.
        """
        return tuple(
            t
            for t in (*self.classical_terms, *self.interaction_terms)
            if type(t.component) is cls
        )

    def term(self, cls: type) -> Term | None:
        """
        Get the term whose component has exactly the type ``cls``.

        Parameters
        ----------
        cls : type
            Component class, e.g.,
            :class:`~dxtb.components.repulsion.Repulsion`.

        Returns
        -------
        Term | None
            Matching term (component and setup), or ``None``.

        Raises
        ------
        ValueError
            Several terms match (e.g., two D3 dispersions); use :meth:`terms`.
        """
        found = self.terms(cls)
        if len(found) > 1:
            raise ValueError(
                f"System has {len(found)} terms of type {cls.__name__}; use "
                "System.terms."
            )
        return found[0] if found else None

    def singlepoint(
        self,
        positions: Tensor,
        chrg: Tensor | float | int = defaults.CHRG,
        spin: Tensor | float | int | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
    ) -> Result:
        """Evaluate this System, reporting SCF failures only in the result."""
        from dxtb._src.calculators.singlepoint import singlepoint

        return singlepoint(
            self, positions, chrg, spin, field, field_grad, eager=False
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


def _check_numbers(numbers: Tensor, max_element: int) -> None:
    """Check that ``numbers`` are valid atomic numbers of one molecule."""
    if not isinstance(numbers, Tensor):
        raise TypeError("Atomic numbers must be a torch.Tensor.")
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

    if numbers.device.type == "meta":
        raise ValueError("Atomic numbers must be a concrete tensor.")

    raw = unwrap_functorch_tensor(numbers, allow_vmap=False)
    if raw is not None:
        if int(raw.min().item()) < 1:
            raise StructureError("Atomic number smaller than 1 found.")
        if int(raw.max().item()) > max_element:
            raise StructureError(
                f"Atomic number larger than {max_element} found."
            )


def _integral_level(
    par: ParamModule, interactions: list[Interaction], auto: bool
) -> int:
    """
    Integral level the method and the interactions need.

    With ``auto``, this is the method default (see ``_METHOD_INT_LEVEL``) or
    the level an interaction needs (see ``_required_int_level``), whichever is
    higher. A custom interaction labelled as a field takes the field's place
    in the SCF and needs its integrals, also without ``auto``.
    """
    req = 0
    if auto:
        try:
            req = _METHOD_INT_LEVEL[_xtb.get_method(par)]
        except ValueError:
            pass  # no or unknown method name: no method default
        req = max((req, *(_required_int_level(i) for i in interactions)))

    names = {i.label for i in interactions}
    if efield.LABEL_EFIELD in names:
        req = max(req, labels.INTLEVEL_DIPOLE)
    if efield_grad.LABEL_EFIELD_GRAD in names:
        req = max(req, labels.INTLEVEL_QUADRUPOLE)
    return req


def _classical_term(
    comp: Classical, numbers: Tensor, ihelp: IndexHelper, dd: DD
) -> Term:
    """Build the setup of a classical component."""
    timer.start(comp.label, parent_uid="Classicals")
    setup = comp.get_cache(numbers, ihelp)
    custom = type(comp) not in _BUILTIN_CLASSICALS
    if custom:
        validate_custom_cache(comp, setup)
    term = Term(component=comp, setup=setup, label=comp.label)
    if custom:
        # The setup of a custom classical may hold tensors of another
        # dtype or device; convert them like the component.
        term = term.to(**dd)
    timer.stop(comp.label)
    return term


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
        if None in self.classical or None in self.interaction:
            raise TypeError("Additional components must not be None.")
        # The lists check the types and labels of the extra components.
        ClassicalList(*self.classical)
        InteractionList(*self.interaction)
        if any(
            type(i) in (efield.ElectricField, efield_grad.ElectricFieldGrad)
            for i in self.interaction
        ):
            raise ValueError(
                "Pass field= or field_grad= instead of storing field interactions on Model."
            )

    def setup(
        self,
        numbers: Tensor,
        *,
        dd: DD | None = None,
    ) -> System:
        """
        Set up an immutable 1D single-molecule :class:`System` for ``numbers``.

        The setup is built on ``self.par.device`` at the higher precision of
        the parameters and ``dd["dtype"]``, then converted to ``dd`` via
        :meth:`System.to`. If the parameters are at least as precise as
        ``dd["dtype"]`` (e.g., float64 parameters), building with ``dd``
        therefore produces the same :class:`System` as building natively and
        calling ``system.to(**dd)``. Lower-precision parameters are promoted
        to ``dd["dtype"]`` before the setup, which differs from converting a
        lower-precision :class:`System` afterwards.

        ``numbers`` on another device are copied to ``self.par.device`` for
        the setup; the returned :class:`System` lives on ``dd["device"]``.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers of a single molecule (shape: ``(nat,)``).
        dd : DD | None, optional
            Device and floating-point dtype of the returned :class:`System`.
            Missing entries default to the device and dtype of the
            parameters. Defaults to ``None``.

        Returns
        -------
        System
            Immutable setup of the molecule.

        Raises
        ------
        TypeError
            ``numbers`` is not a tensor with an integer dtype.
        ValueError
            ``numbers`` is not a non-empty 1D tensor on a concrete device.
        StructureError
            An atomic number is smaller than 1 or larger than
            ``config.max_element``.
        """
        par, config = self.par, self.config
        _check_numbers(numbers, config.max_element)

        dd = dd or {}
        raw_dev = dd.get("device")
        rdd: DD = {
            "device": (
                par.device if raw_dev is None else normalize_device(raw_dev)
            ),
            "dtype": dd.get("dtype") or par.dtype,
        }
        # Build on par.device at the higher precision first (e.g. float64
        # H0/CGTO setups on CPU for a float32 CUDA/meta System), then convert.
        bdd: DD = {
            "device": par.device,
            "dtype": torch.promote_types(par.dtype, rdd["dtype"]),
        }

        numbers = numbers.to(par.device, copy=True)
        ihelp = IndexHelper.from_numbers(numbers, par, batch_mode=0)

        OutputHandler.write_stdout_nf(" - Interactions      ... ", v=4)
        builtin_cls, builtin_int = assemble_xtb_components(
            numbers, par, exclude=set(config.exclude), dd=bdd
        )
        # A component passed twice is kept once; remove repeats before the
        # conversion creates distinct objects.
        interactions = InteractionList(
            *builtin_int,
            *(c.to(**bdd) for c in dict.fromkeys(self.interaction)),
        ).components

        # The integral level is raised (never lowered) to what the method and
        # the interactions need.
        level = _integral_level(par, interactions, self.auto_int_level)
        if level > config.ints.level:
            config = replace(config, ints=replace(config.ints, level=level))

        # Built-in interactions (exact type) build their setup once here; a
        # custom interaction, including a subclass of a built-in, builds its
        # cache for each geometry with its own `get_cache`.
        int_terms = tuple(
            Term(
                component=i,
                setup=(
                    i.get_setup(numbers, ihelp)
                    if type(i) in _BUILTIN_INTERACTIONS
                    else None
                ),
                label=i.label,
            )
            for i in interactions
        )
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Classicals        ... ", v=4)
        classicals = ClassicalList(
            *builtin_cls,
            *(c.to(**bdd) for c in dict.fromkeys(self.classical)),
        ).components
        cls_terms = tuple(
            _classical_term(c, numbers, ihelp, bdd) for c in classicals
        )
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Integrals         ... ", v=4)
        h0_s: H0Setup | None = None
        int_s: IntegralSetup | None = None
        refocc: Tensor | None = None
        if config.ints.level >= labels.INTLEVEL_OVERLAP:
            h0_s = _xtb.setup_h0(numbers, par, ihelp, **bdd)
            refocc = _xtb.setup_refocc(numbers, par, **bdd)
            ikw = {
                "driver_type": config.ints.driver,
                "intlevel": config.ints.level,
                "algorithm": config.ints.algorithm,
                **bdd,
            }
            int_s = setup_integral_evaluation(numbers, par, ihelp, **ikw)
        OutputHandler.write_stdout("done\n", v=4)

        system = System(
            numbers=numbers,
            ihelp=ihelp,
            config=config,
            _dtype=bdd["dtype"],
            integral_setup=int_s,
            h0_setup=h0_s,
            refocc=refocc,
            classical_terms=cls_terms,
            interaction_terms=int_terms,
        )
        if bdd == rdd:
            return system
        return system.to(**rdd)
