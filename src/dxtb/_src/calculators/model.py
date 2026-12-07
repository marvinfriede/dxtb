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
from typing import TYPE_CHECKING, Any, Callable

import torch
from tad_mctc.exceptions import StructureError
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import DD, Self, Tensor

from dxtb import IndexHelper, OutputHandler, labels
from dxtb._src import xtb as _xtb
from dxtb._src.components.base import check_dd
from dxtb._src.components.classicals import (
    Classical,
    ClassicalList,
    ClassicalListCache,
)
from dxtb._src.components.interactions import (
    Interaction,
    InteractionList,
    InteractionListSetup,
)
from dxtb._src.components.interactions.field import efield
from dxtb._src.components.interactions.field import efieldgrad as efield_grad
from dxtb._src.constants import defaults
from dxtb._src.integral.evaluation import (
    IntegralSetup,
    setup_integral_evaluation,
)
from dxtb._src.param import ParamModule
from dxtb._src.utils.tensors import unwrap_functorch_tensor
from dxtb._src.xtb import assemble_xtb_components
from dxtb._src.xtb.h0 import H0Setup
from dxtb.config import Config

if TYPE_CHECKING:
    from dxtb._src.calculators.result import Result

__all__ = ["Model", "System"]


def _func_method(fn_name: str, doc: str) -> Callable[..., Any]:
    """
    Create a :class:`System` method that calls the functional property
    evaluator ``fn_name`` with the System as its first argument.

    The evaluator is imported at call time because its module imports
    :class:`System`.

    Parameters
    ----------
    fn_name : str
        Name of the evaluator in
        :mod:`dxtb._src.calculators.properties.functional`.
    doc : str
        One-line summary of the method.

    Returns
    -------
    Callable[..., Any]
        The method.
    """

    def method(
        self: System, positions: Tensor, *args: Any, **kwargs: Any
    ) -> Any:
        from dxtb._src.calculators.properties import functional

        return getattr(functional, fn_name)(self, positions, *args, **kwargs)

    method.__name__ = fn_name.removeprefix("system_")
    method.__doc__ = (
        f"{doc}\n\nSee "
        f":func:`~dxtb._src.calculators.properties.functional.{fn_name}` "
        "for the parameters and the returned shapes."
    )
    return method


class System(Node):
    """
    Immutable PyTree setup of a single 1D molecule.

    Holds everything that depends only on the atomic numbers; the geometry
    is passed to each evaluation.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers of the molecule (shape: ``(nat,)``)."""

    ihelp: IndexHelper = child(keep_dtype=True)
    """Index mapping for the basis set."""

    config: Config = context()
    """Configuration, with the integral level raised to what is needed."""

    _dtype: torch.dtype = context(default=torch.float64)
    """Floating-point dtype, for a System that holds no float tensor."""

    integral_setup: IntegralSetup | None = child(default=None)
    """Setup of the integral evaluation (``None`` without integrals)."""

    h0_setup: H0Setup | None = child(default=None)
    """Setup of the core Hamiltonian (``None`` without integrals)."""

    refocc: Tensor | None = child(default=None)
    """Reference shell occupations (``None`` without integrals)."""

    classicals: ClassicalList = child(default_factory=ClassicalList)
    """Classical contributions in evaluation order."""

    classical_cache: ClassicalListCache = child(
        default_factory=ClassicalListCache
    )
    """Restart data of the classical contributions."""

    interactions: InteractionList = child(default_factory=InteractionList)
    """Self-consistent interactions in evaluation order."""

    interaction_setup: InteractionListSetup = child(
        default_factory=InteractionListSetup
    )
    """Setup of the built-in interactions; their cache is built from it for
    each geometry."""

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
    interactions: InteractionList, exclude: tuple[str, ...]
) -> int:
    """
    Integral level the calculation needs: the core Hamiltonian for the SCF
    (unless excluded) and the highest ``int_level`` of the interactions.
    """
    scf = labels.INTLEVEL_HCORE if not {"all", "scf"} & set(exclude) else 0
    return max((scf, *(i.int_level for i in interactions)))


def _check_extra_components(
    classical: tuple[Classical, ...], interaction: tuple[Interaction, ...]
) -> None:
    """
    Check the extra components when the :class:`Model` is created, not at its
    first :meth:`Model.setup`.

    Building the component lists validates them; the lists themselves are
    built again in :meth:`Model.setup` together with the built-in components,
    which also catches labels shared with a built-in component.

    Parameters
    ----------
    classical : tuple[Classical, ...]
        Extra classical contributions.
    interaction : tuple[Interaction, ...]
        Extra interactions.

    Raises
    ------
    TypeError
        A component does not inherit from :class:`Classical` or
        :class:`Interaction`, respectively.
    ValueError
        Distinct extra components of one kind share a label.
    """
    ClassicalList(components=classical)
    InteractionList(components=interaction)


@dataclass(frozen=True, kw_only=True, eq=False)
class Model:
    """Molecule-independent parametrization, configuration, and extra components."""

    par: ParamModule
    """Parametrization; selects the built-in components."""

    config: Config = field(default_factory=Config)
    """Configuration of the setup and the evaluation."""

    classical: tuple[Classical, ...] = ()
    """Extra classical contributions, added after the built-in ones."""

    interaction: tuple[Interaction, ...] = ()
    """Extra interactions, added after the built-in ones."""

    auto_int_level: bool = True
    """Raise the integral level to what the SCF and the interactions need."""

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

        # The extra components are used as given: they must match the
        # parameters (not converted).
        for c in (*self.classical, *self.interaction):
            name = getattr(c, "label", type(c).__name__)
            check_dd(f"The extra component '{name}'", c, self.par.dd)

        _check_extra_components(self.classical, self.interaction)
        if any(
            type(i) in (efield.ElectricField, efield_grad.ElectricFieldGrad)
            for i in self.interaction
        ):
            raise ValueError(
                "Pass field= or field_grad= instead of storing field interactions on Model."
            )

    def setup(self, numbers: Tensor) -> System:
        """
        Set up an immutable 1D single-molecule :class:`System` for ``numbers``.

        The setup is built on the device and with the dtype of the
        parameters; ``numbers`` on another device are copied there. Use
        :meth:`System.to` for another device or dtype.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers of a single molecule (shape: ``(nat,)``).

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
        pdd = par.dd

        numbers = numbers.to(par.device, copy=True)
        ihelp = IndexHelper.from_numbers(numbers, par, batch_mode=0)

        OutputHandler.write_stdout_nf(" - Interactions      ... ", v=4)
        builtin_cls, builtin_int = assemble_xtb_components(
            numbers, par, exclude=set(config.exclude), dd=pdd
        )
        interactions = InteractionList(
            components=(*builtin_int, *self.interaction)
        )

        # The integral level is raised (never lowered) to what the SCF and the
        # interactions need.
        level = _integral_level(interactions, config.exclude)
        if self.auto_int_level and level > config.ints.level:
            config = replace(config, ints=replace(config.ints, level=level))

        interaction_setup = interactions.get_setup(numbers, ihelp)
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Classicals        ... ", v=4)
        classicals = ClassicalList(components=(*builtin_cls, *self.classical))
        classical_cache = classicals.get_cache(numbers, ihelp, dd=pdd)
        OutputHandler.write_stdout("done", v=4)

        OutputHandler.write_stdout_nf(" - Integrals         ... ", v=4)
        h0_s: H0Setup | None = None
        int_s: IntegralSetup | None = None
        refocc: Tensor | None = None
        if config.ints.level >= labels.INTLEVEL_OVERLAP:
            h0_s = _xtb.setup_h0(numbers, par, ihelp, **pdd)
            refocc = _xtb.setup_refocc(numbers, par, **pdd)
            int_s = setup_integral_evaluation(
                numbers,
                par,
                ihelp,
                driver_type=config.ints.driver,
                intlevel=config.ints.level,
                algorithm=config.ints.algorithm,
                **pdd,
            )

        OutputHandler.write_stdout("done\n", v=4)

        system = System(
            numbers=numbers,
            ihelp=ihelp,
            config=config,
            _dtype=par.dtype,
            integral_setup=int_s,
            h0_setup=h0_s,
            refocc=refocc,
            classicals=classicals,
            classical_cache=classical_cache,
            interactions=interactions,
            interaction_setup=interaction_setup,
        )
        return system
