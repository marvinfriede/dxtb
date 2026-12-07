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
# pylint: disable=assignment-from-none
"""
Provides base class for interactions in the extended tight-binding Hamiltonian.
The `Interaction` class is not purely abstract as its methods return zero.
"""

# pylint: disable=unused-argument

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, final

import torch
from tad_mctc.typing import Tensor

from dxtb import IndexHelper

from ...components.base import Component, ComponentCache
from ...constants.labels.integrals import (
    INTLEVEL_DIPOLE,
    INTLEVEL_QUADRUPOLE,
)
from .container import Charges, Potential

__all__ = [
    "Interaction",
    "InteractionCache",
    "InteractionPotentialPlan",
    "accumulate_interaction_potentials",
    "build_interaction_potential_plan",
    "call_multipole_hook",
    "interactions_multipole_flags",
]


def _hook_overridden(bound_method: Any, base_func: Any) -> bool:
    """Return whether ``bound_method`` overrides ``base_func``."""
    return getattr(bound_method, "__func__", bound_method) is not base_func


_HOOK_MULTIPOLE_FLAGS: dict[Any, tuple[bool, bool]] = {}

_DIPOLE_HOOKS = ("get_dipole_atom_energy", "get_dipole_atom_potential")
"""Hooks that need the atomic dipole moments (dipole integrals)."""

_QUADRUPOLE_HOOKS = (
    "get_quadrupole_atom_energy",
    "get_quadrupole_atom_potential",
)
"""Hooks that need the atomic quadrupole moments (quadrupole integrals)."""


def _hook_multipole_flags(func: Any) -> tuple[bool, bool]:
    """
    Return ``(accepts_qdp, accepts_qqp)`` for an :class:`Interaction` hook.

    A hook accepts the atomic dipole moments ``qdp`` (quadrupole moments
    ``qqp``) if its signature names ``qdp`` (``qqp``) as a parameter that can
    be passed by keyword, or if it takes ``**kwargs``. This rule applies to the
    monopole energy hooks and to all potential hooks; see
    :class:`Interaction`.

    Parameters
    ----------
    func : Any
        Hook function (unbound).

    Returns
    -------
    tuple[bool, bool]
        Whether the hook accepts ``qdp`` and ``qqp``.
    """
    cached = _HOOK_MULTIPOLE_FLAGS.get(func)
    if cached is not None:
        return cached

    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        res = (True, True)
    else:
        if any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            res = (True, True)
        else:
            res = (
                "qdp" in params
                and params["qdp"].kind != inspect.Parameter.POSITIONAL_ONLY,
                "qqp" in params
                and params["qqp"].kind != inspect.Parameter.POSITIONAL_ONLY,
            )

    _HOOK_MULTIPOLE_FLAGS[func] = res
    return res


def call_multipole_hook(
    hook: Any,
    *args: Any,
    qdp: Tensor | None,
    qqp: Tensor | None,
    flags: tuple[bool, bool] | None = None,
) -> Any:
    """
    Call ``hook(*args)`` and pass the multipole moments ``qdp`` and ``qqp`` as
    keywords only if the hook accepts them (see
    :func:`_hook_multipole_flags`).

    Parameters
    ----------
    hook : Any
        Bound hook, or unbound hook with the component as first argument.
    *args : Any
        Positional arguments of the hook: ``(cache, q)`` for a bound hook,
        ``(component, cache, q)`` for an unbound one.
    qdp : Tensor | None
        Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
    qqp : Tensor | None
        Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).
    flags : tuple[bool, bool] | None, optional
        Precomputed ``(accepts_qdp, accepts_qqp)``. Defaults to ``None``,
        i.e., inspect the hook's signature.

    Returns
    -------
    Any
        Return value of the hook.
    """
    if flags is None:
        flags = _hook_multipole_flags(getattr(hook, "__func__", hook))

    accepts_qdp, accepts_qqp = flags
    kwargs: dict[str, Tensor | None] = {}
    if accepts_qdp:
        kwargs["qdp"] = qdp

    if accepts_qqp:
        kwargs["qqp"] = qqp

    return hook(*args, **kwargs)


class InteractionCache(ComponentCache):
    """
    Restart data for individual interactions, extended by subclasses as
    needed.
    """


class Interaction(Component):
    """
    Base class for defining interactions with the charge density.

    Every charge-dependent energy contribution should inherit from this class
    as it conveniently handles the different resolutions (atom, shell, orbital)
    required for all subclasses. Depending on the multipole order and
    resolution, subclasses implement one or more pairs of
    ``get_<monopole/dipole/quadrupole>_<atom/shell>_<potential/energy>`` hooks;
    hooks that are not overridden automatically evaluate to zero.

    The monopole hooks and all potential hooks receive the atomic dipole
    (``qdp``) and quadrupole (``qqp``) moments as keyword arguments only if
    their signature names them (or takes ``**kwargs``); a hook without them is
    called as ``hook(cache, q)``. A potential hook must therefore name every
    moment it uses, since the SCF iterations may skip computing moments that
    no potential hook names. The dipole and quadrupole energy hooks are always
    called with ``qat``, ``qdp``, and ``qqp`` as keywords.

    .. warning::

        Never overwrite the ``get_potential`` and ``get_energy`` methods in
        the subclass. These methods collect the respective variable for their
        (internally-handled) evaluation.

    Additionally, a ``get_cache`` method is required that precalculates and
    returns per-geometry, charge-independent setup data to avoid repeated
    calculations during the SCF iterations.

    An interaction that uses atomic dipole or quadrupole moments declares the
    integrals it needs in :attr:`int_level`; the
    :class:`~dxtb.calculators.Model` raises the integral level accordingly.
    Overriding a dipole (quadrupole) hook requires at least
    ``INTLEVEL_DIPOLE`` (``INTLEVEL_QUADRUPOLE``).

    Example
    -------
    The third-order electrostatics :class:`~dxtb.components.coulomb.ES3`
    implements ``get_monopole_atom_energy``, ``get_monopole_shell_energy``,
    ``get_monopole_atom_potential``, and ``get_monopole_shell_potential``
    alongside ``get_cache``. Nuclear and parameter derivatives are obtained
    automatically via PyTorch autograd / ``torch.func``.

    Raises
    ------
    TypeError
        A subclass overrides a dipole or quadrupole hook but declares a lower
        :attr:`int_level`.
    """

    int_level: ClassVar[int] = 0
    """
    Lowest integral level the interaction needs (see
    :mod:`dxtb.labels`). Without dipole (quadrupole) integrals, the atomic
    dipole (quadrupole) moments are ``None`` and the corresponding hooks are
    skipped.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for level, hooks in (
            (INTLEVEL_QUADRUPOLE, _QUADRUPOLE_HOOKS),
            (INTLEVEL_DIPOLE, _DIPOLE_HOOKS),
        ):
            overridden = [
                h
                for h in hooks
                if getattr(cls, h) is not getattr(Interaction, h)
            ]
            if overridden and cls.int_level < level:
                raise TypeError(
                    f"{cls.__qualname__} overrides {', '.join(overridden)} "
                    f"but declares int_level={cls.int_level}; set "
                    f"`int_level = {level}` or higher."
                )

    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> InteractionCache:
        """
        Create restart data for individual interactions.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty :class:`.Interaction` by returning an empty
        :class:`.InteractionCache`.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        ihelp: IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        InteractionCache
            Restart data for the interaction.
        """
        return InteractionCache()

    def get_setup(self, numbers: Tensor, ihelp: IndexHelper) -> Any:
        """
        Build the setup of the interaction, i.e., the data that depends only
        on the atomic numbers.

        The built-in interactions implement this method together with
        :meth:`build_cache`: an :class:`~dxtb.components.InteractionList`
        (e.g. of a :class:`~dxtb.calculators.System`) builds their setup once
        and their cache for each geometry from it. Any other interaction,
        including a subclass of a built-in, builds its cache with
        :meth:`get_cache` for each geometry; the list does not call this
        method for it. Here, the interaction has no setup.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Any
            Setup of the interaction, or ``None``.
        """
        return None

    def build_cache(
        self, setup: Any, positions: Tensor | None
    ) -> InteractionCache:
        """
        Build the cache for one geometry from the setup of :meth:`get_setup`.

        Parameters
        ----------
        setup : Any
            Setup of the interaction from :meth:`get_setup`.
        positions : Tensor | None
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

        Returns
        -------
        InteractionCache
            Restart data for the interaction.

        Raises
        ------
        NotImplementedError
            The interaction has no setup (see :meth:`get_setup`).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no setup; build its cache with "
            "get_cache."
        )

    @final
    def get_potential(
        self,
        cache: InteractionCache,
        charges: Charges,
        ihelp: IndexHelper,
    ) -> Potential:
        """
        Compute the potential from the charges, all quantities are orbital-resolved.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        charges : Charges
            Orbital-resolved partial charges.
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Potential
            Orbital- and multipole-resolved potentials.
        """
        assert charges.mono is not None
        plan = _build_pair_potential_plan(((self, cache),))
        vm, vd, vq = plan._eval_items(
            ((self, cache),),
            charges.mono,
            charges.dipole,
            charges.quadrupole,
            ihelp,
            is_pairs=True,
        )
        return Potential(mono=vm, dipole=vd, quadrupole=vq)

    def get_monopole_shell_potential(
        self,
        cache: InteractionCache,
        qsh: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Compute the potential from the charges, all quantities are shell-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qsh : Tensor
            Shell-resolved partial charges.

        Returns
        -------
        Tensor
            Potential vector for each atom partial charge.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return torch.zeros_like(qsh)

    def get_monopole_atom_potential(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Compute the potential from the charges, all quantities are atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Atom-resolved potential vector for each atom partial charge.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return torch.zeros_like(qat)

    def get_dipole_atom_potential(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor | None:
        """
        Compute the dipole potential. All quantities are atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning None.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor | None
            Atom-resolved potential vector for each atom or None if not needed.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return None

    def get_quadrupole_atom_potential(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor | None:
        """
        Compute the quadrupole potential. All quantities are atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning None.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor | None
            Atom-resolved potential vector for each atom or None if not needed.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return None

    ##########################################################################

    @final
    def get_energy(
        self, cache: InteractionCache, charges: Charges, ihelp: IndexHelper
    ) -> Tensor:
        """
        Compute the energy from the charges, all quantities are
        orbital-resolved.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        charges : Charges
            Collection of charges. Monopolar partial charges are
            orbital-resolved.
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Atom-resolved energy vector.

        Note
        ----
        The subclasses of :class:`dxtb.components.base.Interaction` should
        implement the `get_<type>_energy` methods. If they are not implemented
        in the subclass, they will evaluate to zero.
        """
        if charges.mono is None:
            raise RuntimeError(
                "Charge collection is empty. At least monopolar partial "
                "charges are required."
            )

        has_sh = _hook_overridden(
            self.get_monopole_shell_energy,
            Interaction.get_monopole_shell_energy,
        )
        has_at = _hook_overridden(
            self.get_monopole_atom_energy,
            Interaction.get_monopole_atom_energy,
        )
        has_dp = charges.dipole is not None and _hook_overridden(
            self.get_dipole_atom_energy,
            Interaction.get_dipole_atom_energy,
        )
        has_qp = charges.quadrupole is not None and _hook_overridden(
            self.get_quadrupole_atom_energy,
            Interaction.get_quadrupole_atom_energy,
        )

        qsh = ihelp.reduce_orbital_to_shell(charges.mono)
        qat = ihelp.reduce_shell_to_atom(qsh)
        e: Tensor | None = None
        if has_at:
            e = call_multipole_hook(
                self.get_monopole_atom_energy,
                cache,
                qat,
                qdp=charges.dipole,
                qqp=charges.quadrupole,
            )

        if has_sh:
            esh = call_multipole_hook(
                self.get_monopole_shell_energy,
                cache,
                qsh,
                qdp=charges.dipole,
                qqp=charges.quadrupole,
            )
            esh_at = ihelp.reduce_shell_to_atom(esh)
            e = esh_at if e is None else (e + esh_at)

        if has_dp:
            edp = self.get_dipole_atom_energy(
                cache, qat=qat, qdp=charges.dipole, qqp=charges.quadrupole
            )
            e = edp if e is None else (e + edp)

        if has_qp:
            eqp = self.get_quadrupole_atom_energy(
                cache, qat=qat, qdp=charges.dipole, qqp=charges.quadrupole
            )
            e = eqp if e is None else (e + eqp)

        return torch.zeros_like(qat) if e is None else e

    def get_monopole_atom_energy(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
        **_: Any,
    ) -> Tensor:
        """
        Compute the energy from the charges, all quantities are atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor | None, optional
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor | None, optional
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Energy vector for each atom partial charge.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return torch.zeros_like(qat)

    def get_monopole_shell_energy(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
        **_: Any,
    ) -> Tensor:
        """
        Compute the energy from the charges, all quantities are shell-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        qat : Tensor
            Shell-resolved partial charges.
        qdp : Tensor | None, optional
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor | None, optional
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Energy vector for each shell partial charge.

        Note
        ----
        ``qdp`` and ``qqp`` are only passed if an override names them (see
        :class:`Interaction`).
        """
        return torch.zeros_like(qat)

    def get_dipole_atom_energy(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Compute the energy from the atomic dipole moments, all quantities are
        atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Energy vector for each atomic dipole moment.

        Note
        ----
        This hook is always called with ``qat``, ``qdp``, and ``qqp`` as
        keywords (see :class:`Interaction`).
        """
        return torch.zeros_like(qat)

    def get_quadrupole_atom_energy(
        self,
        cache: InteractionCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Compute the energy from the atomic quadrupole moments, all quantities
        are atom-resolved.

        This method should be implemented by the subclass. Here, it serves
        only to create an empty `Interaction` by returning zeros.

        Parameters
        ----------
        cache : InteractionCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        qdp : Tensor
            Atom-resolved dipole moments (shape: ``(..., nat, 3)``).
        qqp : Tensor
            Atom-resolved quadrupole moments (shape: ``(..., nat, 6)``).

        Returns
        -------
        Tensor
            Energy vector for each atomic quadrupole moment.

        Note
        ----
        This hook is always called with ``qat``, ``qdp``, and ``qqp`` as
        keywords (see :class:`Interaction`).
        """
        return torch.zeros_like(qat)


@dataclass(frozen=True)
class InteractionPotentialPlan:
    """Pre-resolved hook dispatch plan for ``InteractionEntry`` sequences."""

    needs_dipole: bool
    needs_quad: bool
    need_sh: bool
    need_at: bool
    has_custom_get_pot: bool
    sh_ops: tuple[tuple[int, Any, bool, bool], ...]
    at_ops: tuple[tuple[int, Any, bool, bool], ...]
    dp_ops: tuple[tuple[int, Any, bool, bool], ...]
    qp_ops: tuple[tuple[int, Any, bool, bool], ...]

    def _eval_items(
        self,
        items: Sequence[Any],
        mono: Tensor,
        dipole: Tensor | None,
        quadrupole: Tensor | None,
        ihelp: IndexHelper,
        *,
        is_pairs: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        qsh = (
            ihelp.reduce_orbital_to_shell(mono)
            if (self.need_sh or self.need_at)
            else None
        )
        qat = (
            ihelp.reduce_shell_to_atom(qsh)
            if (self.need_at and qsh is not None)
            else None
        )

        def accumulate(
            ops: tuple[tuple[int, Any, bool, bool], ...], q: Tensor | None
        ) -> Tensor | None:
            # sum the potentials of the hooks ``ops`` in the order of ``items``
            total: Tensor | None = None
            for idx, fn, ad, aq in ops:
                it = items[idx]
                comp, cache = it if is_pairs else (it.component, it.cache)
                cur = call_multipole_hook(
                    fn,
                    comp,
                    cache,
                    q,
                    qdp=dipole,
                    qqp=quadrupole,
                    flags=(ad, aq),
                )
                if cur is not None:
                    total = cur if total is None else (total + cur)

            return total

        vsh = accumulate(self.sh_ops, qsh)
        vat = accumulate(self.at_ops, qat)
        vdip = accumulate(self.dp_ops, qat)
        vquad = accumulate(self.qp_ops, qat)

        if vat is not None:
            vat_sh = ihelp.spread_atom_to_shell(vat)
            vsh = vat_sh if vsh is None else (vsh + vat_sh)

        vmono = (
            torch.zeros_like(mono)
            if vsh is None
            else ihelp.spread_shell_to_orbital(vsh)
        )
        return vmono, vdip, vquad

    def eval_tensors(
        self,
        entries: Sequence[Any],
        mono: Tensor,
        dipole: Tensor | None,
        quadrupole: Tensor | None,
        ihelp: IndexHelper,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Evaluate raw ``(vmono, vdip, vquad)`` across ``InteractionEntry`` items."""
        if not entries:
            return torch.zeros_like(mono), None, None

        if self.has_custom_get_pot:
            pot = self.eval_potential(
                entries,
                Charges(mono=mono, dipole=dipole, quadrupole=quadrupole),
                ihelp,
            )
            assert pot.mono is not None
            return pot.mono, pot.dipole, pot.quadrupole

        return self._eval_items(
            entries, mono, dipole, quadrupole, ihelp, is_pairs=False
        )

    def eval_potential(
        self,
        entries: Sequence[Any],
        charges: Charges,
        ihelp: IndexHelper,
    ) -> Potential:
        """Evaluate and sum ``Potential`` across ``entries`` using pre-resolved hooks."""
        assert charges.mono is not None
        if not entries:
            return Potential(mono=torch.zeros_like(charges.mono))

        if self.has_custom_get_pot:
            pot = Potential(mono=torch.zeros_like(charges.mono))
            for ent in entries:
                pot = pot + ent.component.get_potential(
                    ent.cache, charges, ihelp
                )

            return pot

        vm, vd, vq = self.eval_tensors(
            entries,
            charges.mono,
            charges.dipole,
            charges.quadrupole,
            ihelp,
        )
        return Potential(mono=vm, dipole=vd, quadrupole=vq)


_POTENTIAL_HOOKS = (
    "get_monopole_shell_potential",
    "get_monopole_atom_potential",
    "get_dipole_atom_potential",
    "get_quadrupole_atom_potential",
)
"""Names of the potential hooks of :class:`Interaction`."""


def _build_pair_potential_plan(
    pairs: Sequence[tuple[Any, Any]],
) -> InteractionPotentialPlan:
    need_dip = False
    need_quad = False
    has_custom = False
    ops: dict[str, list[tuple[int, Any, bool, bool]]] = {
        name: [] for name in _POTENTIAL_HOOKS
    }

    for idx, (comp, cache) in enumerate(pairs):
        cls = type(comp)
        inst_dict = getattr(comp, "__dict__", {})
        if (
            not isinstance(comp, Interaction)
            or cls.get_potential is not Interaction.get_potential
            or "get_potential" in inst_dict
            or any(name in inst_dict for name in _POTENTIAL_HOOKS)
        ):
            has_custom = True
            need_dip = True
            need_quad = True
            continue

        sh_res = getattr(cache, "shell_resolved", None)
        for name in _POTENTIAL_HOOKS:
            fn = getattr(cls, name)
            if fn is getattr(Interaction, name):
                continue

            # a cache may select the shell- or atom-resolved monopole hook
            if name == "get_monopole_shell_potential" and sh_res is False:
                continue

            if name == "get_monopole_atom_potential" and sh_res is True:
                continue

            ad, aq = _hook_multipole_flags(fn)
            need_dip = need_dip or ad
            need_quad = need_quad or aq
            ops[name].append((idx, fn, ad, aq))

    sh_ops, at_ops, dp_ops, qp_ops = (
        tuple(ops[name]) for name in _POTENTIAL_HOOKS
    )
    return InteractionPotentialPlan(
        needs_dipole=need_dip,
        needs_quad=need_quad,
        need_sh=bool(sh_ops),
        need_at=bool(at_ops or dp_ops or qp_ops),
        has_custom_get_pot=has_custom,
        sh_ops=sh_ops,
        at_ops=at_ops,
        dp_ops=dp_ops,
        qp_ops=qp_ops,
    )


def build_interaction_potential_plan(
    entries: Sequence[Any],
) -> InteractionPotentialPlan:
    """Build a reusable ``InteractionPotentialPlan`` for ``entries``."""
    return _build_pair_potential_plan(
        tuple((ent.component, ent.cache) for ent in entries)
    )


def interactions_multipole_flags(entries: Sequence[Any]) -> tuple[bool, bool]:
    """Return ``(needs_dipole, needs_quad)`` for potential evaluation on ``entries``."""
    plan = build_interaction_potential_plan(entries)
    return plan.needs_dipole, plan.needs_quad


def accumulate_interaction_potentials(
    entries: Sequence[Any],
    charges: Charges,
    ihelp: IndexHelper,
) -> Potential:
    """Sum multipole potentials across ``entries`` with a single index reduction/spread."""
    assert charges.mono is not None
    if not entries:
        return Potential(mono=torch.zeros_like(charges.mono))

    return build_interaction_potential_plan(entries).eval_potential(
        entries, charges, ihelp
    )
