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

import torch

from dxtb import IndexHelper
from dxtb._src.typing import Any, Tensor, TensorOrTensors, final

from ...components.base import Component, ComponentCache
from .container import Charges, Potential

__all__ = [
    "Interaction",
    "InteractionCache",
    "InteractionPotentialPlan",
    "accumulate_interaction_potentials",
    "build_interaction_potential_plan",
    "call_monopole_hook",
    "interactions_multipole_flags",
    "validate_unique_interaction_labels",
]


def _hook_overridden(bound_method: Any, base_func: Any) -> bool:
    """Return whether ``bound_method`` overrides ``base_func``."""
    return getattr(bound_method, "__func__", bound_method) is not base_func


_MONOPOLE_MULTIPOLE_FLAGS: dict[Any, tuple[bool, bool]] = {}


def _monopole_multipole_flags(func: Any) -> tuple[bool, bool]:
    """Return ``(accepts_qdp, accepts_qqp)`` for an Interaction monopole hook."""
    cached = _MONOPOLE_MULTIPOLE_FLAGS.get(func)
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
    _MONOPOLE_MULTIPOLE_FLAGS[func] = res
    return res


def call_monopole_hook(
    method: Any,
    cache: Any,
    q: Tensor,
    qdp: Tensor | None,
    qqp: Tensor | None,
) -> Tensor:
    """Invoke a monopole potential or energy hook with optional multipoles."""
    accepts_qdp, accepts_qqp = _monopole_multipole_flags(
        getattr(method, "__func__", method)
    )
    if accepts_qdp and accepts_qqp:
        return method(cache, q, qdp=qdp, qqp=qqp)
    if accepts_qdp:
        return method(cache, q, qdp=qdp)
    if accepts_qqp:
        return method(cache, q, qqp=qqp)
    return method(cache, q)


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

    .. warning::

        Never overwrite the ``get_potential``, ``get_energy`` and
        ``get_gradient`` methods in the subclass. These methods collect the
        respective variable for their (internally-handled) evaluation.

    Additionally, a ``get_cache`` method is required that precalculates and
    returns per-geometry, charge-independent setup data to avoid repeated
    calculations during the SCF iterations.

    Example
    -------
    The third-order electrostatics :class:`~dxtb.components.coulomb.ES3`
    implements ``get_monopole_atom_energy``, ``get_monopole_shell_energy``,
    ``get_monopole_atom_potential``, and ``get_monopole_shell_potential``
    alongside ``get_cache``. Nuclear and parameter derivatives are obtained
    automatically via PyTorch autograd / ``torch.func``.
    """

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
        :meth:`build_cache`: a :class:`~dxtb.calculators.System` builds their
        setup once and their cache for each geometry from it. Any other
        interaction, including a subclass of a built-in, builds its cache with
        :meth:`get_cache` for each geometry; the System does not call this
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
        self,
        setup: Any,
        positions: Tensor | None,
        *,
        energy_only: bool = False,
    ) -> InteractionCache:
        """
        Build the cache for one geometry from the setup of :meth:`get_setup`.

        Parameters
        ----------
        setup : Any
            Setup of the interaction from :meth:`get_setup`.
        positions : Tensor | None
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        energy_only : bool, optional
            Whether the cache is only used for energies (no potentials).
            Interactions may then skip data that only potentials need.
            Defaults to ``False``.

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
        plan = _build_pair_potential_plan(((self, cache),), (self.label,))
        vm, vd, vq = plan._eval_items(
            ((self, cache),),
            charges.mono,
            charges.dipole,
            charges.quad,
            ihelp,
            is_pairs=True,
        )
        return Potential(mono=vm, dipole=vd, quad=vq, label=plan.labels_out)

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
        has_qp = charges.quad is not None and _hook_overridden(
            self.get_quadrupole_atom_energy,
            Interaction.get_quadrupole_atom_energy,
        )

        qsh = ihelp.reduce_orbital_to_shell(charges.mono)
        qat = ihelp.reduce_shell_to_atom(qsh)
        e: Tensor | None = None
        if has_at:
            e = call_monopole_hook(
                self.get_monopole_atom_energy,
                cache,
                qat,
                charges.dipole,
                charges.quad,
            )
        if has_sh:
            esh = call_monopole_hook(
                self.get_monopole_shell_energy,
                cache,
                qsh,
                charges.dipole,
                charges.quad,
            )
            esh_at = ihelp.reduce_shell_to_atom(esh)
            e = esh_at if e is None else (e + esh_at)
        if has_dp:
            edp = self.get_dipole_atom_energy(
                cache, qat=qat, qdp=charges.dipole, qqp=charges.quad
            )
            e = edp if e is None else (e + edp)
        if has_qp:
            eqp = self.get_quadrupole_atom_energy(
                cache, qat=qat, qdp=charges.dipole, qqp=charges.quad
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
        """
        return torch.zeros_like(qat)

    ##########################################################################

    @final
    def get_gradient(
        self,
        charges: Charges,
        positions: Tensor,
        cache: InteractionCache,
        ihelp: IndexHelper,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Compute the nuclear gradient using orbital-resolved charges.

        Note
        ----
        This method calls both :meth:`.get_atom_gradient` and
        :meth:`.get_shell_gradient` and adds up both gradients. Hence, one of
        the contributions must be zero.

        Parameters
        ----------
        charges : Tensor
            Orbital-resolved partial charges.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : InteractionCache
            Restart data for the interaction.
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Nuclear gradient for each atom.
        """
        qao = charges.mono.detach()

        qsh = ihelp.reduce_orbital_to_shell(qao)
        gsh = self.get_shell_gradient(
            qsh, positions, cache, grad_outputs, retain_graph, create_graph
        )

        qat = ihelp.reduce_shell_to_atom(qsh)
        gat = self.get_atom_gradient(
            qat, positions, cache, grad_outputs, retain_graph, create_graph
        )

        return gsh + gat

    def get_atom_gradient(
        self,
        charges: Tensor,
        positions: Tensor,
        cache: InteractionCache,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Return zero gradient.

        This method should be implemented by the subclass.
        However, returning zeros here serves three purposes:

        - the interaction can (theoretically) be empty
        - the gradient of the interaction is indeed zero and thus requires no
          gradient implementation (one can, however, implement a method that
          returns zeros to make this more obvious)
        - the interaction always uses shell-resolved charges and atom-resolved
          charges are never required

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates (for shape of gradient).

        Returns
        -------
        Tensor
            Nuclear gradient for each atom.
        """
        return torch.zeros_like(positions)

    def get_shell_gradient(
        self,
        charges: Tensor,
        positions: Tensor,
        cache: InteractionCache,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Return zero gradient.

        This method should be implemented by the subclass.
        However, returning zeros here serves three purposes:

        - the interaction can (theoretically) be empty
        - the gradient of the interaction is indeed zero and thus requires no
          gradient implementation (one can, however, implement a method that
          returns zeros to make this more obvious)
        - the interaction always uses atom-resolved charges and shell-resolved
          charges are never required

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates (for shape of gradient).

        Returns
        -------
        Tensor
            Nuclear gradient for each atom.
        """
        return torch.zeros_like(positions)


def validate_unique_interaction_labels(
    interactions: Sequence[Interaction],
) -> None:
    """Reject distinct ``Interaction`` instances that share the same label."""
    seen_by_label: dict[str, Interaction] = {}
    for interaction in interactions:
        previous = seen_by_label.get(interaction.label)
        if previous is not None and previous is not interaction:
            raise ValueError(
                "Distinct interactions in a single System share the "
                f"label '{interaction.label}'."
            )
        seen_by_label[interaction.label] = interaction


def _call_raw_monopole(
    fn: Any,
    comp: Any,
    cache: Any,
    q: Tensor,
    ad: bool,
    aq: bool,
    qdp: Tensor | None,
    qqp: Tensor | None,
) -> Tensor:
    if not ad and not aq:
        return fn(comp, cache, q)
    if ad and aq:
        return fn(comp, cache, q, qdp=qdp, qqp=qqp)
    if ad:
        return fn(comp, cache, q, qdp=qdp)
    return fn(comp, cache, q, qqp=qqp)


@dataclass(frozen=True)
class InteractionPotentialPlan:
    """Pre-resolved hook dispatch plan for ``InteractionEntry`` sequences."""

    labels_out: tuple[str, ...]
    needs_dipole: bool
    needs_quad: bool
    need_sh: bool
    need_at: bool
    has_custom_get_pot: bool
    sh_ops: tuple[tuple[int, Any, bool, bool], ...]
    at_ops: tuple[tuple[int, Any, bool, bool], ...]
    dp_ops: tuple[tuple[int, Any], ...]
    qp_ops: tuple[tuple[int, Any], ...]

    def _eval_items(
        self,
        items: Sequence[Any],
        mono: Tensor,
        dipole: Tensor | None,
        quad: Tensor | None,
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
        vsh: Tensor | None = None
        vat: Tensor | None = None
        vdip: Tensor | None = None
        vquad: Tensor | None = None
        for idx, fn, ad, aq in self.sh_ops:
            assert qsh is not None
            it = items[idx]
            comp, cache = it if is_pairs else (it.component, it.cache)
            cur = _call_raw_monopole(fn, comp, cache, qsh, ad, aq, dipole, quad)
            vsh = cur if vsh is None else (vsh + cur)
        for idx, fn, ad, aq in self.at_ops:
            assert qat is not None
            it = items[idx]
            comp, cache = it if is_pairs else (it.component, it.cache)
            cur = _call_raw_monopole(fn, comp, cache, qat, ad, aq, dipole, quad)
            vat = cur if vat is None else (vat + cur)
        for idx, fn in self.dp_ops:
            assert qat is not None
            it = items[idx]
            comp, cache = it if is_pairs else (it.component, it.cache)
            cur = fn(comp, cache, qat, dipole, quad)
            if cur is not None:
                vdip = cur if vdip is None else (vdip + cur)
        for idx, fn in self.qp_ops:
            assert qat is not None
            it = items[idx]
            comp, cache = it if is_pairs else (it.component, it.cache)
            cur = fn(comp, cache, qat, dipole, quad)
            if cur is not None:
                vquad = cur if vquad is None else (vquad + cur)

        if vat is not None:
            vat_sh = ihelp.spread_atom_to_shell(vat)
            vsh = vat_sh if vsh is None else (vsh + vat_sh)
        vmono = (
            torch.zeros_like(mono)
            if vsh is None
            else ihelp.spread_shell_to_orbital(vsh)
        )
        if vquad is not None and vdip is None:
            assert qat is not None
            vdip = qat.new_zeros((*qat.shape, 3))
        return vmono, vdip, vquad

    def eval_tensors(
        self,
        entries: Sequence[Any],
        mono: Tensor,
        dipole: Tensor | None,
        quad: Tensor | None,
        ihelp: IndexHelper,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Evaluate raw ``(vmono, vdip, vquad)`` across ``InteractionEntry`` items."""
        if not entries:
            return torch.zeros_like(mono), None, None
        if self.has_custom_get_pot:
            pot = self.eval_potential(
                entries, Charges(mono=mono, dipole=dipole, quad=quad), ihelp
            )
            assert pot.mono is not None
            return pot.mono, pot.dipole, pot.quad
        return self._eval_items(
            entries, mono, dipole, quad, ihelp, is_pairs=False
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
            charges.quad,
            ihelp,
        )
        return Potential(mono=vm, dipole=vd, quad=vq, label=self.labels_out)


def _build_pair_potential_plan(
    pairs: Sequence[tuple[Any, Any]], labels_out: tuple[str, ...]
) -> InteractionPotentialPlan:
    need_dip = False
    need_quad = False
    has_custom = False
    sh_ops: list[tuple[int, Any, bool, bool]] = []
    at_ops: list[tuple[int, Any, bool, bool]] = []
    dp_ops: list[tuple[int, Any]] = []
    qp_ops: list[tuple[int, Any]] = []

    for idx, (comp, cache) in enumerate(pairs):
        cls = type(comp)
        inst_dict = getattr(comp, "__dict__", {})
        if (
            not isinstance(comp, Interaction)
            or cls.get_potential is not Interaction.get_potential
            or "get_potential" in inst_dict
            or "get_monopole_shell_potential" in inst_dict
            or "get_monopole_atom_potential" in inst_dict
            or "get_dipole_atom_potential" in inst_dict
            or "get_quadrupole_atom_potential" in inst_dict
        ):
            has_custom = True
            need_dip = True
            need_quad = True
            continue
        sh_res = getattr(cache, "shell_resolved", None)
        if (
            sh_res is not False
            and cls.get_monopole_shell_potential
            is not Interaction.get_monopole_shell_potential
        ):
            fn = cls.get_monopole_shell_potential
            ad, aq = _monopole_multipole_flags(fn)
            need_dip = need_dip or ad
            need_quad = need_quad or aq
            sh_ops.append((idx, fn, ad, aq))
        if (
            sh_res is not True
            and cls.get_monopole_atom_potential
            is not Interaction.get_monopole_atom_potential
        ):
            fn = cls.get_monopole_atom_potential
            ad, aq = _monopole_multipole_flags(fn)
            need_dip = need_dip or ad
            need_quad = need_quad or aq
            at_ops.append((idx, fn, ad, aq))
        if (
            cls.get_dipole_atom_potential
            is not Interaction.get_dipole_atom_potential
        ):
            need_dip = True
            need_quad = True
            dp_ops.append((idx, cls.get_dipole_atom_potential))
        if (
            cls.get_quadrupole_atom_potential
            is not Interaction.get_quadrupole_atom_potential
        ):
            need_dip = True
            need_quad = True
            qp_ops.append((idx, cls.get_quadrupole_atom_potential))

    return InteractionPotentialPlan(
        labels_out=labels_out,
        needs_dipole=need_dip,
        needs_quad=need_quad,
        need_sh=bool(sh_ops),
        need_at=bool(at_ops or dp_ops or qp_ops),
        has_custom_get_pot=has_custom,
        sh_ops=tuple(sh_ops),
        at_ops=tuple(at_ops),
        dp_ops=tuple(dp_ops),
        qp_ops=tuple(qp_ops),
    )


def build_interaction_potential_plan(
    entries: Sequence[Any],
) -> InteractionPotentialPlan:
    """Validate labels and build a reusable ``InteractionPotentialPlan``."""
    labels_out: list[str] = []
    seen_labels: set[str] = set()
    pairs: list[tuple[Any, Any]] = []
    for ent in entries:
        lbl = ent.component.label
        if lbl:
            if lbl in seen_labels:
                raise ValueError(
                    f"A property with label in {(lbl,)!r} already exists in "
                    "the Container."
                )
            seen_labels.add(lbl)
            labels_out.append(lbl)
        pairs.append((ent.component, ent.cache))
    return _build_pair_potential_plan(pairs, tuple(labels_out))


def interactions_multipole_flags(entries: Sequence[Any]) -> tuple[bool, bool]:
    """Return ``(needs_dipole, needs_quad)`` for potential evaluation on ``entries``."""
    plan = _build_pair_potential_plan(
        tuple((e.component, e.cache) for e in entries), ()
    )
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
