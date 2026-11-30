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
Coulomb: Isotropic second-order electrostatic energy (ES2)
==========================================================

This module implements the second-order electrostatic energy for GFN1-xTB.

Example
-------
.. code-block:: python

    import torch
    from dxtb import GFN1_XTB, IndexHelper
    from dxtb.components.coulomb import ES2, new_es2

    # Define atomic numbers, positions, and atomic charges
    numbers = torch.tensor([14, 1, 1, 1, 1])
    positions = torch.tensor([
        [+0.00000000000000, -0.00000000000000, +0.00000000000000],
        [+1.61768389755830, +1.61768389755830, -1.61768389755830],
        [-1.61768389755830, -1.61768389755830, -1.61768389755830],
        [+1.61768389755830, -1.61768389755830, +1.61768389755830],
        [-1.61768389755830, +1.61768389755830, +1.61768389755830],
    ])

    qat = torch.tensor([
        -8.41282505804719e-2,
        2.10320626451180e-2,
        2.10320626451178e-2,
        2.10320626451179e-2,
        2.10320626451179e-2,
    ])

    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    base = new_es2(torch.unique(numbers), GFN1_XTB)
    es = base.replace(shell_resolved=False)
    cache = es.get_cache(numbers=numbers, positions=positions, ihelp=ihelp)
    e = es.get_monopole_atom_energy(cache, qat)

    torch.set_printoptions(precision=7)
    print(torch.sum(e, dim=-1))  # Output: tensor(0.0005078)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tad_mctc import storch
from tad_mctc.batch import real_pairs
from tad_mctc.exceptions import DeviceError
from tad_mctc.tree import Node, child, context

from dxtb import IndexHelper
from dxtb._src.constants import xtb
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.typing import DD, Any, Tensor, TensorOrTensors, override
from dxtb._src.utils.scattergather import wrap_gather
from dxtb._src.utils.tensors import normalize_device

from ..base import Interaction, InteractionCache
from .average import AveragingFunction, averaging_function, harmonic_average

__all__ = [
    "ES2",
    "ES2Setup",
    "LABEL_ES2",
    "build_es2_cache",
    "build_es2_coulomb",
    "new_es2",
    "setup_es2",
]


LABEL_ES2 = "ES2"
"""Label for the 'ES2' interaction, coinciding with the class name."""


@dataclass(frozen=True, eq=False)
class _UnhashableAveragingContext:
    """Hashable identity context for a user callable lacking ``__hash__``."""

    function: AveragingFunction

    def __hash__(self) -> int:
        return id(self.function)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _UnhashableAveragingContext)
            and self.function is other.function
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        return self.function(*args, **kwargs)


def _hashable_average(average: AveragingFunction) -> AveragingFunction:
    """Wrap an unhashable averaging callable so it can be a context field."""
    try:
        hash(average)
    except TypeError:
        return _UnhashableAveragingContext(average)
    return average


class ES2Setup(Node):
    """
    Numbers-dependent data of the second-order electrostatics.

    The Coulomb matrix is atom- or shell-resolved; all per-site fields refer to
    atoms or shells accordingly (``nsite`` is ``nat`` or ``nsh``).
    """

    pair_mask: Tensor = child(keep_dtype=True)
    """Pairs of real sites without the diagonal (shape: ``(..., nsite, nsite)``)."""

    mask: Tensor = child(keep_dtype=True)
    """Pairs of real sites including the diagonal (shape: ``(..., nsite, nsite)``)."""

    hubbard: Tensor = child()
    """Hubbard parameters (chemical hardnesses) of all sites (shape: ``(..., nsite)``)."""

    shells_to_atom: Tensor | None = child(keep_dtype=True)
    """Atom of every shell, ``None`` if atom-resolved (shape: ``(..., nsh)``)."""

    gexp: Tensor = child()
    """Exponent of the second-order Coulomb interaction."""

    average: AveragingFunction = context()
    """Function to use for averaging the Hubbard parameters."""

    shell_resolved: bool = context()
    """Whether the Coulomb matrix is shell-resolved."""

    def _normalize(self) -> dict[str, Any]:
        average = _hashable_average(self.average)
        return {} if average is self.average else {"average": average}


class ES2Cache(InteractionCache):
    """
    Cache for Coulomb matrix in ES2.
    """

    mat: Tensor = child()
    """Coulomb matrix."""

    shell_resolved: bool = context(default=True)
    """Electrostatics is shell-resolved (default: ``True``)."""


class ES2(Interaction):
    """
    Isotropic second-order electrostatic energy (ES2).
    """

    hubbard: Tensor = child()
    """Hubbard parameters of all elements."""

    lhubbard: Tensor | None = child(default=None)
    """
    Shell-resolved scaling factors for Hubbard parameters.

    :default: ``None`` (i.e., no shell resolution).
    """

    average: AveragingFunction = context(default=harmonic_average)
    """
    Function to use for averaging the Hubbard parameters.

    :default: :func:`dxtb._src.components.interactions.average.harmonic_average`
    """

    gexp: Tensor = child(default=None)
    """
    Exponent of the second-order Coulomb interaction.

    :default: 2.0 (filled in on construction)
    """

    shell_resolved: bool = context(default=True)
    """
    Whether electrostatics is shell-resolved; always ``False`` without
    ``lhubbard``.

    :default: ``True``
    """

    def _normalize(self) -> dict[str, Any]:
        updates = super()._normalize()
        if self.gexp is None:
            updates["gexp"] = torch.tensor(
                xtb.DEFAULT_ES2_GEXP,
                device=self.hubbard.device,
                dtype=self.hubbard.dtype,
            )
        if self.shell_resolved and self.lhubbard is None:
            updates["shell_resolved"] = False
        average = _hashable_average(self.average)
        if average is not self.average:
            updates["average"] = average
        return updates

    # pylint: disable=unused-argument
    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> ES2Cache:
        """
        Obtain the cache object containing the Coulomb matrix.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        ES2Cache
            Cache object for second order electrostatics.

        Note
        ----
        The cache of an interaction requires ``positions`` as they do not change
        during the self-consistent charge iterations.
        """
        if numbers is None:
            raise ValueError("Atomic numbers are required for ES2 cache.")
        if positions is None:
            raise ValueError("Positions are required for ES2 cache.")
        if ihelp is None:
            raise ValueError("IndexHelper is required for ES2 cache creation.")

        return self.build_cache(self.get_setup(numbers, ihelp), positions)

    @override
    def get_setup(self, numbers: Tensor, ihelp: IndexHelper) -> ES2Setup:
        """
        Build the ES2 setup, i.e., the data that depends only on the atomic
        numbers.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        ES2Setup
            Setup of the interaction.
        """
        return setup_es2(
            numbers,
            self.hubbard,
            ihelp,
            lhubbard=self.lhubbard,
            gexp=self.gexp,
            average=self.average,
            shell_resolved=self.shell_resolved,
        )

    @override
    def build_cache(
        self,
        setup: ES2Setup,
        positions: Tensor | None,
        *,
        energy_only: bool = False,
    ) -> ES2Cache:
        """
        Build the Coulomb matrix for one geometry.

        Parameters
        ----------
        setup : ES2Setup
            Setup from :meth:`get_setup`.
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        energy_only : bool, optional
            Not used; the cache is the same for energies and potentials.
            Defaults to ``False``.

        Returns
        -------
        ES2Cache
            Cache object for second order electrostatics.

        Raises
        ------
        ValueError
            No positions are given.
        """
        if positions is None:
            raise ValueError("Positions are required for the ES2 cache.")
        return build_es2_cache(setup, positions)

    def get_atom_coulomb_matrix(
        self, numbers: Tensor, positions: Tensor, ihelp: IndexHelper
    ) -> Tensor:
        """
        Calculate the atom-resolved Coulomb matrix.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Coulomb matrix.
        """
        setup = setup_es2(
            numbers,
            self.hubbard,
            ihelp,
            gexp=self.gexp,
            average=self.average,
            shell_resolved=False,
        )
        return build_es2_coulomb(setup, positions)

    def get_shell_coulomb_matrix(
        self, numbers: Tensor, positions: Tensor, ihelp: IndexHelper
    ) -> Tensor:
        """
        Calculate the Coulomb matrix.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        Tensor
            Coulomb matrix.
        """
        setup = setup_es2(
            numbers,
            self.hubbard,
            ihelp,
            lhubbard=self.lhubbard,
            gexp=self.gexp,
            average=self.average,
            shell_resolved=True,
        )
        return build_es2_coulomb(setup, positions)

    @override
    def get_monopole_atom_energy(
        self, cache: ES2Cache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the atom-resolved energy. Zero if this interaction is
        shell-resolved.

        Parameters
        ----------
        cache : ES2Cache
            Cache object for second order electrostatics.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved energy.
        """
        return (
            0.5 * qat * self.get_monopole_atom_potential(cache, qat)
            if not cache.shell_resolved
            else torch.zeros_like(qat)
        )

    @override
    def get_monopole_shell_energy(
        self, cache: ES2Cache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the shell-resolved energy. Zero if this interaction is only
        atom-resolved.

        Parameters
        ----------
        cache : ES2Cache
            Cache object for second order electrostatics.
        qat : Tensor
            Shell-resolved partial charges (shape: ``(..., nsh)``).

        Returns
        -------
        Tensor
            Shell-resolved energy.
        """
        return (
            0.5 * qat * self.get_monopole_shell_potential(cache, qat)
            if cache.shell_resolved
            else torch.zeros_like(qat)
        )

    @override
    def get_monopole_atom_potential(
        self,
        cache: ES2Cache,
        qat: Tensor,
    ) -> Tensor:
        """
        Calculate atom-resolved potential. Zero if this interaction is
        shell-resolved.

        Parameters
        ----------
        cache : ES2Cache
            Cache object for second order electrostatics.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved potential.
        """
        return (
            torch.zeros_like(qat)
            if cache.shell_resolved
            else (cache.mat @ qat.unsqueeze(-1)).squeeze(-1)
        )

    @override
    def get_monopole_shell_potential(
        self,
        cache: ES2Cache,
        qsh: Tensor,
    ) -> Tensor:
        """
        Calculate shell-resolved potential. Zero if this interaction is only
        atom-resolved.

        Parameters
        ----------
        cache : ES2Cache
            Cache object for second order electrostatics.
        qsh : Tensor
            Shell-resolved partial charges.

        Returns
        -------
        Tensor
            Shell-resolved potential.
        """
        return (
            (cache.mat @ qsh.unsqueeze(-1)).squeeze(-1)
            if cache.shell_resolved
            else torch.zeros_like(qsh)
        )

    @override
    def get_atom_gradient(
        self,
        charges: Tensor,
        positions: Tensor,
        cache: ES2Cache,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Calculates nuclear gradient of an second order electrostatic energy
        contribution via PyTorch's autograd engine.

        Parameters
        ----------
        charges : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).
        positions : Tensor
            Nuclear positions. Needs ``requires_grad=True``.
        cache : ES2Cache
            Cache object for second order electrostatics.
        grad_outputs : Tensor | None
            Gradient of previous computation, i.e., "vector" in VJP of this
            gradient computation. Defaults to ``None``.

        Returns
        -------
        Tensor
            Nuclear gradient of energy.

        Raises
        ------
        RuntimeError
            ``positions`` tensor does not have ``requires_grad=True``.
        """
        if cache.shell_resolved:
            return torch.zeros_like(positions)

        energy = self.get_monopole_atom_energy(cache, charges)
        return self._gradient(
            energy,
            positions,
            grad_outputs=grad_outputs,
            retain_graph=retain_graph,
            create_graph=create_graph,
        )

    @override
    def get_shell_gradient(
        self,
        charges: Tensor,
        positions: Tensor,
        cache: ES2Cache,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Calculates nuclear gradient of an second order electrostatic energy
        contribution via PyTorch's autograd engine.

        Parameters
        ----------
        charges : Tensor
            Shell-resolved partial charges.
        positions : Tensor
            Nuclear positions. Needs ``requires_grad=True``.
        cache : ES2Cache
            Cache object for second order electrostatics.
        grad_out : Tensor | None
            Gradient of previous computation, i.e., "vector" in VJP of this
            gradient computation.

        Returns
        -------
        Tensor
            Nuclear gradient of energy.

        Raises
        ------
        RuntimeError
            ``positions`` tensor does not have ``requires_grad=True``.
        """
        if not cache.shell_resolved:
            return torch.zeros_like(positions)

        energy = self.get_monopole_shell_energy(cache, charges)
        return self._gradient(
            energy,
            positions,
            grad_outputs=grad_outputs,
            retain_graph=retain_graph,
            create_graph=create_graph,
        )

    def _gradient(
        self,
        energy: Tensor,
        positions: Tensor,
        grad_outputs: TensorOrTensors | None = None,
        retain_graph: bool | None = True,
        create_graph: bool | None = None,
    ) -> Tensor:
        """
        Calculates nuclear gradient of an second order electrostatic energy
        contribution via PyTorch's autograd engine.

        Parameters
        ----------
        energy : Tensor
            Shell-resolved energy.
        positions : Tensor
            Nuclear positions. Needs ``requires_grad=True``.
        grad_out : Tensor | None
            Gradient of previous computation, i.e., "vector" in VJP of this
            gradient computation.

        Returns
        -------
        Tensor
            Nuclear gradient of energy.

        Raises
        ------
        RuntimeError
            ``positions`` tensor does not have ``requires_grad=True``.
        """
        if positions.requires_grad is False:
            raise RuntimeError("Position tensor needs ``requires_grad=True``.")

        # avoid autograd call if energy is zero (autograd fails anyway)
        if torch.equal(energy, torch.zeros_like(energy)):
            return torch.zeros_like(positions)

        if create_graph is None:
            create_graph = torch.is_grad_enabled()

        if grad_outputs is None:
            grad_outputs = torch.ones_like(energy)

        (gradient,) = torch.autograd.grad(
            energy,
            positions,
            grad_outputs=grad_outputs,
            retain_graph=retain_graph,
            create_graph=create_graph,
        )
        return gradient


def setup_es2(
    numbers: Tensor,
    hubbard: Tensor,
    ihelp: IndexHelper,
    *,
    gexp: Tensor,
    average: AveragingFunction,
    lhubbard: Tensor | None = None,
    shell_resolved: bool = True,
) -> ES2Setup:
    """
    Gather the numbers-dependent data for the Coulomb matrix.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    hubbard : Tensor
        Hubbard parameters of the unique elements.
    ihelp : IndexHelper
        Index mapping for the basis set.
    gexp : Tensor
        Exponent of the second-order Coulomb interaction.
    average : AveragingFunction
        Function to use for averaging the Hubbard parameters.
    lhubbard : Tensor | None, optional
        Shell-resolved scaling factors for the Hubbard parameters. Required
        for a shell-resolved Coulomb matrix.
    shell_resolved : bool, optional
        Whether the Coulomb matrix is shell-resolved. Defaults to ``True``.

    Returns
    -------
    ES2Setup
        Setup for the second-order electrostatics.

    Raises
    ------
    ValueError
        If a shell-resolved setup is requested without ``lhubbard``.
    """
    if shell_resolved and lhubbard is None:
        raise ValueError("No 'lhubbard' parameters set.")

    # mask for real atom pairs; re-include diagonal for hardness
    pair_mask = real_pairs(numbers, mask_diagonal=True)
    mask = pair_mask | torch.diag_embed(
        torch.ones_like(numbers, dtype=torch.bool)
    )

    shells_to_atom = None
    if shell_resolved:
        assert lhubbard is not None
        shells_to_atom = ihelp.shells_to_atom
        pair_mask = wrap_gather(pair_mask, (-2, -1), shells_to_atom)
        mask = wrap_gather(mask, (-2, -1), shells_to_atom)
        hubbard = ihelp.spread_ushell_to_shell(
            lhubbard
        ) * ihelp.spread_uspecies_to_shell(hubbard)
    else:
        hubbard = ihelp.spread_uspecies_to_atom(hubbard)

    return ES2Setup(
        pair_mask=pair_mask,
        mask=mask,
        hubbard=hubbard,
        shells_to_atom=shells_to_atom,
        # the setup owns its tensors (keeping the autograd edge)
        gexp=gexp.clone(),
        average=average,
        shell_resolved=shell_resolved,
    )


def build_es2_cache(setup: ES2Setup, positions: Tensor) -> ES2Cache:
    """
    Build the ES2 cache, i.e., the Coulomb matrix, for given positions.

    Parameters
    ----------
    setup : ES2Setup
        Setup for the second-order electrostatics.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    ES2Cache
        Cache for the second-order electrostatics.
    """
    return ES2Cache(
        mat=build_es2_coulomb(setup, positions),
        shell_resolved=setup.shell_resolved,
    )


def build_es2_coulomb(setup: ES2Setup, positions: Tensor) -> Tensor:
    r"""
    Build the atom- or shell-resolved Coulomb matrix for given positions.

    Implements the generalized Klopman-Ohno-type damped Coulomb interaction
    (Eqs. 26 and 30 of the xTB review / GFN1-xTB & GFN2-xTB papers):

    .. math::

        \gamma_{AB, ll'} =
            \left(R_{AB}^{g_{\mathrm{exp}}}
            + \eta_{AB, ll'}^{-g_{\mathrm{exp}}}\right)^{-1 / g_{\mathrm{exp}}}

    where :math:`\eta_{AB, ll'}` is the averaged chemical hardness (Hubbard
    parameter) of shells :math:`A_l` and :math:`B_{l'}`.

    Parameters
    ----------
    setup : ES2Setup
        Setup for the second-order electrostatics.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Coulomb matrix (shape: ``(..., nsite, nsite)``).
    """
    dd: DD = {"device": positions.device, "dtype": positions.dtype}
    eps = torch.tensor(torch.finfo(positions.dtype).eps, **dd)
    zero = torch.tensor(0.0, **dd)

    distances = storch.cdist(positions, positions, p=2)
    if setup.shells_to_atom is not None:
        distances = wrap_gather(distances, (-2, -1), setup.shells_to_atom)

    # all distances to the power of "gexp" (R^gexp_AB from Eq.26)
    dist_gexp = torch.where(
        setup.pair_mask,
        # eps to avoid nan in double backward (negative base?)
        torch.pow(distances + eps, setup.gexp),
        eps,
    )

    # Eq.30: averaging function for hardnesses (Hubbard parameter)
    avg = torch.where(setup.mask, setup.average(setup.hubbard + eps), eps)

    # Eq.26: Coulomb matrix
    tmp = dist_gexp + torch.where(setup.mask, torch.pow(avg, -setup.gexp), eps)
    return torch.where(setup.mask, 1.0 / torch.pow(tmp, 1.0 / setup.gexp), zero)


def new_es2(
    unique: Tensor,
    par: Param | ParamModule,
    shell_resolved: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> ES2 | None:
    """
    Create new instance of :class:`.ES2`.

    Parameters
    ----------
    unique : Tensor
        Unique elements in the Structure (shape: ``(nunique,)``).
    par : Param | ParamModule
        Parametrization of an extended tight-binding (xTB) Method.
    shell_resolved: bool
        Electrostatics is shell-resolved.

    Returns
    -------
    ES2 | None
        Instance of the ES2 class or ``None`` if no ES2 is used.
    """
    par = as_param_module(par, device=device, dtype=dtype)
    dd: DD = {"device": device, "dtype": dtype or par.dtype}

    if "charge" not in par or par.is_none("charge.effective"):
        return None

    if device is not None:
        if normalize_device(device) != unique.device:
            raise DeviceError(
                f"Passed device ({device}) and device of `unique` tensor "
                f"({unique.device}) do not match."
            )

    hubbard = par.get_elem_param(unique, "gam")
    lhubbard = (
        par.get_elem_param(unique, "lgam") if shell_resolved is True else None
    )

    return ES2(
        hubbard=hubbard.to(**dd),
        lhubbard=None if lhubbard is None else lhubbard.to(**dd),
        average=averaging_function[par.get("charge.effective.average")],
        gexp=par.get("charge.effective.gexp").to(**dd),
    )
