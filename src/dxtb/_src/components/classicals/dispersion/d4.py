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
Dispersion: D4
==============

DFT-D4 dispersion model.

The numbers-dependent data is gathered once into a :class:`DispersionD4Setup`
(:func:`setup_dispersion_d4`); :func:`dispersion_d4_energy` then evaluates the
energy for given positions with the D4 model of :mod:`tad_dftd`
(:class:`tad_dftd.D4Model`). The nuclear Hessian of a three-body-only D4 term
(as in GFN2-xTB) takes a faster, sparse route
(:func:`dispersion_d4_hessian`, :mod:`._d4_atm_derivatives`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from tad_mctc import Structure
from tad_mctc.autograd import is_functorch_tensor
from tad_mctc.convert import any_to_tensor
from tad_mctc.tree import Node, child, context
from tad_mctc.ncoord import erf_count
from tad_mctc.tools import is_compiling
from tad_mctc.typing import Tensor, override
from torch.utils._pytree import tree_leaves, tree_map

from dxtb import IndexHelper
from dxtb._src.scf.guess import get_eeq_guess
from tad_dftd import D4Model, Damping, defaults

from ._d4_atm_derivatives import atm_hessian
from .base import Dispersion

__all__ = [
    "LABEL_DISPERSIOND4",
    "DispersionD4",
    "DispersionD4Setup",
    "dispersion_d4_energy",
    "dispersion_d4_hessian",
    "setup_dispersion_d4",
]

LABEL_DISPERSIOND4 = "DispersionD4"
"""Label for the :class:`.DispersionD4` component, coinciding with the class name."""


class DispersionD4Setup(Node):
    """
    Numbers-dependent data of the D4 dispersion.

    The dispersion parameters (a1, a2, ...) are given in the constructor of
    the component and copied into the setup.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    param: dict[str, Tensor] = child()
    """Dispersion parameters."""

    model: D4Model = child()
    """
    D4 model: reference charges, charge scaling, element tables, cutoffs, and
    counting function of the coordination number.
    """

    damping: Damping | None = context(default=None)
    """Damping of the dispersion energy. ``None`` selects the D4 default."""


def setup_dispersion_d4(
    dispersion: DispersionD4, numbers: Tensor, **kwargs: Any
) -> DispersionD4Setup:
    """
    Gather the numbers-dependent data for the energy calculation.

    Parameters
    ----------
    dispersion : DispersionD4
        D4 dispersion component.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    **kwargs : Any
        Optional replacements of the defaults: ``model``
        (:class:`tad_dftd.D4Model` or a subclass; the default uses the
        reference charges of the component) and ``damping``
        (:class:`tad_dftd.Damping`).

    Returns
    -------
    DispersionD4Setup
        Setup for the D4 dispersion.

    Raises
    ------
    TypeError
        If ``model`` is not a :class:`tad_dftd.D4Model` or an unknown keyword
        argument is given.
    """
    model = kwargs.pop("model", None)
    if model is None:
        model = D4Model(qmodel=dispersion.ref_charges)
    elif not isinstance(model, D4Model):
        raise TypeError("D4: 'model' is not of type 'tad_dftd.D4Model'.")

    damping = kwargs.pop("damping", None)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(
            f"Unexpected D4 setup argument(s): {unknown}. Element tables, "
            "cutoffs and the counting function are fields of 'model'."
        )

    # The setup owns copies of all tensors (keeping their autograd edges).
    model = tree_map(_clone_tensor, model)
    param = {key: value.clone() for key, value in dispersion.param.items()}

    # Parameters left out take the D4 defaults, as in tad-dftd4 (tad_dftd
    # would leave the three-body term out instead, or raise).
    for key, default in _DEFAULT_PARAM:
        if key not in param:
            param[key] = torch.tensor(default, **dispersion.dd)

    return DispersionD4Setup(
        numbers=numbers,
        param=param,
        model=model.type(dispersion.dtype).to(dispersion.device),
        damping=damping,
    )


_DEFAULT_PARAM = (
    ("s6", defaults.D4_S6),
    ("s8", 0.0),
    ("s9", defaults.D4_S9),
    ("a1", defaults.A1),
    ("a2", defaults.A2),
    ("alp", defaults.D4_ALP),
)
"""Defaults of the damping parameters that a component may leave out."""


def _clone_tensor(value: Any) -> Any:
    return value.clone() if isinstance(value, Tensor) else value


def _is_active_coeff(value: Tensor | float | int | None) -> bool:
    """
    Check if a damping coefficient contributes, i.e., it is nonzero or it
    takes part in a derivative.

    A zero coefficient that requires a gradient (e.g., a trainable ``s6``)
    still counts, so that its derivative is evaluated.
    """
    if value is None:
        return False
    if isinstance(value, Tensor):
        if value.requires_grad or is_functorch_tensor(value):
            return True
        return bool((value != 0.0).any())
    return value != 0.0


def _needs_twobody(param: dict[str, Tensor]) -> bool:
    """
    Check if the two-body dispersion (and hence the EEQ charges) contributes.

    In GFN2-xTB, the two-body D4 dispersion is evaluated self-consistently
    (``DispersionD4SC``), so the classical ``DispersionD4`` sets
    ``s6 = s8 = 0`` and only contributes the charge-independent three-body
    (ATM) term. Skipping the two-body term then avoids the EEQ linear solve.
    """
    s6 = param.get("s6", defaults.D4_S6)
    return any(
        _is_active_coeff(value)
        for value in (
            s6,
            param.get("rs6"),
            param.get("s8"),
            param.get("rs8"),
            param.get("s10"),
        )
    )


_MODELLED_PARAM = frozenset(("a1", "a2", "s6", "s8", "s9", "s10", "alp"))
"""
Damping parameters that the sparse three-body Hessian models. Others (e.g.,
``rs9`` or ``alp3``) change the three-body damping.
"""


def _tensor_tracks_ad(tensor: Tensor) -> bool:
    """Check if ``tensor`` takes part in autograd or a ``torch.func`` transform."""
    return tensor.requires_grad or is_functorch_tensor(tensor)


def _is_default_model(model: D4Model) -> bool:
    """
    Check if ``model`` is the plain D4 model with default element tables,
    cutoffs, and counting function, which the sparse Hessian assumes.
    """
    return (
        type(model) is D4Model
        and model.counting_function is erf_count
        and model.cutoff == D4Model().cutoff
        and model.ref is None
        and all(
            table is None
            for table in (
                model.rcov_table,
                model.en_table,
                model.r4r2_table,
                model.zeff_table,
                model.gam_table,
            )
        )
    )


def _is_standard_atm_only(
    setup: DispersionD4Setup, positions: Tensor, q: Tensor | None
) -> bool:
    """
    Check if the sparse three-body Hessian (:mod:`._d4_atm_derivatives`)
    applies: a single system, a three-body-only term with the plain default
    model and only modelled parameters, and nothing that must stay
    differentiable (positions, parameters, model tensors).
    """
    if q is not None or _needs_twobody(setup.param):
        return False
    if "s9" not in setup.param or not set(setup.param) <= _MODELLED_PARAM:
        return False
    if setup.numbers.ndim != 1 or positions.shape != (
        setup.numbers.numel(),
        3,
    ):
        return False
    if is_compiling() or _tensor_tracks_ad(positions):
        return False
    if any(
        _tensor_tracks_ad(leaf)
        for leaf in tree_leaves(setup)
        if isinstance(leaf, Tensor)
    ):
        return False
    return setup.damping is None and _is_default_model(setup.model)


def _eval_d4_general(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge_tensor: Tensor,
    q: Tensor | None,
) -> Tensor:
    """
    Calculate the atomwise D4 energy with ordinary PyTorch operations.

    Parameters
    ----------
    setup : DispersionD4Setup
        Numbers-dependent data of the D4 dispersion.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    charge_tensor : Tensor
        Total charge of the system.
    q : Tensor | None
        Atomic partial charges. ``None`` selects EEQ charges.

    Returns
    -------
    Tensor
        Atomwise D4 dispersion energy (shape: ``(..., nat)``).
    """
    if q is None:
        if _needs_twobody(setup.param):
            q = get_eeq_guess(
                setup.numbers,
                positions,
                charge_tensor,
                cutoff=setup.model.cutoff.cn_eeq,
            )
        else:
            # Only the three-body term contributes, which is evaluated at
            # neutral atomic charges anyway.
            q = torch.zeros_like(positions[..., 0])

    structure = Structure(numbers=setup.numbers, positions=positions)
    return setup.model(structure, setup.param, q=q, damping=setup.damping)


def _eval_d4_total_energy(
    pos: Tensor,
    *,
    setup: DispersionD4Setup,
    charge_tensor: Tensor,
    q: Tensor | None,
) -> Tensor:
    """Evaluate scalar total D4 energy at ``pos`` for generic Hessian AD."""
    return _eval_d4_general(setup, pos, charge_tensor, q).sum()


def dispersion_d4_energy(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge: Tensor | float | int,
    *,
    q: Tensor | None = None,
) -> Tensor:
    """
    Calculate the atomwise D4 dispersion energy.

    Parameters
    ----------
    setup : DispersionD4Setup
        Numbers-dependent data of the D4 dispersion.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    charge : Tensor | float | int
        Total charge of the system.
    q : Tensor | None, optional
        Atomic partial charges. Defaults to ``None`` (EEQ charges).

    Returns
    -------
    Tensor
        Atomwise D4 dispersion energy (shape: ``(..., nat)``).
    """
    charge_tensor = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )
    return _eval_d4_general(setup, positions, charge_tensor, q)


def dispersion_d4_hessian(
    setup: DispersionD4Setup,
    positions: Tensor,
    charge: Tensor | float | int = 0.0,
    *,
    q: Tensor | None = None,
) -> Tensor:
    """
    Calculate the nuclear Hessian of the D4 dispersion energy.

    A three-body-only term with the default model uses the sparse analytical
    Hessian (:func:`._d4_atm_derivatives.atm_hessian`), unless the positions
    or any input take part in a derivative. All others use
    ``torch.func.jacrev(torch.func.grad(...))``, which stays differentiable.

    Parameters
    ----------
    setup : DispersionD4Setup
        Numbers-dependent data of the D4 dispersion.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    charge : Tensor | float | int, optional
        Total system charge. Default is ``0.0``.
    q : Tensor | None, optional
        Explicit atomic partial charges of shape ``(nat,)``.

    Returns
    -------
    Tensor
        Nuclear Hessian of shape ``(nat, 3, nat, 3)``.
    """

    charge_ad = isinstance(charge, Tensor) and _tensor_tracks_ad(charge)
    if not charge_ad and _is_standard_atm_only(setup, positions, q):
        return atm_hessian(setup, positions)

    charge_tensor = any_to_tensor(
        charge, device=positions.device, dtype=positions.dtype
    )
    total_fn = partial(
        _eval_d4_total_energy,
        setup=setup,
        charge_tensor=charge_tensor,
        q=q,
    )
    return torch.func.jacrev(torch.func.grad(total_fn))(positions)


class DispersionD4(Dispersion):
    """
    Representation of the DFT-D4 dispersion correction (:class:`.DispersionD4`).
    """

    @override
    def get_cache(
        self, numbers: Tensor, ihelp: IndexHelper | None = None, **kwargs: Any
    ) -> DispersionD4Setup:
        """
        Obtain cache for storage of settings.

        Settings can be passed as ``kwargs``; see :func:`setup_dispersion_d4`
        for the available options.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
        ihelp : IndexHelper | None, optional
            Helper class for indexing (not used).

        Returns
        -------
        DispersionD4Setup
            Setup for the D4 dispersion.
        """
        return setup_dispersion_d4(self, numbers, **kwargs)

    @override
    def get_energy(
        self,
        positions: Tensor,
        cache: DispersionD4Setup,
        q: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Get D4 dispersion energy.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
        cache : DispersionD4Setup
            Setup for the D4 dispersion.
        q : Tensor | None, optional
            Atomic partial charges. Defaults to ``None`` (EEQ charges).
        charge : Tensor | float | int, optional
            Total charge of the system. Defaults to the charge of the
            component, or zero if that is not set either.

        Returns
        -------
        Tensor
            Atom-resolved D4 dispersion energy.
        """
        if not isinstance(cache, DispersionD4Setup):
            raise TypeError(
                f"Cache in {self.label} is not of type 'DispersionD4Setup'."
            )
        charge = kwargs.pop("charge", self.charge)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected D4 energy argument(s): {unknown}.")

        # FIXME: Charge should be REQUIRED for D4!
        if charge is None:
            charge = positions.new_tensor(0.0)
        return dispersion_d4_energy(cache, positions, charge, q=q)
