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
External Fields: Field Gradient
===============================

Interaction of the charge density with external electric field gradient.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import child
from tad_mctc.typing import Tensor, override

from dxtb import IndexHelper
from dxtb._src.constants.labels.integrals import INTLEVEL_QUADRUPOLE
from dxtb._src.utils.tensors import normalize_device

from ..base import Interaction, InteractionCache

__all__ = [
    "ElectricFieldGrad",
    "LABEL_EFIELD_GRAD",
    "build_electric_field_grad_cache",
    "new_efield_grad",
]


LABEL_EFIELD_GRAD = "ElectricFieldGrad"
"""Label for the 'ElectricFieldGrad' interaction, coinciding with the class name."""


def build_electric_field_grad_cache(
    positions: Tensor, field_grad: Tensor
) -> ElectricFieldGradCache:
    """
    Calculate the atom-resolved potentials of the electric field gradient.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    field_grad : Tensor
        Electric field gradient (shape: ``(3, 3)``).

    Returns
    -------
    ElectricFieldGradCache
        Restart data for the electric field gradient interaction.
    """
    # the trace of the field gradient does not couple to the traceless
    # quadrupole moment; only its symmetric part is relevant for the
    # monopole and dipole terms
    eye = torch.eye(3, device=field_grad.device, dtype=field_grad.dtype)
    grad_tl = field_grad - torch.diagonal(field_grad).sum() / 3.0 * eye
    grad_sym = 0.5 * (grad_tl + grad_tl.mT)

    # (..., nat, 3) @ (3, 3) -> (..., nat, 3), i.e., -grad_sym @ R_A
    vdp = -(positions @ grad_sym.mT)

    # (..., nat, 3) x (..., nat, 3) -> (..., nat), i.e.,
    # -0.5 * R_A^T @ grad_sym @ R_A
    vat = 0.5 * (positions * vdp).sum(dim=-1)

    # packed lower triangle of the traceless quadrupole moment (xx, yx,
    # yy, zx, zy, zz); the off-diagonal elements enter twice
    rows, cols = torch.tril_indices(3, 3, device=field_grad.device).unbind()
    off = (rows != cols).to(field_grad.dtype)
    efg = field_grad[rows, cols] + off * field_grad[cols, rows]
    vqp = (-1.0 / 3.0) * efg.expand(*positions.shape[:-1], 6)
    return ElectricFieldGradCache(vat=vat, vdp=vdp, vqp=vqp)


class ElectricFieldGradCache(InteractionCache):
    """
    Restart data for the electric field gradient interaction.
    """

    vat: Tensor = child()
    """
    Atom-resolved monopolar potential from the instantaneous electric field
    gradient (shape: ``(..., nat)``).
    """

    vdp: Tensor = child()
    """
    Atom-resolved dipolar potential from the instantaneous electric field
    gradient (shape: ``(..., nat, 3)``).
    """

    vqp: Tensor = child()
    """
    Atom-resolved quadrupolar potential from the instantaneous electric field
    gradient (shape: ``(..., nat, 6)``).
    """


class ElectricFieldGrad(Interaction):
    r"""
    Instantaneous electric field gradient :math:`G_{ij}`.

    The calculators take the field gradient as the ``field_grad`` argument of
    each evaluation and create this interaction internally.

    The field gradient couples to the traceless quadrupole moment
    :math:`\Theta`:

    .. math::

        E = -\frac{1}{3} \sum_{ij} G_{ij} \Theta_{ij}

    All atom-centered multipole moments contribute: the point charges and
    dipoles (about the Cartesian origin) via their second moment
    :math:`Q_{ij} = q R_i R_j + R_i \mu_j + \mu_i R_j`, with
    :math:`\Theta = \frac{3}{2} (Q - \frac{1}{3} \mathrm{tr}(Q))`, and the
    atomic quadrupole moments directly. The energy does not depend on the
    trace of :math:`G`, and the molecular quadrupole moment is obtained as
    :math:`\Theta_{ij} = -3 \, \partial E / \partial G_{ij}` (see
    :meth:`dxtb.Calculator.quadrupole`).
    """

    int_level: ClassVar[int] = INTLEVEL_QUADRUPOLE
    """The field gradient couples to the atomic quadrupole moments."""

    field_grad: Tensor = child()
    """Instantaneous electric field gradient (shape: ``(3, 3)``)."""

    # pylint: disable=unused-argument
    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
    ) -> ElectricFieldGradCache:
        """
        Create restart data for individual interactions.

        Parameters
        ----------
        positions : Tensor | None, optional
            Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

        Returns
        -------
        ElectricFieldGradCache
            Restart data for the interaction.

        Raises
        ------
        ValueError
            `positions` are not given.

        Note
        ----
        If this interaction is evaluated within the `InteractionList`,
        `numbers` and `IndexHelper` will be passed as argument, too. The
        field gradient does not depend on them (see `Interaction.get_cache()`).
        """
        if positions is None:
            raise ValueError("Electric field gradient requires positions.")

        return build_electric_field_grad_cache(positions, self.field_grad)

    @override
    def get_monopole_atom_energy(
        self, cache: ElectricFieldGradCache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the contribution of the point charges to the field gradient
        energy.

        Parameters
        ----------
        cache : ElectricFieldGradCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-wise field gradient interaction energies.
        """
        return cache.vat * qat

    @override
    def get_dipole_atom_energy(
        self,
        cache: ElectricFieldGradCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Calculate the contribution of the atomic dipole moments to the field
        gradient energy.

        Parameters
        ----------
        cache : ElectricFieldGradCache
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
            Atom-wise field gradient interaction energies.
        """
        assert qdp is not None
        return (cache.vdp * qdp).sum(dim=-1)

    @override
    def get_quadrupole_atom_energy(
        self,
        cache: ElectricFieldGradCache,
        qat: Tensor,
        qdp: Tensor | None = None,
        qqp: Tensor | None = None,
    ) -> Tensor:
        """
        Calculate the contribution of the atomic quadrupole moments to the
        field gradient energy.

        Parameters
        ----------
        cache : ElectricFieldGradCache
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
            Atom-wise field gradient interaction energies.
        """
        assert qqp is not None
        return (cache.vqp * qqp).sum(dim=-1)

    @override
    def get_monopole_atom_potential(
        self, cache: ElectricFieldGradCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the monopolar potential of the electric field gradient.

        Parameters
        ----------
        cache : ElectricFieldGradCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved monopolar potential (shape: ``(..., nat)``).
        """
        return cache.vat

    @override
    def get_dipole_atom_potential(
        self, cache: ElectricFieldGradCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the dipolar potential of the electric field gradient.

        Parameters
        ----------
        cache : ElectricFieldGradCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved dipolar potential (shape: ``(..., nat, 3)``).
        """
        return cache.vdp

    @override
    def get_quadrupole_atom_potential(
        self, cache: ElectricFieldGradCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the quadrupolar potential of the electric field gradient.

        Parameters
        ----------
        cache : ElectricFieldGradCache
            Restart data for the interaction.
        qat : Tensor
            Atom-resolved partial charges (shape: ``(..., nat)``).

        Returns
        -------
        Tensor
            Atom-resolved quadrupolar potential (shape: ``(..., nat, 6)``).
        """
        return cache.vqp

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}(field_grad={self.field_grad})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)


def new_efield_grad(
    field_grad: Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> ElectricFieldGrad:
    """
    Create an instance of the electric field gradient interaction.

    Parameters
    ----------
    field_grad : Tensor
        Electric field gradient consisting of the 3x3 cartesian components.
    device : torch.device | None, optional
        Expected device of the `field_grad` argument. If ``None`` (default),
        the device of the `field_grad` argument is used.
    dtype : torch.dtype | None, optional
        Expected data type of the `field_grad` argument. If ``None``
        (default), the data type of the `field_grad` argument is used.

    Returns
    -------
    ElectricFieldGrad
        Instance of the electric field gradient interaction.

    Raises
    ------
    RuntimeError
        Shape of `field_grad` is not a 3x3 matrix.
    DeviceError
        Passed device and device of `field_grad` do not match.
    DtypeError
        Passed dtype and dtype of `field_grad` do not match.
    """
    if field_grad.shape != torch.Size((3, 3)):
        raise RuntimeError("Electric field gradient must be a 3 by 3 matrix.")

    if device is not None:
        if normalize_device(device) != field_grad.device:
            raise DeviceError(
                f"Passed device ({device}) and device of electric field "
                f"gradient ({field_grad.device}) do not match."
            )

    if dtype is not None:
        if dtype != field_grad.dtype:
            raise DtypeError(
                f"Passed dtype ({dtype}) and dtype of electric field "
                f"gradient ({field_grad.dtype}) do not match."
            )

    return ElectricFieldGrad(field_grad=field_grad)
