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
Vibrational Analysis: Frequencies
=================================

This module contains the calculation of vibrational frequencies and the
corresponding normal modes from the mass-weighted Hessian.
"""

from __future__ import annotations

import torch
from tad_mctc import storch
from tad_mctc.data.mass import ATOMIC_MASS
from tad_mctc.math import einsum
from tad_mctc.properties.general import inertia_moment, positions_rel_com
from tad_mctc.properties.geometry import is_linear

from dxtb._src.typing import Any, Literal, NoReturn, Tensor
from dxtb._src.utils.math import qr

from .result import BaseResult

__all__ = ["VibResult", "vib_analysis"]

LINDEP_THRESHOLD = 1e-7


class VibResult(BaseResult):
    """
    Data from the vibrational analysis.

    - Vibrational frequencies.
    - Normal modes.
    """

    __slots__ = ["_modes", "_modes_unit"]

    def __init__(
        self,
        freqs: Tensor,
        modes: Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """
        Initialize the vibrational analysis result.

        Parameters
        ----------
        freqs : Tensor
            Vibrational frequencies in atomic units.
        modes : Tensor
            Normal modes (unitless).
        device : torch.device | None, optional
            Device of the tensors. If ``None``, the device of ``freqs`` is used.
            Defaults to ``None``.
        dtype : torch.dtype | None, optional
            Data type of the tensors. If ``None``, the data type of ``freqs`` is
            used. Defaults to ``None``.
        """
        super().__init__(
            freqs=freqs,
            device=freqs.device if device is None else device,
            dtype=freqs.dtype if dtype is None else dtype,
        )
        self._modes = modes
        self._modes_unit = None

    # modes

    @property
    def modes(self) -> Tensor:
        return self._modes

    @modes.setter
    def modes(self, *_: Any) -> NoReturn:
        raise RuntimeError("Setting normal modes is not supported.")

    @property
    def modes_unit(self) -> None:
        return self._modes_unit

    @modes_unit.setter
    def modes_unit(self, *_: Any) -> None:
        raise RuntimeError("Normal modes are unitless.")

    # conversion

    def to_unit(self, value: Literal["freqs", "modes"], unit: str) -> Tensor:
        """
        Convert a value from one unit to another based on the converter
        dictionary.
        """
        if value == "freqs":
            return self._convert(self.freqs, unit, self.converter_freqs)
        raise ValueError(f"Unsupported value for conversion: {value}")

    def use_common_units(self) -> None:
        """
        Convert the frequencies to common units, that is, ``cm^-1`` for
        frequencies.
        """
        self.freqs_unit = "cm^-1"


def _get_translational_modes(mass: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Construct mass-weighted translational basis vectors along x, y, z."""
    massp = storch.safe_sqrt(mass)
    dd = {"device": mass.device, "dtype": mass.dtype}
    tx = einsum("...m,x->...mx", massp, torch.tensor([1, 0, 0], **dd))
    ty = einsum("...m,y->...my", massp, torch.tensor([0, 1, 0], **dd))
    tz = einsum("...m,z->...mz", massp, torch.tensor([0, 0, 1], **dd))
    return tx.ravel(), ty.ravel(), tz.ravel()


def _get_rotational_modes(
    mass: Tensor, positions: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct mass-weighted rotational basis vectors in the principal frame."""
    mpos = positions_rel_com(mass, positions)
    im = inertia_moment(mass, mpos, pos_already_com=True)

    # Eigendecomposition yields the principal moments of inertia (w)
    # and the principal axes of rotation (paxes) of a molecule.
    _, paxes = storch.eighb(im)

    # make z-axis rotation vector with smallest moment of inertia
    paxes = torch.flip(paxes, [-1])
    ex, ey, ez = paxes.mT

    # rotational mode in principal-axis frame
    coords_rot_frame = mpos @ paxes
    cx, cy, cz = coords_rot_frame.mT

    mp = storch.safe_sqrt(mass)[..., :, None]
    cx, cy, cz = cx[..., :, None], cy[..., :, None], cz[..., :, None]

    rx = mp * (cy * ez - cz * ey)
    ry = mp * (cz * ex - cx * ez)
    rz = mp * (cx * ey - cy * ex)
    return rx.ravel(), ry.ravel(), rz.ravel()


def vib_analysis(
    numbers: Tensor,
    positions: Tensor,
    hessian: Tensor,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """
    Vibrational analysis yielding frequencies and normal modes from the
    mass-weighted Hessian.

    - http://gaussian.com/vib/
    - https://github.com/psi4/psi4/blob/master/psi4/driver/qcdb/vib.py
    - https://github.com/pyscf/pyscf/blob/master/pyscf/hessian/thermo.py

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
    positions : Tensor
        Cartesian coordinates of all atoms in the Structure ``(..., nat, 3)``.
    hessian : Tensor
        Hessian matrix of shape ``(..., nat, 3, nat, 3)``.
    project_translational : bool, optional
        Whether to project out translational degrees of freedom.
        Defaults to ``True``.
    project_rotational : bool, optional
        Whether to project out rotational degrees of freedom.
        Defaults to ``True``.

    Returns
    -------
    VibResult
        Vibrational result containing frequencies of shape ``(..., nfreqs)``
        (in atomic units / Hartree) and unitless Cartesian normal modes of
        shape ``(..., 3*nat, nfreqs)``.
    """
    nat = numbers.shape[-1]
    if hessian.shape == (*numbers.shape[:-1], nat, 3, nat, 3):
        # reshape (..., nat, 3, nat, 3) to (..., 3*nat, 3*nat)
        hessian = hessian.reshape(*numbers.shape[:-1], 3 * nat, 3 * nat)

        # Mass-weighting without reshaping:
        # (..., nat, 3, nat, 3) * (..., nat) * (..., nat) -> (..., nat, 3, nat, 3)
        # mhess = einsum("...pxqy,...p,...q->...pxqy", hessian, ism, ism)
    elif hessian.shape == (*numbers.shape[:-1], 3 * nat, 3 * nat):
        raise ValueError(
            f"Hessian must have shape (..., nat, 3, nat, 3), got {hessian.shape}."
        )

    mass = ATOMIC_MASS(device=hessian.device, dtype=hessian.dtype)[numbers]

    # 1/sqrt(m) of shape (..., nat) -> (..., 3*nat)
    invsqrtmass = torch.repeat_interleave(
        storch.safe_reciprocal(storch.safe_sqrt(mass)), 3, dim=-1
    )

    # mass-weighted Hessian
    mhess = einsum("...p,...pq,...q->...pq", invsqrtmass, hessian, invsqrtmass)

    # symmetrize
    h = 0.5 * (mhess + mhess.transpose(-2, -1))

    tr_space: list[Tensor] = []
    if project_translational and nat > 1:
        tr_space.extend(_get_translational_modes(mass))

    if project_rotational and nat > 1:
        rot = _get_rotational_modes(mass, positions)
        tr_space.extend(
            rot[:-1] if bool(is_linear(numbers, positions).all()) else rot
        )

    if tr_space:
        # create orthogonal basis (q) for the translational/rotational modes
        q, _ = qr(torch.vstack(tr_space).T)

        # The special projection matrix P = I - QQ^T is crucial for isolating
        # specific subspaces of interest in a high-dimensional space by
        # projecting vectors onto the subspace orthogonal to the column space
        # of Q. In the context of vibrational analysis, the projection matrix
        # P is used to remove translational and rotational modes from
        # consideration, focusing the analysis on the true vibrational modes of
        # a molecular system.
        proj = (
            torch.eye(3 * nat, device=hessian.device, dtype=hessian.dtype)
            - q @ q.mT
        )
        w, v = storch.eighb(proj)
        bvec = v[..., :, w > LINDEP_THRESHOLD]
        if bvec.shape[-1] == 0:
            raise RuntimeError(
                f"Internal-coordinate projection matrix is empty (shape: {bvec.shape})."
            )

        # transform Hessian in mass-weighted Cartesian coordinates (MWC) to new
        # Hessian in internal coordinates (INT): h_INT = bvec.T @ h_MWC @ bvec
        # eigendecomposition of Hessian yields force constants (not
        # frequencies!) and normal modes of vibration
        force_const_au, sub_mode = storch.eighb(bvec.mT @ h @ bvec)
        mode = bvec @ sub_mode
    else:
        force_const_au, mode = storch.eighb(h)

        # Instead of calculating and diagonalizing the mass-weighted Hessian,
        # one could also solve the equivalent general eigenvalue problem Hv=Mve.
        # This also directly un-mass-weights the normal modes:
        #
        # mass_mat = torch.diag_embed(mass.repeat_interleave(3, dim=-1))
        # evals, evecs = eighb(a=h, b=mass_mat)

    # Vibrational frequencies ω = √λ with some additional logic for
    # handling possible negative eigenvalues. Note that we are not dividing
    # by 2π (ω = √λ / 2π) in order to immediately get frequencies in
    # Hartree: E = hbar * ω with hbar = 1 in atomic units. Dividing by 2π
    # effectively converts from angular frequency (ω) to the frequency in
    # cycles per second (ν, Hz), which would require the following
    # conversion to cm^-1: 1e-2 / units.CODATA.c / units.AU2SECOND.
    freqs_au = torch.sqrt(torch.abs(force_const_au)) * torch.sign(
        force_const_au
    )

    # un-mass-weight the normal modes
    mode_au = einsum("...i,...ij->...ij", invsqrtmass, mode)
    return VibResult(freqs_au, mode_au)
