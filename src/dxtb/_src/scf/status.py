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
SCF failure status
==================

Failures of an SCF solve that depend on tensor values are recorded as one
integer bitmask per molecule, :class:`SCFStatus`. The bitmask is a plain
tensor, so it works under ``torch.func`` transforms, ``vmap`` and
``torch.compile`` without host reads.
"""

from __future__ import annotations

from enum import IntFlag

import torch
from tad_mctc.typing import Tensor

from dxtb._src.wavefunction.filling import spin_electron_violations

__all__ = ["SCFStatus", "scf_status", "spin_status"]


class SCFStatus(IntFlag):
    """
    Meaning of the bits of an SCF status tensor.

    The four Fermi bits are ``1 << code`` of the Fermi failure codes of
    :func:`dxtb._src.scf.solver.fermi_failure_code` (1 to 4).
    """

    OK = 0
    NOT_CONVERGED = 1 << 0
    """The outer SCF did not establish convergence (also after a terminal
    failure and for ``maxiter == 0``). Not set on the non-iterative (GFN0)
    route."""
    INVALID_TEMPERATURE = 1 << 1
    """Fermi: negative electronic temperature."""
    TOO_MANY_ELECTRONS = 1 << 2
    """Fermi: more electrons than orbitals."""
    FERMI_NOT_CONVERGED = 1 << 3
    """Fermi: the Fermi-level search failed."""
    FERMI_ELECTRON_COUNT = 1 << 4
    """Fermi: the electron count drifted during smearing."""
    ELECTRON_COUNT = 1 << 5
    """Post-solve: ``Tr(PS)`` differs from the number of electrons."""
    NON_FINITE = 1 << 6
    """NaN or Inf in an iterate or in the result."""
    SPIN_MISMATCH = 1 << 7
    """The explicitly given spin does not fit the number of electrons."""

    FERMI = (
        INVALID_TEMPERATURE
        | TOO_MANY_ELECTRONS
        | FERMI_NOT_CONVERGED
        | FERMI_ELECTRON_COUNT
    )
    """All four Fermi bits; a status carries at most one of them."""


# Fermi failure codes that end an SCF lane immediately (invalid temperature,
# too many electrons). They depend only on the input, so they are recorded in
# the first evaluation if at all.
_TERMINAL_FERMI_CODES = (1, 2)


def scf_status(
    *,
    converged: Tensor,
    fermi_code: Tensor,
    terminal_failed: Tensor | None = None,
    electron_count_ok: Tensor | None = None,
    finite: Tensor | None = None,
) -> Tensor:
    """
    Compose the status bitmask of one SCF solve.

    Parameters
    ----------
    converged : Tensor
        Whether the outer SCF converged (bool, shape: ``()``).
    fermi_code : Tensor
        Fermi failure code (int64, shape: ``()``): the first failure of the
        trajectory, or else the failure of the final evaluation.
    terminal_failed : Tensor | None, optional
        Whether the solver stopped the lane on a terminal failure (bool,
        shape: ``()``). Defaults to ``None`` (no solver loop).
    electron_count_ok : Tensor | None, optional
        Post-solve electron-count check (bool, shape: ``()``). Defaults to
        ``None`` (not checked).
    finite : Tensor | None, optional
        Post-solve finiteness check (bool, shape: ``()``). Defaults to
        ``None`` (not checked).

    Returns
    -------
    Tensor
        Status bitmask (int64, shape: ``()``), see :class:`SCFStatus`.
    """
    zero = torch.zeros((), dtype=torch.int64, device=fermi_code.device)

    def bit(flag: Tensor, value: SCFStatus) -> Tensor:
        return torch.where(flag, int(value), zero)

    code = fermi_code.to(torch.int64)
    status = bit(~converged, SCFStatus.NOT_CONVERGED) | torch.where(
        code > 0, torch.bitwise_left_shift(torch.ones_like(code), code), zero
    )

    if terminal_failed is not None:
        # A lane stops on a non-finite candidate or on a terminal Fermi code;
        # without a terminal Fermi code, the candidate was not finite.
        fermi_terminal = (code == _TERMINAL_FERMI_CODES[0]) | (
            code == _TERMINAL_FERMI_CODES[1]
        )
        status = status | bit(
            terminal_failed & ~fermi_terminal, SCFStatus.NON_FINITE
        )

    if finite is not None:
        status = status | bit(~finite, SCFStatus.NON_FINITE)

    if electron_count_ok is not None:
        status = status | bit(~electron_count_ok, SCFStatus.ELECTRON_COUNT)

    return status


def spin_status(nel: Tensor, uhf: Tensor | float | list[int]) -> Tensor:
    """
    Return the :attr:`SCFStatus.SPIN_MISMATCH` bit for an explicit spin.

    Parameters
    ----------
    nel : Tensor
        Number of electrons (shape: ``(1,)``).
    uhf : Tensor | float | list[int]
        Requested number of unpaired electrons (one value).

    Returns
    -------
    Tensor
        ``SPIN_MISMATCH`` or 0 (int64, shape: ``()``).
    """
    u = (
        uhf.to(nel.dtype)
        if isinstance(uhf, Tensor)
        else torch.tensor(uhf, dtype=nel.dtype, device=nel.device)
    )
    too_many, parity = spin_electron_violations(nel, u.reshape(nel.shape))
    bad = (too_many | parity).any()
    zero = torch.zeros((), dtype=torch.int64, device=nel.device)
    return torch.where(bad, int(SCFStatus.SPIN_MISMATCH), zero)
