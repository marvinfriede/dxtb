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
"""Models for the initial SCF charge guess (EEQ and SAD)."""

from __future__ import annotations

import torch
from tad_mctc.typing import Tensor

from dxtb import IndexHelper
from dxtb._src.constants import labels
from dxtb._src.utils.tensors import disable_functorch, unwrap_functorch_tensor

__all__ = ["get_guess"]


def get_guess(
    numbers: Tensor,
    positions: Tensor,
    chrg: Tensor,
    ihelp: IndexHelper,
    name: int | str = labels.GUESS_EEQ,
    *,
    validate: bool = True,
) -> Tensor:
    """Obtain orbital-resolved initial charge guess (``'eeq'`` or ``'sad'``)."""
    if isinstance(name, str):
        if name.casefold() in labels.GUESS_EEQ_STRS:
            name = labels.GUESS_EEQ
        elif name.casefold() in labels.GUESS_SAD_STRS:
            name = labels.GUESS_SAD
        else:
            raise ValueError(f"Unknown guess method '{name}'.")

    if name == labels.GUESS_EEQ:
        charges = get_eeq_guess(numbers, positions, chrg)
    elif name == labels.GUESS_SAD:
        charges = torch.zeros_like(
            positions[..., -1], requires_grad=positions.requires_grad
        )
    else:
        raise ValueError(f"Unknown guess method '{name}'.")

    return spread_charges_atomic_to_orbital(charges, ihelp, validate=validate)


def get_eeq_guess(
    numbers: Tensor,
    positions: Tensor,
    chrg: Tensor,
    cutoff: Tensor | None = None,
) -> Tensor:
    """Calculate atomic EEQ charges."""
    from tad_mctc import Structure
    from tad_mctc.ncoord import cn_eeq
    from tad_multicharge import get_eeq_charges

    from dxtb._src.utils.tensors import structure_charge

    structure = Structure(
        numbers=numbers,
        positions=positions,
        charge=structure_charge(chrg, numbers),
    )
    cn = cn_eeq if cutoff is None else cn_eeq.replace(cutoff=float(cutoff))
    return get_eeq_charges(structure, cn=cn)


def spread_charges_atomic_to_orbital(
    charges: Tensor, ihelp: IndexHelper, *, validate: bool = True
) -> Tensor:
    """Spread atomic charges to orbital charges while conserving total charge."""
    eps = torch.tensor(
        torch.finfo(charges.dtype).eps,
        device=charges.device,
        dtype=charges.dtype,
    )
    zero = torch.tensor(0.0, device=charges.device, dtype=charges.dtype)
    shells_per_atom = ihelp.spread_atom_to_shell(ihelp.shells_per_atom)
    orbs_per_shell = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell)

    shell_charges = torch.where(
        shells_per_atom > 0,
        ihelp.spread_atom_to_shell(charges)
        / torch.clamp(shells_per_atom.type(charges.dtype), min=eps),
        zero,
    )
    orb_charges = torch.where(
        orbs_per_shell > 0,
        ihelp.spread_shell_to_orbital(shell_charges)
        / torch.clamp(orbs_per_shell.type(charges.dtype), min=eps),
        zero,
    )
    tot_old, tot_new = charges.sum(-1), orb_charges.sum(-1)
    if validate:
        bad = torch.abs(tot_new - tot_old) > torch.sqrt(eps)
        raw_bad = unwrap_functorch_tensor(bad, allow_vmap=True)
        if raw_bad is not None and raw_bad.device.type != "meta":
            with disable_functorch():
                if bool(raw_bad.any()):
                    ro = unwrap_functorch_tensor(tot_old, allow_vmap=True)
                    rn = unwrap_functorch_tensor(tot_new, allow_vmap=True)
                    raise RuntimeError(
                        "Total charge changed during spreading from atomic to "
                        f"orbital charges ({ro} -> {rn})."
                    )

    return orb_charges
