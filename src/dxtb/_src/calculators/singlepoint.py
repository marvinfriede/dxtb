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
"""Single-molecule 1D singlepoint evaluation from an immutable ``System``."""

from __future__ import annotations

from typing import Any

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.typing import Tensor

from dxtb import labels
from dxtb._src import scf
from dxtb._src.calculators.model import System
from dxtb._src.calculators.result import Result
from dxtb._src.components.interactions.field.efield import (
    LABEL_EFIELD,
    ElectricField,
    build_electric_field_cache,
)
from dxtb._src.components.interactions.field.efieldgrad import (
    LABEL_EFIELD_GRAD,
    ElectricFieldGrad,
    build_electric_field_grad_cache,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.integral.evaluation import IntegralSetup, evaluate_integrals
from dxtb._src.scf.data import InteractionEntry
from dxtb._src.xtb.h0 import H0Setup

__all__ = [
    "_singlepoint_core",
    "build_integral_matrices",
    "singlepoint",
]

Scalar = Tensor | float | int


def _build_entries(
    sys: System,
    pos: Tensor,
    field: Tensor | None,
    fgrad: Tensor | None,
) -> tuple[InteractionEntry, ...]:
    """
    Pair each interaction of ``sys`` and the external fields with its cache
    for the geometry ``pos``.
    """
    cache = sys.interactions.get_cache(
        sys.numbers, pos, sys.ihelp, setup=sys.interaction_setup
    )
    out = [
        InteractionEntry(component=i, cache=cache.get(i.label))
        for i in sys.interactions
    ]
    if field is not None:
        ef = ElectricField(field=field)
        out.append(
            InteractionEntry(
                component=ef, cache=build_electric_field_cache(pos, field)
            )
        )

    if fgrad is not None:
        efg = ElectricFieldGrad(field_grad=fgrad)
        out.append(
            InteractionEntry(
                component=efg, cache=build_electric_field_grad_cache(pos, fgrad)
            )
        )

    return tuple(out)


def build_integral_matrices(
    integral_setup: IntegralSetup,
    h0_setup: H0Setup,
    positions: Tensor,
    charge: Scalar,
) -> IntegralMatrices:
    """
    Build the one-electron integral matrices and core Hamiltonian.

    Parameters
    ----------
    integral_setup : IntegralSetup
        Integral setup of the System.
    h0_setup : H0Setup
        Core Hamiltonian setup of the System.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(nat, 3)``).
    charge : Tensor | float | int
        Total charge (needed by GFN0's charge-dependent core Hamiltonian).

    Returns
    -------
    IntegralMatrices
        Core Hamiltonian, overlap, and multipole integral matrices.
    """
    ovlp, dip, quad = evaluate_integrals(integral_setup, positions)
    hc = h0_setup.hcore(positions, ovlp, charge=charge)
    return IntegralMatrices(hcore=hc, overlap=ovlp, dipole=dip, quadrupole=quad)


def _check_tensor(
    name: str,
    val: Any,
    device: torch.device,
    dtype: torch.dtype,
    *,
    shape: tuple[int, ...] | None = None,
    optional: bool = False,
) -> Tensor | None:
    """Validate real floating tensor type, optional shape, device, and dtype."""
    if optional and val is None:
        return None

    if not isinstance(val, Tensor):
        exp = "Tensor or None" if optional else "torch.Tensor"
        raise TypeError(f"{name} must be a {exp}, not {type(val).__name__}.")

    if val.dtype is torch.bool or val.is_complex():
        raise TypeError(
            f"{name} must be a real floating tensor, got '{val.dtype}'."
        )

    if shape is not None and val.shape != shape:
        raise ValueError(
            f"{name} must have shape {shape}, got {tuple(val.shape)}."
        )

    if val.device != device:
        raise DeviceError(
            f"Device mismatch for {name}: expected '{device}', got '{val.device}'."
        )

    if val.dtype != dtype:
        raise DtypeError(
            f"Dtype mismatch for {name}: expected '{dtype}', got '{val.dtype}'."
        )

    return val


def _as_scalar(name: str, val: Scalar, pos: Tensor) -> Tensor:
    """Normalize a Python number or scalar/1-element tensor to shape ``(1,)``."""
    if isinstance(val, Tensor):
        if val.dtype is torch.bool or val.is_complex():
            raise TypeError(f"{name} must be a real numeric tensor.")

        if val.device != pos.device:
            raise DeviceError(
                f"Device mismatch for {name}: '{val.device}' vs '{pos.device}'."
            )

        if val.is_floating_point() and val.dtype != pos.dtype:
            raise DtypeError(
                f"Dtype mismatch for {name}: '{val.dtype}' vs '{pos.dtype}'."
            )

        if val.ndim == 0 or val.shape == (1,):
            t = val if val.dtype == pos.dtype else val.to(dtype=pos.dtype)
            return t.reshape(1)

        raise ValueError(
            f"Core singlepoint expects {name} to be a scalar or a one-element tensor."
        )

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return torch.tensor([val], dtype=pos.dtype, device=pos.device)

    raise TypeError(f"{name} must be a Tensor or Python number.")


def _validate_inputs(
    sys: System,
    pos: Tensor,
    chrg: Scalar,
    spin: Scalar | None,
    f: Tensor | None,
    fg: Tensor | None,
    *,
    default_field: bool = False,
    default_fgrad: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    if not isinstance(sys, System) or sys.numbers.ndim != 1:
        raise ValueError("Core singlepoint accepts one 1D System at a time.")

    _check_tensor(
        "positions", pos, sys.device, sys.dtype, shape=(sys.numbers.shape[0], 3)
    )
    c = _as_scalar("charge", chrg, pos)
    s = None if spin is None else _as_scalar("spin", spin, pos)
    ft = (
        pos.new_zeros((3,))
        if (f is None and default_field)
        else _check_tensor(
            "field", f, pos.device, pos.dtype, shape=(3,), optional=True
        )
    )
    fgt = (
        pos.new_zeros((3, 3))
        if (fg is None and default_fgrad)
        else _check_tensor(
            "field_grad", fg, pos.device, pos.dtype, shape=(3, 3), optional=True
        )
    )
    if ft is not None:
        if sys.config.ints.level < labels.INTLEVEL_DIPOLE:
            raise RuntimeError("An electric field requires dipole integrals.")

        if LABEL_EFIELD in sys.interactions.labels:
            raise ValueError(
                f"Explicit field= conflicts with '{LABEL_EFIELD}'."
            )

    if fgt is not None:
        if sys.config.ints.level < labels.INTLEVEL_QUADRUPOLE:
            raise RuntimeError(
                "An electric field gradient requires quadrupole integrals."
            )

        if LABEL_EFIELD_GRAD in sys.interactions.labels:
            raise ValueError(
                f"Explicit field_grad= conflicts with '{LABEL_EFIELD_GRAD}'."
            )

    return c, s, ft, fgt


def _singlepoint_core(
    sys: System,
    pos: Tensor,
    chrg: Tensor,
    spin: Tensor | None,
    f: Tensor | None,
    fg: Tensor | None,
    *,
    eager: bool,
) -> Result:
    """Evaluate a pre-validated 1D ``System`` without redundant boundary checks."""
    cfg = sys.config
    cls_energies = sys.classicals.get_energy(
        pos, sys.classical_cache, charge=chrg
    )
    cls_pairs = tuple(cls_energies.items())
    e_cls = (
        torch.stack(list(cls_energies.values())).sum(0)
        if cls_energies
        else pos.new_zeros(pos.shape[:-1])
    )

    if {"all", "scf"} & set(cfg.exclude):
        z, it0 = torch.zeros_like(e_cls), torch.zeros(
            (), dtype=torch.int64, device=pos.device
        )
        return Result.snapshot(
            energy=e_cls,
            scf=z,
            classical=cls_pairs,
            fenergy=z,
            iterations=it0,
        )

    if sys.h0_setup is None:
        raise NotImplementedError("Core Hamiltonian setup is missing.")

    if sys.refocc is None:
        raise NotImplementedError("Reference shell occupations are missing.")

    if sys.integral_setup is None:
        raise NotImplementedError("Single-system integral setup is missing.")

    if cfg.ints.level < labels.INTLEVEL_HCORE:
        raise NotImplementedError(
            f"Core Hamiltonian missing (int_level='{cfg.ints.level}')."
        )

    mats = build_integral_matrices(sys.integral_setup, sys.h0_setup, pos, chrg)
    entries = _build_entries(sys, pos, f, fg)
    sr = scf.solve(
        sys.numbers,
        pos,
        chrg,
        spin,
        entries,
        sys.ihelp,
        cfg.scf,
        mats,
        sys.refocc,
        eager=eager,
    )
    return Result.snapshot(
        energy=e_cls + sr.energy + sr.fenergy,
        scf=sr.energy,
        classical=cls_pairs,
        fenergy=sr.fenergy,
        charges=sr.charges,
        density=sr.density,
        coefficients=sr.coefficients,
        emo=sr.emo,
        occupation=sr.occupation,
        potential=sr.potential,
        hamiltonian=sr.hamiltonian,
        overlap=mats.overlap,
        hcore=mats.hcore,
        dipole_integrals=mats.dipole,
        quadrupole_integrals=mats.quadrupole,
        iterations=sr.iterations,
        converged=sr.converged,
        residual=sr.residual,
        status=sr.status,
    )


def singlepoint(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    eager: bool = True,
) -> Result:
    """
    Evaluate one 1D ``System``.

    When ``eager=True`` (default), raise or warn on SCF convergence, spin, or
    Fermi failures. When ``eager=False``, report failures only in the returned
    :class:`Result` without host synchronization (safe under ``vmap`` and
    ``torch.compile``).
    """
    norm = _validate_inputs(system, positions, chrg, spin, field, field_grad)
    return _singlepoint_core(system, positions, *norm, eager=eager)
