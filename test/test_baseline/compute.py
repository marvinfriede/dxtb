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
Computation of the reference quantities with the current dxtb API (T0.2).

This is the only module of the reference data that depends on the dxtb API;
it is rewritten when the API changes (TB), while the reference files and
``refdata.py`` stay untouched.

Generation rules: a fresh calculator for every quantity, no result cache,
float64, tight SCF convergence. All derivatives are taken by
autograd of the energy through the unrolled SCF
(``differentiation="unrolled"``):

- forces: first derivative of the energy (positions);
- Hessian: derivative of the forces (``derived_quantity="forces"``);
- dipole: first derivative of the energy (electric field);
- polarizability: derivative of the dipole;
- hyperpolarizability: derivative of the polarizability;
- dipole derivative: positions derivative of the dipole;
- polarizability derivative: positions derivative of the polarizability.
"""

from __future__ import annotations

import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from tad_mctc.typing import Tensor

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, labels
from dxtb._src.components.interactions.container import Charges

from .molecules import System

__all__ = [
    "METHODS",
    "DRIVERS",
    "QUANTITY_GROUPS",
    "SCF_OPTIONS",
    "compute",
    "inputs_of",
    "metadata",
]

METHODS = {"gfn1": GFN1_XTB, "gfn2": GFN2_XTB}
DRIVERS = ("libcint", "pytorch")

SCF_OPTIONS: dict[str, Any] = {
    "mixer": "anderson",
    "differentiation": "unrolled",
    "maxiter": 300,
    "x_atol": 1e-10,
    "verbosity": 0,
}
"""Options of every reference calculation (plus driver and batch mode)."""

QUANTITY_GROUPS: dict[str, tuple[str, ...]] = {
    "energy": ("energy", "charges"),
    "forces": ("forces",),
    "dipole": ("dipole",),
    "second": ("hessian", "polarizability", "dipole_deriv"),
    "third": ("hyperpolarizability", "pol_deriv"),
}
"""Quantities by derivative order; ``energy`` also yields per-term energies,
shell charges and (GFN2) atomic multipoles."""

BATCH_GROUPS = ("energy", "forces")
"""Groups computed for batched systems."""

DD = {"device": torch.device("cpu"), "dtype": torch.float64}


def _calculator(
    system: System, method: str, driver: str, in_field: bool = False
) -> Calculator:
    opts = dict(SCF_OPTIONS, int_driver=driver, batch_mode=system.batch_mode)
    if in_field:
        # field perturbations need (at least) dipole integrals
        opts["int_level"] = labels.INTLEVEL_DIPOLE

    return Calculator(
        system.numbers,
        METHODS[method],
        opts=opts,
        **DD,
    )


def _args(system: System) -> tuple[Tensor, Tensor | None]:
    return system.charge, system.spin


def _interaction_energies(
    interactions: Any, charges: Charges, cache: Any, ihelp: Any
) -> dict[str, Tensor]:
    """Energy of each interaction, keyed by label (``"none"`` if empty)."""
    if len(interactions) == 0:
        return {"none": torch.zeros_like(charges.mono)}

    return {
        i.label: i.get_energy(cache.get(i.label), charges, ihelp)
        for i in interactions
    }


def _energy(system: System, method: str, driver: str) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver)
    pos = system.positions.clone()
    chrg, spin = _args(system)

    res = calc.singlepoint(pos, chrg, spin)
    out: dict[str, Tensor] = {"energy": res.energy.sum(-1)}

    for label, e in res.cenergies.items():
        out[f"energy.{label}"] = e.sum(-1)

    result_charges = res.charges
    assert result_charges is not None
    mono = result_charges.mono
    if calc.batch_mode == 0 and pos.ndim == 2:
        icache = calc.interactions.get_cache(
            numbers=calc.numbers, positions=pos, ihelp=calc.ihelp
        )
        eint = _interaction_energies(
            calc.interactions, result_charges, icache, calc.ihelp
        )
        for label, e in eint.items():
            out[f"energy.{label}"] = e.sum(-1)

        eint_total = sum(e.sum(-1) for e in eint.values())
        out["shell_charges"] = calc.ihelp.reduce_orbital_to_shell(mono)
        out["charges"] = calc.ihelp.reduce_orbital_to_atom(mono)
    else:
        from tad_mctc.batch import pack

        per_label: dict[str, list[Tensor]] = {}
        sh_list: list[Tensor] = []
        at_list: list[Tensor] = []
        systems = (
            calc.systems
            if calc.batch_mode == 1
            else (calc.system,) * int(pos.shape[0])
        )
        for b, sys_b in enumerate(systems):
            nat_b = int(sys_b.numbers.shape[0])
            nao_b = sys_b.ihelp.nao
            icache_b = sys_b.interactions.get_cache(
                numbers=sys_b.numbers,
                positions=pos[b, :nat_b],
                ihelp=sys_b.ihelp,
            )
            ch_b = Charges(
                mono=mono[b, :nao_b],
                dipole=(
                    None
                    if result_charges.dipole is None
                    else result_charges.dipole[b, :nat_b]
                ),
                quadrupole=(
                    None
                    if result_charges.quadrupole is None
                    else result_charges.quadrupole[b, :nat_b]
                ),
            )
            eint_b = _interaction_energies(
                sys_b.interactions, ch_b, icache_b, sys_b.ihelp
            )
            for label, e in eint_b.items():
                per_label.setdefault(label, []).append(e.sum(-1))

            sh_list.append(sys_b.ihelp.reduce_orbital_to_shell(mono[b, :nao_b]))
            at_list.append(sys_b.ihelp.reduce_orbital_to_atom(mono[b, :nao_b]))

        for label, items in per_label.items():
            out[f"energy.{label}"] = torch.stack(items, dim=0)

        eint_total = sum(
            torch.stack(items, dim=0) for items in per_label.values()
        )
        out["shell_charges"] = pack(sh_list)
        out["charges"] = pack(at_list)

    out["energy.scf"] = res.scf.sum(-1)
    out["energy.fermi"] = res.fenergy.sum(-1)
    out["energy.h0"] = out["energy.scf"] - eint_total
    if res.charges.dipole is not None:
        out["atomic_dipoles"] = res.charges.dipole

    if res.charges.quadrupole is not None:
        out["atomic_quadrupoles"] = res.charges.quadrupole

    out["iterations"] = res.iterations
    return out


def _forces(system: System, method: str, driver: str) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver)
    pos = system.positions.clone().requires_grad_(True)
    return {"forces": calc.forces(pos, *_args(system))}


def _field() -> Tensor:
    return torch.zeros(3, **DD, requires_grad=True)


def _dipole(system: System, method: str, driver: str) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver, in_field=True)
    pos = system.positions.clone()
    return {"dipole": calc.dipole(pos, *_args(system), field=_field())}


def _hessian(system: System, method: str, driver: str) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver)
    pos = system.positions.clone().requires_grad_(True)
    return {"hessian": calc.hessian(pos, *_args(system))}


def _polarizability(
    system: System, method: str, driver: str
) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver, in_field=True)
    pos = system.positions.clone()
    alpha = calc.polarizability(pos, *_args(system), field=_field())
    return {"polarizability": alpha}


def _dipole_deriv(
    system: System, method: str, driver: str
) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver, in_field=True)
    pos = system.positions.clone().requires_grad_(True)
    dmu = calc.dipole_deriv(pos, *_args(system), field=_field())
    return {"dipole_deriv": dmu}


def _hyperpolarizability(
    system: System, method: str, driver: str
) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver, in_field=True)
    pos = system.positions.clone()
    beta = calc.hyperpolarizability(pos, *_args(system), field=_field())
    return {"hyperpolarizability": beta}


def _pol_deriv(system: System, method: str, driver: str) -> dict[str, Tensor]:
    calc = _calculator(system, method, driver, in_field=True)
    pos = system.positions.clone().requires_grad_(True)
    return {"pol_deriv": calc.pol_deriv(pos, *_args(system), field=_field())}


_FUNCS: dict[str, Callable[[System, str, str], dict[str, Tensor]]] = {
    "energy": _energy,
    "charges": lambda *_: {},  # part of `_energy`
    "forces": _forces,
    "dipole": _dipole,
    "hessian": _hessian,
    "polarizability": _polarizability,
    "dipole_deriv": _dipole_deriv,
    "hyperpolarizability": _hyperpolarizability,
    "pol_deriv": _pol_deriv,
}


def groups_for(system: System) -> tuple[str, ...]:
    """Quantity groups computed for a system."""
    return BATCH_GROUPS if system.batched else tuple(QUANTITY_GROUPS)


def compute(
    system: System, method: str, driver: str, groups: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """
    Compute the quantities of the given groups.

    Every quantity uses a fresh calculator.

    Returns
    -------
    dict[str, np.ndarray]
        Quantities as float64 arrays (``iterations`` as int).
    """
    out: dict[str, np.ndarray] = {}
    for group in groups:
        for quantity in QUANTITY_GROUPS[group]:
            for key, value in _FUNCS[quantity](system, method, driver).items():
                out[key] = value.detach().cpu().numpy()

    return out


def inputs_of(system: System) -> dict[str, np.ndarray]:
    """Inputs of a system as plain arrays."""
    inputs = {
        "numbers": system.numbers.numpy(),
        "positions": system.positions.numpy(),
        "charge": system.charge.numpy(),
    }
    if system.spin is not None:
        inputs["spin"] = system.spin.numpy()

    return inputs


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _git_commit() -> str:
    """Current commit, with ``-dirty`` if ``src/`` has local changes."""
    try:
        commit = _git("rev-parse", "HEAD")
        dirty = _git("status", "--porcelain", "--", ":/src")
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"

    return commit + ("-dirty" if dirty else "")


def metadata(system: System, method: str, driver: str) -> dict[str, Any]:
    """Metadata stored with a reference file."""
    pkgs = ["dxtb", "torch", "numpy", "tad-mctc", "tad-dftd3", "tad-dftd4"]
    pkgs += ["tad-multicharge", "tad-libcint"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = version(p)
        except Exception:  # pragma: no cover
            versions[p] = "not installed"

    return {
        "system": system.name,
        "group": system.group,
        "note": system.note,
        "method": method,
        "driver": driver,
        "batch_mode": system.batch_mode,
        "scf": dict(SCF_OPTIONS),
        "dtype": "float64",
        "device": "cpu",
        "units": "atomic units (bohr, hartree, e)",
        "dxtb_commit": _git_commit(),
        "versions": versions,
        "torch_build": torch.__version__,
        "python": platform.python_version(),
        "groups": list(groups_for(system)),
        "derivatives": "autograd through the unrolled SCF, see compute.py",
    }
