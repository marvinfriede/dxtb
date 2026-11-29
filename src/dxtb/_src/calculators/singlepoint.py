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

import torch
from tad_mctc.exceptions import DeviceError, DtypeError

from dxtb import IndexHelper, labels
from dxtb._src import scf
from dxtb._src.calculators.model import ClassicalTermDescriptor, System
from dxtb._src.calculators.result import Result
from dxtb._src.components.classicals.dispersion.d3 import dispersion_d3_energy
from dxtb._src.components.classicals.dispersion.d4 import dispersion_d4_energy
from dxtb._src.components.classicals.halogen import halogen_energy
from dxtb._src.components.classicals.ies import ies_energy
from dxtb._src.components.classicals.repulsion.base import repulsion_energy
from dxtb._src.components.classicals.shortrangebond import (
    short_range_bond_energy,
)
from dxtb._src.components.custom import (
    CustomClassicalCoreSetup,
    validate_setup_data,
)
from dxtb._src.components.interactions import InteractionListCache
from dxtb._src.components.interactions.base import (
    validate_unique_interaction_labels,
)
from dxtb._src.components.interactions.coulomb.multipole import (
    AES2Setup,
    build_aes2_cache,
)
from dxtb._src.components.interactions.coulomb.secondorder import (
    ES2Setup,
    build_es2_cache,
)
from dxtb._src.components.interactions.coulomb.thirdorder import (
    ES3Setup,
    build_es3_cache,
)
from dxtb._src.components.interactions.dispersion.d4sc import (
    D4SCSetup,
    build_d4sc_cache,
    build_d4sc_energy_cache,
)
from dxtb._src.components.interactions.field.efield import (
    LABEL_EFIELD,
    ElectricField,
    build_electric_field_data,
)
from dxtb._src.components.interactions.field.efieldgrad import (
    LABEL_EFIELD_GRAD,
    ElectricFieldGrad,
    build_electric_field_grad_data,
)
from dxtb._src.components.interactions.solvation.alpb import (
    GeneralizedBornSetup,
    build_generalized_born_cache,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.integral.evaluation import IntegralSetup, evaluate_integrals
from dxtb._src.scf.data import InteractionEntry
from dxtb._src.timing import timer
from dxtb._src.typing import Any, Tensor
from dxtb._src.utils.tensors import normalize_device
from dxtb._src.xtb.h0 import H0Setup, build_hcore

__all__ = [
    "_singlepoint_core",
    "build_integral_matrices",
    "singlepoint",
    "system_singlepoint",
]

Scalar = Tensor | float | int


def _evaluate_classical_descriptor(
    desc: ClassicalTermDescriptor,
    pos: Tensor,
    charge: Tensor,
    *,
    q: Tensor | None = None,
) -> Tensor:
    s, k = desc.setup, desc.kind
    if k == "d3":
        return dispersion_d3_energy(s, pos)
    if k == "repulsion":
        return 0.5 * repulsion_energy(
            pos, s.mask, s.arep, s.kexp, s.zeff, s.cutoff
        ).sum(-1)
    if k == "srb":
        return short_range_bond_energy(s, pos)
    if k == "d4":
        return dispersion_d4_energy(s, pos, charge, q=q)
    if k == "ies":
        return ies_energy(s, pos, charge)
    if k == "halogen":
        return halogen_energy(s, pos)
    if k == "custom":
        assert isinstance(s, CustomClassicalCoreSetup)
        return s.evaluate_energy(pos, charge)
    raise RuntimeError(f"Unknown classical term kind '{k}'.")


def _builtin_cache(
    setup: Any, positions: Tensor, *, energy_only: bool = False
) -> Any:
    if isinstance(setup, ES2Setup):
        return build_es2_cache(setup, positions)
    if isinstance(setup, ES3Setup):
        return build_es3_cache(setup)
    if isinstance(setup, AES2Setup):
        return build_aes2_cache(setup, positions)
    if isinstance(setup, D4SCSetup):
        if energy_only:
            return build_d4sc_energy_cache(setup, positions)
        return build_d4sc_cache(setup, positions)
    if isinstance(setup, GeneralizedBornSetup):
        return build_generalized_born_cache(setup, positions)
    raise TypeError(f"Unsupported built-in interaction setup {type(setup)}.")


class _SystemInteractionData(InteractionListCache):
    def __init__(
        self, d4sc_setup: D4SCSetup | None, scf_kinds: dict[str, str]
    ) -> None:
        super().__init__()
        self.d4sc_setup = d4sc_setup
        self.scf_kinds = scf_kinds


def _custom_cache(sys: System, comp: Any, pos: Tensor) -> Any:
    cache = comp.get_cache(numbers=sys.numbers, positions=pos, ihelp=sys.ihelp)
    validate_setup_data(comp, cache)
    return cache


def _interaction_data(
    system: System, positions: Tensor, interactions: Any = None
) -> InteractionListCache:
    """Build call-local ``InteractionListCache`` for direct SCF callers."""
    ilist = system.interactions if interactions is None else interactions
    validate_unique_interaction_labels(ilist.components)
    has_d4 = system.d4sc_interaction is not None and any(
        i is system.d4sc_interaction for i in ilist.components
    )
    kinds: dict[str, str] = {}
    data = _SystemInteractionData(system.d4sc_setup if has_d4 else None, kinds)
    for inter in ilist.components:
        term = next(
            (t for t in system.interaction_terms if t.component is inter), None
        )
        if term is not None and term.kind != "custom":
            kinds[inter.label] = term.kind
            data[inter.label] = _builtin_cache(term.setup, positions)
        elif type(inter) is ElectricField:
            data[inter.label] = build_electric_field_data(
                positions, inter.field
            )
        elif type(inter) is ElectricFieldGrad:
            data[inter.label] = build_electric_field_grad_data(
                positions, inter.field_grad
            )
        else:
            data[inter.label] = _custom_cache(system, inter, positions)
    return data


def _build_entries(
    sys: System,
    pos: Tensor,
    field: Tensor | None,
    fgrad: Tensor | None,
    *,
    energy_only: bool = False,
) -> tuple[InteractionEntry, ...]:
    out: list[InteractionEntry] = []
    for t in sys.interaction_terms:
        c = (
            _builtin_cache(t.setup, pos, energy_only=energy_only)
            if t.kind != "custom"
            else _custom_cache(sys, t.component, pos)
        )
        out.append(InteractionEntry(component=t.component, cache=c))
    if field is not None:
        if any(e.component.label == LABEL_EFIELD for e in out):
            raise ValueError(
                f"Explicit field= conflicts with '{LABEL_EFIELD}'."
            )
        ef = ElectricField(field=field)
        out.append(
            InteractionEntry(
                component=ef, cache=build_electric_field_data(pos, field)
            )
        )
    if fgrad is not None:
        if any(e.component.label == LABEL_EFIELD_GRAD for e in out):
            raise ValueError(
                f"Explicit field_grad= conflicts with '{LABEL_EFIELD_GRAD}'."
            )
        efg = ElectricFieldGrad(field_grad=fgrad)
        out.append(
            InteractionEntry(
                component=efg, cache=build_electric_field_grad_data(pos, fgrad)
            )
        )
    return tuple(out)


def _integrals_core(
    iset: IntegralSetup,
    h0: H0Setup,
    ihelp: IndexHelper,
    pos: Tensor,
    chrg: Scalar,
) -> tuple[IntegralMatrices, Tensor]:
    ovlp, dip, quad = evaluate_integrals(iset, pos)
    hc, refocc = build_hcore(h0, pos, ovlp, charge=chrg, ihelp=ihelp)
    mats = IntegralMatrices(
        hcore=hc.to(pos.device), overlap=ovlp, dipole=dip, quadrupole=quad
    )
    return mats, refocc.to(pos.device)


def build_integral_matrices(
    integral_setup: IntegralSetup,
    h0_setup: H0Setup,
    ihelp: IndexHelper,
    positions: Tensor,
    charge: Scalar,
) -> tuple[IntegralMatrices, Tensor]:
    """Build the one-electron matrices and reference shell occupations."""
    if not isinstance(ihelp, IndexHelper):
        raise TypeError(f"Expected IndexHelper, got {type(ihelp).__name__}.")
    if not ihelp.has_uniform_device(positions.device):
        raise DeviceError(
            f"Device mismatch: IndexHelper is not on '{positions.device}'."
        )
    return _integrals_core(integral_setup, h0_setup, ihelp, positions, charge)


def _call_scalar(name: str, val: Scalar, pos: Tensor) -> Tensor:
    if isinstance(val, Tensor):
        if val.dtype is torch.bool or val.is_complex():
            raise TypeError(f"{name} must be a real numeric tensor.")
        if normalize_device(val.device) != normalize_device(pos.device):
            raise DeviceError(
                f"Device mismatch for {name}: '{val.device}' vs '{pos.device}'."
            )
        if val.dtype != pos.dtype:
            raise DtypeError(
                f"Dtype mismatch for {name}: '{val.dtype}' vs '{pos.dtype}'."
            )
        if val.ndim == 0 or val.shape == (1,):
            return val.reshape(1)
        raise ValueError(
            f"Core singlepoint expects {name} to be a scalar or a one-element tensor."
        )
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return torch.tensor([val], dtype=pos.dtype, device=pos.device)
    raise TypeError(f"{name} must be a Tensor or Python number.")


def _call_tensor(
    name: str, val: Tensor | None, pos: Tensor, shp: tuple[int, ...]
) -> Tensor | None:
    if val is None:
        return None
    if not isinstance(val, Tensor):
        raise TypeError(f"{name} must be a Tensor or None.")
    if val.shape != shp:
        raise ValueError(
            f"{name} must have shape {shp}, got {tuple(val.shape)}."
        )
    if normalize_device(val.device) != normalize_device(pos.device):
        raise DeviceError(
            f"Device mismatch for {name}: '{val.device}' vs '{pos.device}'."
        )
    if val.dtype != pos.dtype:
        raise DtypeError(
            f"Dtype mismatch for {name}: '{val.dtype}' vs '{pos.dtype}'."
        )
    return val


def _validate_inputs(
    sys: System,
    pos: Tensor,
    chrg: Scalar,
    spin: Scalar | None,
    f: Tensor | None,
    fg: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    if not isinstance(sys, System) or sys.numbers.ndim != 1:
        raise ValueError("Core singlepoint accepts one 1D System at a time.")
    sys._validate()
    if not isinstance(pos, Tensor):
        raise TypeError("positions must be a torch.Tensor.")
    if pos.shape != (sys.numbers.shape[0], 3):
        raise ValueError(
            "Core singlepoint expects positions with shape (nat, 3)."
        )
    if normalize_device(pos.device) != normalize_device(sys.device):
        raise DeviceError(
            f"Device mismatch: System '{sys.device}', positions '{pos.device}'."
        )
    if pos.dtype != sys.dtype:
        raise DtypeError(
            f"Dtype mismatch: System '{sys.dtype}', positions '{pos.dtype}'."
        )
    c = _call_scalar("charge", chrg, pos)
    s = None if spin is None else _call_scalar("spin", spin, pos)
    ft, fgt = _call_tensor("field", f, pos, (3,)), _call_tensor(
        "field_grad", fg, pos, (3, 3)
    )
    if ft is not None and sys.config.ints.level < labels.INTLEVEL_DIPOLE:
        raise RuntimeError("An electric field requires dipole integrals.")
    if fgt is not None and sys.config.ints.level < labels.INTLEVEL_QUADRUPOLE:
        raise RuntimeError(
            "An electric field gradient requires quadrupole integrals."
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
    cls_pairs: list[tuple[str, Tensor]] = []
    for term in sys.classical_terms:
        timer.start(term.label, parent_uid="Classicals")
        cls_pairs.append(
            (term.label, _evaluate_classical_descriptor(term, pos, chrg))
        )
        timer.stop(term.label)
    e_cls = (
        torch.stack([v for _, v in cls_pairs]).sum(0)
        if cls_pairs
        else pos.new_zeros(pos.shape[:-1])
    )

    if {"all", "scf"} & set(cfg.exclude):
        z, it0 = torch.zeros_like(e_cls), torch.zeros(
            (), dtype=torch.int64, device=pos.device
        )
        return Result.snapshot(
            energy=e_cls,
            scf=z,
            classical=tuple(cls_pairs),
            fenergy=z,
            iterations=it0,
        )

    if sys.h0_setup is None:
        raise NotImplementedError("Core Hamiltonian setup is missing.")
    if sys.integral_setup is None:
        raise NotImplementedError("Single-system integral setup is missing.")
    if cfg.ints.level < labels.INTLEVEL_HCORE:
        raise NotImplementedError(
            f"Core Hamiltonian missing (int_level='{cfg.ints.level}')."
        )

    mats, refocc = _integrals_core(
        sys.integral_setup, sys.h0_setup, sys.ihelp, pos, chrg
    )
    entries = _build_entries(sys, pos, f, fg)
    sr = scf.solve(
        sys.numbers,
        pos,
        chrg,
        spin,
        sys.interactions,
        InteractionListCache(),
        sys.ihelp,
        cfg.scf,
        mats,
        refocc,
        _entries=entries,
        _eager=eager,
    )
    return Result.snapshot(
        energy=e_cls + sr.energy + sr.fenergy,
        scf=sr.energy,
        classical=tuple(cls_pairs),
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
    )


def singlepoint(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Result:
    """Evaluate one 1D ``System`` with eager convergence diagnostics."""
    norm = _validate_inputs(system, positions, chrg, spin, field, field_grad)
    return _singlepoint_core(system, positions, *norm, eager=True)


def system_singlepoint(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Result:
    """Evaluate one 1D ``System`` with fixed-trip transform-safe semantics."""
    norm = _validate_inputs(system, positions, chrg, spin, field, field_grad)
    return _singlepoint_core(system, positions, *norm, eager=False)


_singlepoint_eager = singlepoint
