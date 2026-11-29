# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2026 Grimme Group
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
"""Immutable ``Node`` containers, input validation, and multipole row packing for SCF."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import Node, child, context
from tad_mctc.units.energy import KELVIN2AU
from torch.utils import _pytree as pytree

from dxtb import IndexHelper
from dxtb._src.components.custom import validate_setup_data
from dxtb._src.components.interactions import (
    Charges,
    Interaction,
    InteractionList,
    InteractionListCache,
    Potential,
)
from dxtb._src.components.interactions.base import (
    InteractionCache,
    validate_unique_interaction_labels,
)
from dxtb._src.components.interactions.coulomb.multipole import AES2Cache
from dxtb._src.components.interactions.coulomb.secondorder import ES2Cache
from dxtb._src.components.interactions.coulomb.thirdorder import ES3Cache
from dxtb._src.components.interactions.dispersion.d4sc import (
    DispersionD4SCCache,
)
from dxtb._src.components.interactions.field.efield import ElectricFieldCache
from dxtb._src.components.interactions.field.efieldgrad import (
    ElectricFieldGradCache,
)
from dxtb._src.components.interactions.solvation.alpb import (
    GeneralizedBornCache,
)
from dxtb._src.constants import defaults
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.typing import Tensor
from dxtb._src.wavefunction.filling import FermiStatus, _FermiCoreState
from dxtb.config import ConfigSCF

from .spectral import symmetric_inverse_sqrt

__all__ = [
    "ChargeLayout",
    "Charges",
    "FermiSettings",
    "InteractionEntry",
    "Potential",
    "PotentialLayout",
    "SCFInputs",
    "SCFResult",
    "SCFStep",
    "mask_packed_rows",
    "pack_charges",
    "pack_potential",
    "potential_layout",
    "restore_layout_padding",
    "scf_interactions_eligible",
    "setup_scf_inputs",
    "unpack_charges",
    "unpack_potential",
    "validate_scf_interactions",
]

_SQRT2 = math.sqrt(2.0)
_QUAD_WEIGHT_FACTORS = (1.0, _SQRT2, 1.0, _SQRT2, _SQRT2, 1.0)


@dataclass(frozen=True)
class _PackedLayout:
    """Row shapes of a packed monopole/dipole/quadrupole iterate."""

    mono_shape: tuple[int, ...]
    dipole_shape: tuple[int, ...] | None = None
    quadrupole_shape: tuple[int, ...] | None = None

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        """Return the active component shapes in row order."""
        pts = (self.mono_shape, self.dipole_shape, self.quadrupole_shape)
        return tuple(s for s in pts if s is not None)


@dataclass(frozen=True)
class ChargeLayout(_PackedLayout):
    """Static layout for packing and unpacking ``Charges``."""


@dataclass(frozen=True)
class PotentialLayout(_PackedLayout):
    """Static layout for packing and unpacking ``Potential``."""

    def __post_init__(self) -> None:
        if self.quadrupole_shape is not None and self.dipole_shape is None:
            raise ValueError(
                "Quadrupole potential requires a dipole potential."
            )


class FermiSettings(Node):
    """Immutable Fermi occupation and free-energy settings."""

    kt: Tensor = child()
    smear: bool = context()
    maxiter: int = context()
    threshold: float = context()
    diff_order: int = context()
    partition: int = context()


class InteractionEntry(Node):
    """Paired ``Interaction`` component and its precomputed ``InteractionCache``."""

    component: Interaction = child(keep_dtype=True)
    cache: InteractionCache = child(keep_dtype=True)


class SCFInputs(Node):
    """Immutable PyTree-compatible inputs for one SCF solve."""

    numbers: Tensor = child(keep_dtype=True)
    index: IndexHelper = child(keep_dtype=True)
    integrals: IntegralMatrices = child()
    n0: Tensor = child()
    nel: Tensor = child()
    occupation: Tensor = child()
    interactions: tuple[InteractionEntry, ...] = child(keep_dtype=True)
    charge_layout: ChargeLayout = context()
    inverse_cholesky: Tensor = child()
    orbital_mask: Tensor = child(keep_dtype=True)
    fermi_settings: FermiSettings | None = child(default=None)


class SCFStep(Node):
    """Single SCF map evaluation and electronic observables."""

    mapped_x: Tensor = child()
    hamiltonian: Tensor = child()
    density: Tensor = child()
    emo: Tensor = child()
    coefficients: Tensor = child()
    occupation: Tensor = child()
    charges: Charges = child()
    orbital_energy: Tensor = child()
    driving_potential: Potential | None = child(default=None)
    fermi_status: FermiStatus | None = child(default=None, keep_dtype=True)
    fermi_state: _FermiCoreState | None = child(default=None, keep_dtype=True)
    fenergy_trace: Tensor | None = child(default=None)


class SCFResult(Node):
    """Unified output container of an SCF or GFN0 single-step solve."""

    charges: Charges = child()
    coefficients: Tensor = child()
    density: Tensor = child()
    emo: Tensor = child()
    energy: Tensor = child()
    fenergy: Tensor = child()
    hamiltonian: Tensor = child()
    occupation: Tensor = child()
    potential: Potential = child()
    iterations: Tensor = child(keep_dtype=True)
    converged: Tensor = child(keep_dtype=True)
    residual: Tensor = child()


def _is_valid_spin_list(items: list[object]) -> bool:
    """Return whether nested list elements are numeric non-boolean spin values."""
    return all(
        (
            _is_valid_spin_list(x)
            if isinstance(x, list)
            else isinstance(x, (int, float)) and not isinstance(x, bool)
        )
        for x in items
    )


def _check_scf_tensor(
    name: str,
    tensor: object,
    dev: torch.device,
    dtype: torch.dtype | None,
    expected_shape: tuple[int, ...] | None = None,
) -> None:
    """Validate device, dtype, and optional shape of one SCF input tensor."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"SCFInputs '{name}' must be a Tensor.")
    if tensor.device != dev:
        raise DeviceError(
            f"Device mismatch: numbers is on '{dev}', but '{name}' is on '{tensor.device}'."
        )
    if dtype is None:
        if (
            tensor.is_floating_point()
            or tensor.is_complex()
            or tensor.dtype is torch.bool
        ):
            raise TypeError(f"SCFInputs '{name}' must have an integer dtype.")
    elif tensor.dtype != dtype:
        raise DtypeError(
            f"Dtype mismatch: expected '{dtype}', but '{name}' has dtype '{tensor.dtype}'."
        )
    if expected_shape is not None and tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"SCFInputs '{name}' shape {tuple(tensor.shape)} does not match {expected_shape}."
        )


def _validate_scf_preamble(
    numbers: Tensor,
    ihelp: IndexHelper,
    *,
    integrals: IntegralMatrices | None = None,
    positions: Tensor | None = None,
    refocc: Tensor | None = None,
    chrg: object = None,
    spin: object = None,
) -> tuple[torch.device, torch.dtype, tuple[int, ...], int, int, int]:
    """Validate structural shapes, device, and dtype of SCF entry inputs."""
    if not isinstance(numbers, Tensor) or numbers.numel() == 0:
        raise ValueError("SCFInputs require a non-empty atomic-number tensor.")
    dev = numbers.device
    _check_scf_tensor("numbers", numbers, dev, None)
    if not isinstance(ihelp, IndexHelper):
        raise TypeError("SCFInputs requires an IndexHelper.")
    if any(
        not isinstance(getattr(ihelp, k), Tensor) for k in ihelp._child_names
    ):
        raise TypeError("IndexHelper fields must be torch.Tensor instances.")
    if not ihelp.has_uniform_device(dev):
        raise DeviceError("Device mismatch between numbers and IndexHelper.")
    ihelp._validate()
    if ihelp.unique_angular.dtype is not torch.int64:
        raise TypeError("SCFInputs IndexHelper must have dtype torch.int64.")
    if numbers.ndim != (1 if ihelp.batch_mode == 0 else 2):
        raise ValueError(
            "SCF numbers rank does not match IndexHelper.batch_mode."
        )
    if ihelp.atom_to_unique.shape != numbers.shape:
        raise ValueError(
            "SCFInputs IndexHelper atom shape does not match numbers."
        )

    b, nat = tuple(numbers.shape[:-1]), numbers.shape[-1]
    nsh, nao = ihelp.shells_to_atom.shape[-1], ihelp.orbitals_to_shell.shape[-1]
    if nsh == 0 or nao == 0:
        raise ValueError("SCF requires at least one shell and orbital.")
    if integrals is not None and (
        integrals.hcore is None or integrals.overlap is None
    ):
        raise ValueError("SCFInputs require hcore and overlap integrals.")
    anchor = (
        integrals.hcore
        if integrals is not None
        else (positions if positions is not None else refocc)
    )
    if not isinstance(anchor, Tensor) or not anchor.is_floating_point():
        raise TypeError("SCFInputs floating inputs must have a floating dtype.")
    fdtype = anchor.dtype

    if refocc is not None:
        _check_scf_tensor("refocc", refocc, dev, fdtype)
        nus = ihelp.unique_angular.shape[-1]
        if tuple(refocc.shape) not in ((nus,), (*b, nus)):
            raise ValueError("SCFInputs 'refocc' shape is incompatible.")
    for name, val, shapes in (
        ("chrg", chrg, ((), (1,)) if not b else ((*b, 1),)),
        ("spin", spin, ((*b, 1),)),
    ):
        if val is None or (
            name == "spin"
            and isinstance(val, list)
            and _is_valid_spin_list(val)
        ):
            continue
        if (
            not isinstance(val, Tensor)
            or val.is_complex()
            or val.dtype is torch.bool
        ):
            raise TypeError(
                f"SCFInputs '{name}' must be a real numeric tensor."
            )
        _check_scf_tensor(name, val, dev, val.dtype)
        if tuple(val.shape) not in shapes:
            raise ValueError(f"SCFInputs '{name}' shape is incompatible.")
    if positions is not None:
        _check_scf_tensor("positions", positions, dev, fdtype, (*b, nat, 3))
    if integrals is not None:
        for name, t, shp in (
            ("hcore", integrals.hcore, (*b, nao, nao)),
            ("overlap", integrals.overlap, (*b, nao, nao)),
            ("dipole", integrals.dipole, (*b, 3, nao, nao)),
            ("quadrupole", integrals.quadrupole, (*b, 6, nao, nao)),
        ):
            if t is not None:
                _check_scf_tensor(name, t, dev, fdtype, shp)
    return dev, fdtype, b, nat, nsh, nao


def _build_entries(
    interactions: InteractionList,
    data: InteractionListCache,
    dev: torch.device,
    fdtype: torch.dtype,
    b: tuple[int, ...],
    nat: int,
    nsh: int,
) -> tuple[InteractionEntry, ...]:
    """Validate interaction caches and pair each component with its cache."""
    fixed_specs = {
        AES2Cache: (
            "aes2",
            (
                ("dkernel", (nat, 1)),
                ("qkernel", (nat, 1)),
                ("amat_sd", (nat, nat, 3)),
                ("amat_dd", (nat, nat, 3, 3)),
                ("amat_sq", (nat, nat, 6)),
            ),
        ),
        GeneralizedBornCache: ("generalized_born", (("mat", (nat, nat)),)),
        ElectricFieldCache: (
            "electric_field",
            (("vat", (nat,)), ("vdp", (nat, 3))),
        ),
        ElectricFieldGradCache: (
            "electric_field_grad",
            (("vat", (nat,)), ("vdp", (nat, 3)), ("vqp", (nat, 6))),
        ),
    }
    entries: list[InteractionEntry] = []
    for comp in interactions.components:
        cache = data[comp.label]
        if isinstance(cache, ES2Cache):
            d = nsh if cache.shell_resolved else nat
            _check_scf_tensor("es2.mat", cache.mat, dev, fdtype, (*b, d, d))
        elif isinstance(cache, ES3Cache):
            d = nsh if cache.shell_resolved else nat
            _check_scf_tensor("es3.hd", cache.hd, dev, fdtype, (*b, d))
        elif type(cache) in fixed_specs:
            pfx, fields = fixed_specs[type(cache)]
            for fn, fs in fields:
                _check_scf_tensor(
                    f"{pfx}.{fn}", getattr(cache, fn), dev, fdtype, (*b, *fs)
                )
        elif isinstance(cache, DispersionD4SCCache):
            rc6 = getattr(cache.model, "rc6", None)
            _check_scf_tensor("d4sc.model.rc6", rc6, dev, fdtype)
            assert isinstance(rc6, Tensor)
            if rc6.ndim != len(b) + 4 or rc6.shape[-2] != rc6.shape[-1]:
                raise ValueError("SCFInputs 'd4sc.model.rc6' invalid.")
            nr = int(rc6.shape[-1])
            _check_scf_tensor(
                "d4sc.model.numbers", cache.model.numbers, dev, None, (*b, nat)
            )
            _check_scf_tensor(
                "d4sc.model.rc6", rc6, dev, fdtype, (*b, nat, nat, nr, nr)
            )
            for leaf in pytree.tree_leaves(cache.model):
                if isinstance(leaf, Tensor):
                    dt = fdtype if leaf.is_floating_point() else leaf.dtype
                    _check_scf_tensor("d4sc.model", leaf, dev, dt)
            _check_scf_tensor("d4sc.cn", cache.cn, dev, fdtype, (*b, nat))
            _check_scf_tensor(
                "d4sc.dispmat",
                cache.dispmat,
                dev,
                fdtype,
                (*b, nat, nat, nr, nr),
            )
        else:
            validate_setup_data(comp, cache)
            for leaf in pytree.tree_leaves((comp, cache)):
                if isinstance(leaf, Tensor):
                    if leaf.is_complex():
                        raise TypeError(
                            f"SCFInputs '{comp.label}' must not be complex."
                        )
                    _check_scf_tensor(comp.label, leaf, dev, leaf.dtype)
        entries.append(InteractionEntry(component=comp, cache=cache))
    return tuple(entries)


def setup_scf_inputs(
    numbers: Tensor,
    integrals: IntegralMatrices,
    n0: Tensor,
    occupation: Tensor,
    nel: Tensor,
    interactions: InteractionList,
    interaction_data: InteractionListCache,
    ihelp: IndexHelper,
    config: ConfigSCF,
) -> SCFInputs:
    """Validate inputs, compute ``S^{-1/2}``, and build an immutable ``SCFInputs``."""
    if config.fermi.etemp < 0.0:
        raise ValueError("Electronic temperature must be non-negative.")
    if config.fermi.maxiter < 0:
        raise ValueError("Fermi maxiter must be non-negative.")
    validate_scf_interactions(interactions)
    dev, fdtype, b, nat, nsh, nao = _validate_scf_preamble(
        numbers, ihelp, integrals=integrals
    )
    _check_scf_tensor("n0", n0, dev, fdtype, (*b, nao))
    _check_scf_tensor("nel", nel, dev, fdtype, (*b, 2))
    _check_scf_tensor("occupation", occupation, dev, fdtype, (*b, 2, nao))
    entries = _build_entries(
        interactions, interaction_data, dev, fdtype, b, nat, nsh
    )

    omask = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell).to(
        torch.bool
    )
    pair = omask[..., :, None] & omask[..., None, :]
    ovlp = torch.where(pair, integrals.overlap, 0.0) + torch.diag_embed(
        (~omask).to(fdtype)
    )
    inv_chol = symmetric_inverse_sqrt(ovlp)

    fermi: FermiSettings | None = None
    if config.fermi.etemp > 0.0:
        kt_val = float(config.fermi.etemp) * KELVIN2AU
        eps = torch.finfo(fdtype).eps
        d_ord = (
            min(config.fermi.diff_order, 3)
            if fdtype != torch.float64
            and config.fermi.diff_order == defaults.FERMI_DIFF_ORDER
            else int(config.fermi.diff_order)
        )
        thr = (
            min(eps**0.5, 1e5 * eps, 1e-4)
            if config.fermi.thresh is None
            else float(config.fermi.thresh)
        )
        fermi = FermiSettings(
            kt=integrals.hcore.new_tensor(kt_val),
            smear=kt_val >= 3.0e-7,
            maxiter=config.fermi.maxiter,
            threshold=thr,
            diff_order=d_ord,
            partition=config.fermi.partition,
        )

    dip_s = (
        None
        if integrals.dipole is None
        else (*b, nat, integrals.dipole.shape[-3])
    )
    quad_s = (
        None
        if integrals.quadrupole is None
        else (*b, nat, integrals.quadrupole.shape[-3])
    )
    return SCFInputs(
        numbers=numbers,
        index=ihelp,
        integrals=integrals,
        n0=n0,
        nel=nel,
        occupation=occupation,
        interactions=entries,
        charge_layout=ChargeLayout((*b, nao), dip_s, quad_s),
        inverse_cholesky=inv_chol,
        orbital_mask=omask,
        fermi_settings=fermi,
    )


def scf_interactions_eligible(
    interactions: InteractionList,
) -> tuple[bool, str]:
    """Return whether every entry in ``interactions`` is an ``Interaction``."""
    bad = [c for c in interactions.components if not isinstance(c, Interaction)]
    return not bad, ", ".join(
        f"{type(c).__module__}.{type(c).__qualname__}" for c in bad
    )


def validate_scf_interactions(interactions: InteractionList) -> None:
    """Validate ``Interaction`` types and unique labels on ``interactions``."""
    ok, names = scf_interactions_eligible(interactions)
    if not ok:
        raise TypeError(
            f"SCF requires Interaction instances; got unsupported component(s): {names}."
        )
    validate_unique_interaction_labels(interactions.components)


def _row_lengths(
    x: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> tuple[tuple[int, ...], int]:
    """Validate a packed 2D multipole tensor against ``shapes`` and return row lengths."""
    lbl = "charge layout" if kind == "charge" else "layout"
    if x.ndim != 2 or x.shape[0] != len(shapes):
        raise ValueError(
            f"Packed {kind} iterate does not match the configured {lbl}."
        )
    lens = tuple(math.prod(s) for s in shapes)
    width = max(lens)
    if x.shape[-1] != width:
        raise ValueError(
            f"Packed {kind} width {x.shape[-1]} does not match {width}."
        )
    return lens, width


def _pad_rows(values: list[Tensor]) -> Tensor:
    """Stack 1D component rows right-padded with ``PADNZ`` to uniform width."""
    w = max(v.shape[-1] for v in values)
    return torch.stack(
        [
            torch.cat((v, v.new_full((w - v.shape[-1],), defaults.PADNZ)))
            for v in values
        ]
    )


def _unpack_rows(
    x: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> list[Tensor]:
    """Slice and reshape active multipole components from a packed 2D iterate."""
    lens, _ = _row_lengths(x, shapes, kind)
    return [x[i, :ln].reshape(s) for i, (ln, s) in enumerate(zip(lens, shapes))]


def restore_layout_padding(
    value: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> Tensor:
    """Restore ``PADNZ`` tails on a packed iterate without altering active entries."""
    return _pad_rows([t.reshape(-1) for t in _unpack_rows(value, shapes, kind)])


def mask_packed_rows(
    delta: Tensor,
    shapes: tuple[tuple[int, ...], ...],
    *,
    orbital_mask: Tensor,
    atom_mask: Tensor,
    kind: str,
    pad_value: float = 0.0,
) -> Tensor:
    """Zero inactive orbital/atom entries and set padding tails to ``pad_value``."""
    lens, w = _row_lengths(delta, shapes, kind)
    rows: list[Tensor] = []
    for idx, (ln, shp) in enumerate(zip(lens, shapes)):
        act = delta[idx, :ln].reshape(shp)
        am = atom_mask.reshape(
            *atom_mask.shape, *((1,) * (act.ndim - atom_mask.ndim))
        )
        masked = torch.where(orbital_mask if idx == 0 else am, act, 0.0)
        rows.append(
            torch.cat(
                (masked.reshape(-1), delta.new_full((w - ln,), pad_value))
            )
        )
    return torch.stack(rows)


def _scale_quad(val: Tensor, *, mul: bool) -> Tensor:
    """Scale or unscale off-diagonal quadrupole entries by ``sqrt(2)``."""
    fac = val.new_tensor(_QUAD_WEIGHT_FACTORS)
    return val * fac if mul else val / fac


def pack_charges(charges: Charges, layout: ChargeLayout) -> Tensor:
    """Pack ``Charges`` into a 2D Frobenius-weighted iterate tensor."""
    vals: list[Tensor] = []
    for label, val, shp in (
        ("Monopole", charges.mono, layout.mono_shape),
        ("Dipole", charges.dipole, layout.dipole_shape),
        ("Quadrupole", charges.quad, layout.quadrupole_shape),
    ):
        if shp is None:
            continue
        if val is None:
            raise ValueError(f"{label} charge is required by this layout.")
        vals.append(
            (
                _scale_quad(val, mul=True) if label == "Quadrupole" else val
            ).reshape(-1)
        )
    return _pad_rows(vals)


def unpack_charges(x: Tensor, layout: ChargeLayout) -> Charges:
    """Unpack a 2D Frobenius-weighted iterate tensor into ``Charges``."""
    v = _unpack_rows(x, layout.shapes, "charge")
    q = (
        None
        if layout.quadrupole_shape is None
        else _scale_quad(v[-1], mul=False)
    )
    return Charges(
        mono=v[0],
        dipole=v[1] if layout.dipole_shape is not None else None,
        quad=q,
    )


def potential_layout(potential: Potential) -> PotentialLayout:
    """Derive a ``PotentialLayout`` from an existing ``Potential`` container."""
    if potential.mono is None:
        raise ValueError("A potential requires a monopole row.")
    return PotentialLayout(
        tuple(potential.mono.shape),
        None if potential.dipole is None else tuple(potential.dipole.shape),
        None if potential.quad is None else tuple(potential.quad.shape),
    )


def pack_potential(potential: Potential, layout: PotentialLayout) -> Tensor:
    """Pack ``Potential`` into a dual Frobenius-weighted 2D iterate tensor."""
    vals: list[Tensor] = []
    for name, val, shp in (
        ("mono", potential.mono, layout.mono_shape),
        ("dipole", potential.dipole, layout.dipole_shape),
        ("quad", potential.quad, layout.quadrupole_shape),
    ):
        if shp is None:
            if val is not None:
                raise ValueError(f"Unexpected {name} potential component.")
            continue
        if val is None:
            raise ValueError(f"{name.capitalize()} potential is required.")
        if tuple(val.shape) != shp:
            raise ValueError(
                f"{name.capitalize()} potential shape {tuple(val.shape)} does not match {shp}."
            )
        vals.append(
            (_scale_quad(val, mul=False) if name == "quad" else val).reshape(-1)
        )
    return _pad_rows(vals)


def unpack_potential(x: Tensor, layout: PotentialLayout) -> Potential:
    """Unpack a dual Frobenius-weighted 2D iterate tensor into ``Potential``."""
    v = _unpack_rows(x, layout.shapes, "potential")
    q = (
        None
        if layout.quadrupole_shape is None
        else _scale_quad(v[-1], mul=True)
    )
    return Potential(
        mono=v[0],
        dipole=v[1] if layout.dipole_shape is not None else None,
        quad=q,
    )
