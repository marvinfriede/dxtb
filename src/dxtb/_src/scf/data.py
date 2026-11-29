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
"""Immutable ``Node`` containers, boundary validation, and multipole row packing for SCF."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tools.compile import is_compiling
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
    InteractionPotentialPlan,
    build_interaction_potential_plan,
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
from dxtb._src.utils.tensors import disable_functorch
from dxtb._src.wavefunction.filling import FermiStatus, _FermiCoreState

from .spectral import (
    _all_true_host,
    _scalar_true_host,
    symmetric_inverse_sqrt,
)

if TYPE_CHECKING:
    from dxtb.config import ConfigSCF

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
    "setup_scf_inputs_core",
    "unpack_charges",
    "unpack_potential",
    "validate_scf_interactions",
]

_SQRT2 = math.sqrt(2.0)
_QUAD_WEIGHTS = (1.0, _SQRT2, 1.0, _SQRT2, _SQRT2, 1.0)


@dataclass(frozen=True)
class _PackedLayout:
    mono_shape: tuple[int, ...]
    dipole_shape: tuple[int, ...] | None = None
    quadrupole_shape: tuple[int, ...] | None = None

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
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
    potential_plan: InteractionPotentialPlan | None = context(default=None)
    all_orbitals_active: bool = context(default=False)
    all_atoms_active: bool = context(default=False)
    inv_chol_finite: bool = context(default=False)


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


def _valid_spin_list(items: list[object]) -> bool:
    return all(
        (
            _valid_spin_list(x)
            if isinstance(x, list)
            else isinstance(x, (int, float)) and not isinstance(x, bool)
        )
        for x in items
    )


def _chk_tensor(
    name: str,
    t: object,
    dev: torch.device,
    dt: torch.dtype | None,
    shp: tuple[int, ...] | None = None,
) -> None:
    if not isinstance(t, Tensor):
        raise TypeError(f"SCFInputs '{name}' must be a Tensor.")
    if t.device != dev:
        raise DeviceError(
            f"Device mismatch: numbers on '{dev}', '{name}' on '{t.device}'."
        )
    if dt is None:
        if t.is_floating_point() or t.is_complex() or t.dtype is torch.bool:
            raise TypeError(f"SCFInputs '{name}' must have an integer dtype.")
    elif t.dtype != dt:
        raise DtypeError(
            f"Dtype mismatch: expected '{dt}', '{name}' has '{t.dtype}'."
        )
    if shp is not None and tuple(t.shape) != shp:
        raise ValueError(f"SCFInputs '{name}' shape {tuple(t.shape)} != {shp}.")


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
    if not isinstance(numbers, Tensor) or numbers.numel() == 0:
        raise ValueError("SCFInputs require a non-empty atomic-number tensor.")
    dev = numbers.device
    _chk_tensor("numbers", numbers, dev, None)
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
    anc = (
        integrals.hcore
        if integrals is not None
        else (positions if positions is not None else refocc)
    )
    if not isinstance(anc, Tensor) or not anc.is_floating_point():
        raise TypeError("SCFInputs floating inputs must have a floating dtype.")
    fdt = anc.dtype

    if refocc is not None:
        _chk_tensor("refocc", refocc, dev, fdt)
        nus = ihelp.unique_angular.shape[-1]
        if tuple(refocc.shape) not in ((nus,), (*b, nus)):
            raise ValueError("SCFInputs 'refocc' shape is incompatible.")
    c_shps = ((), (1,)) if not b else ((*b, 1),)
    for name, val, shps in (("chrg", chrg, c_shps), ("spin", spin, ((*b, 1),))):
        if val is None or (
            name == "spin" and isinstance(val, list) and _valid_spin_list(val)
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
        _chk_tensor(name, val, dev, val.dtype)
        if tuple(val.shape) not in shps:
            raise ValueError(f"SCFInputs '{name}' shape is incompatible.")
    if positions is not None:
        _chk_tensor("positions", positions, dev, fdt, (*b, nat, 3))
    if integrals is not None:
        ispecs = (
            ("hcore", integrals.hcore, (*b, nao, nao)),
            ("overlap", integrals.overlap, (*b, nao, nao)),
            ("dipole", integrals.dipole, (*b, 3, nao, nao)),
            ("quadrupole", integrals.quadrupole, (*b, 6, nao, nao)),
        )
        for name, t, shp in ispecs:
            if t is not None:
                _chk_tensor(name, t, dev, fdt, shp)
    return dev, fdt, b, nat, nsh, nao


def _build_entries(
    interactions: InteractionList,
    data: InteractionListCache,
    dev: torch.device,
    fdt: torch.dtype,
    b: tuple[int, ...],
    nat: int,
    nsh: int,
) -> tuple[InteractionEntry, ...]:
    aes_f = (
        ("dkernel", (nat, 1)),
        ("qkernel", (nat, 1)),
        ("amat_sd", (nat, nat, 3)),
        ("amat_dd", (nat, nat, 3, 3)),
        ("amat_sq", (nat, nat, 6)),
    )
    ef_f = (("vat", (nat,)), ("vdp", (nat, 3)))
    efg_f = (*ef_f, ("vqp", (nat, 6)))
    fixed = {
        AES2Cache: ("aes2", aes_f),
        GeneralizedBornCache: ("generalized_born", (("mat", (nat, nat)),)),
        ElectricFieldCache: ("electric_field", ef_f),
        ElectricFieldGradCache: ("electric_field_grad", efg_f),
    }
    out: list[InteractionEntry] = []
    for comp in interactions.components:
        cache = data[comp.label]
        if isinstance(cache, ES2Cache):
            d = nsh if cache.shell_resolved else nat
            _chk_tensor("es2.mat", cache.mat, dev, fdt, (*b, d, d))
        elif isinstance(cache, ES3Cache):
            d = nsh if cache.shell_resolved else nat
            _chk_tensor("es3.hd", cache.hd, dev, fdt, (*b, d))
        elif type(cache) in fixed:
            pfx, flds = fixed[type(cache)]
            for fn, fs in flds:
                _chk_tensor(
                    f"{pfx}.{fn}", getattr(cache, fn), dev, fdt, (*b, *fs)
                )
        elif isinstance(cache, DispersionD4SCCache):
            rc6 = getattr(cache.model, "rc6", None)
            _chk_tensor("d4sc.model.rc6", rc6, dev, fdt)
            assert isinstance(rc6, Tensor)
            if rc6.ndim != len(b) + 4 or rc6.shape[-2] != rc6.shape[-1]:
                raise ValueError("SCFInputs 'd4sc.model.rc6' invalid.")
            nr = int(rc6.shape[-1])
            _chk_tensor(
                "d4sc.model.numbers", cache.model.numbers, dev, None, (*b, nat)
            )
            _chk_tensor("d4sc.model.rc6", rc6, dev, fdt, (*b, nat, nat, nr, nr))
            for lf in pytree.tree_leaves(cache.model):
                if isinstance(lf, Tensor):
                    _chk_tensor(
                        "d4sc.model",
                        lf,
                        dev,
                        fdt if lf.is_floating_point() else lf.dtype,
                    )
            _chk_tensor("d4sc.cn", cache.cn, dev, fdt, (*b, nat))
            _chk_tensor(
                "d4sc.dispmat", cache.dispmat, dev, fdt, (*b, nat, nat, nr, nr)
            )
        else:
            validate_setup_data(comp, cache)
            for lf in pytree.tree_leaves((comp, cache)):
                if isinstance(lf, Tensor):
                    if lf.is_complex():
                        raise TypeError(
                            f"SCFInputs '{comp.label}' must not be complex."
                        )
                    _chk_tensor(comp.label, lf, dev, lf.dtype)
        out.append(InteractionEntry(component=comp, cache=cache))
    return tuple(out)


def setup_scf_inputs_core(
    numbers: Tensor,
    integrals: IntegralMatrices,
    n0: Tensor,
    occupation: Tensor,
    nel: Tensor,
    entries: tuple[InteractionEntry, ...],
    ihelp: IndexHelper,
    config: ConfigSCF,
) -> SCFInputs:
    """Compute ``S^{-1/2}`` and build ``SCFInputs`` from pre-validated inputs."""
    assert integrals.hcore is not None and integrals.overlap is not None
    fdt = integrals.hcore.dtype
    b, nat, nao = tuple(numbers.shape[:-1]), numbers.shape[-1], n0.shape[-1]

    omask = ihelp.spread_shell_to_orbital(ihelp.orbitals_per_shell).to(
        torch.bool
    )
    all_orb = _all_true_host(omask)
    all_at = _all_true_host(numbers != 0)
    ovlp = torch.where(
        omask[..., :, None] & omask[..., None, :], integrals.overlap, 0.0
    ) + torch.diag_embed((~omask).to(fdt))
    inv_chol = symmetric_inverse_sqrt(ovlp)
    ic_fin = all_orb and _scalar_true_host(
        torch.isfinite(inv_chol).all(dim=(-1, -2))
    )

    fermi: FermiSettings | None = None
    if config.fermi.etemp > 0.0:
        kt_val = float(config.fermi.etemp) * KELVIN2AU
        eps = torch.finfo(fdt).eps
        dflt_d = (
            fdt != torch.float64
            and config.fermi.diff_order == defaults.FERMI_DIFF_ORDER
        )
        d_ord = (
            min(config.fermi.diff_order, 3)
            if dflt_d
            else int(config.fermi.diff_order)
        )
        thr = (
            min(eps**0.5, 1e5 * eps, 1e-4)
            if config.fermi.thresh is None
            else float(config.fermi.thresh)
        )
        kt_t = integrals.hcore.new_tensor(kt_val)
        fermi = FermiSettings(
            kt=kt_t,
            smear=kt_val >= 3.0e-7,
            maxiter=config.fermi.maxiter,
            threshold=thr,
            diff_order=d_ord,
            partition=config.fermi.partition,
        )

    ds = (
        None
        if integrals.dipole is None
        else (*b, nat, integrals.dipole.shape[-3])
    )
    qs = (
        None
        if integrals.quadrupole is None
        else (*b, nat, integrals.quadrupole.shape[-3])
    )
    lay = ChargeLayout((*b, nao), ds, qs)
    pot_plan = build_interaction_potential_plan(entries)
    return SCFInputs(
        numbers=numbers,
        index=ihelp,
        integrals=integrals,
        n0=n0,
        nel=nel,
        occupation=occupation,
        interactions=entries,
        charge_layout=lay,
        inverse_cholesky=inv_chol,
        orbital_mask=omask,
        fermi_settings=fermi,
        potential_plan=pot_plan,
        all_orbitals_active=all_orb,
        all_atoms_active=all_at,
        inv_chol_finite=ic_fin,
    )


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
    """Validate inputs, compute ``S^{-1/2}``, and build ``SCFInputs``."""
    if config.fermi.etemp < 0.0:
        raise ValueError("Electronic temperature must be non-negative.")
    if config.fermi.maxiter < 0:
        raise ValueError("Fermi maxiter must be non-negative.")
    validate_scf_interactions(interactions)
    dev, fdt, b, nat, nsh, nao = _validate_scf_preamble(
        numbers, ihelp, integrals=integrals
    )
    _chk_tensor("n0", n0, dev, fdt, (*b, nao))
    _chk_tensor("nel", nel, dev, fdt, (*b, 2))
    _chk_tensor("occupation", occupation, dev, fdt, (*b, 2, nao))
    entries = _build_entries(
        interactions, interaction_data, dev, fdt, b, nat, nsh
    )
    return setup_scf_inputs_core(
        numbers, integrals, n0, occupation, nel, entries, ihelp, config
    )


def scf_interactions_eligible(
    interactions: InteractionList,
) -> tuple[bool, str]:
    bad = [c for c in interactions.components if not isinstance(c, Interaction)]
    return not bad, ", ".join(
        f"{type(c).__module__}.{type(c).__qualname__}" for c in bad
    )


def validate_scf_interactions(interactions: InteractionList) -> None:
    ok, names = scf_interactions_eligible(interactions)
    if not ok:
        raise TypeError(
            f"SCF requires Interaction instances; got unsupported component(s): {names}."
        )
    validate_unique_interaction_labels(interactions.components)


def _row_lengths(
    x: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> tuple[tuple[int, ...], int]:
    lbl = "charge layout" if kind == "charge" else "layout"
    if x.ndim != 2 or x.shape[0] != len(shapes):
        raise ValueError(
            f"Packed {kind} iterate does not match the configured {lbl}."
        )
    lens = tuple(math.prod(s) for s in shapes)
    w = max(lens)
    if x.shape[-1] != w:
        raise ValueError(
            f"Packed {kind} width {x.shape[-1]} does not match {w}."
        )
    return lens, w


def _pad_rows(vals: list[Tensor]) -> Tensor:
    w = max(v.shape[-1] for v in vals)
    return torch.stack(
        [
            torch.cat((v, v.new_full((w - v.shape[-1],), defaults.PADNZ)))
            for v in vals
        ]
    )


def _unpack_rows(
    x: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> list[Tensor]:
    lens, _ = _row_lengths(x, shapes, kind)
    return [x[i, :ln].reshape(s) for i, (ln, s) in enumerate(zip(lens, shapes))]


_ROW_MASK_CACHE: dict[tuple[tuple[int, ...], int, torch.device], Tensor] = {}


def _cached_row_mask(
    lens: tuple[int, ...], w: int, device: torch.device
) -> Tensor:
    if is_compiling():
        col_idx = torch.arange(w, device=device)
        row_lens = torch.tensor(lens, device=device).unsqueeze(-1)
        return col_idx < row_lens
    key = (lens, w, device)
    mask = _ROW_MASK_CACHE.get(key)
    if mask is None:
        with disable_functorch():
            col_idx = torch.arange(w, device=device)
            row_lens = torch.tensor(lens, device=device).unsqueeze(-1)
            mask = col_idx < row_lens
        _ROW_MASK_CACHE[key] = mask
    return mask


def restore_layout_padding(
    val: Tensor, shapes: tuple[tuple[int, ...], ...], kind: str
) -> Tensor:
    lens, w = _row_lengths(val, shapes, kind)
    if len(shapes) == 1:
        return val
    return torch.where(
        _cached_row_mask(lens, w, val.device), val, defaults.PADNZ
    )


def mask_packed_rows(
    delta: Tensor,
    shapes: tuple[tuple[int, ...], ...],
    *,
    orbital_mask: Tensor,
    atom_mask: Tensor | None = None,
    kind: str,
    pad_value: float = 0.0,
    all_active: bool | None = None,
) -> Tensor:
    lens, w = _row_lengths(delta, shapes, kind)
    is_all_active = (
        all_active
        if all_active is not None
        else (_all_true_host(orbital_mask) and _all_true_host(atom_mask))
    )
    if pad_value == 0.0 and is_all_active:
        if len(shapes) == 1:
            return delta
        return torch.where(_cached_row_mask(lens, w, delta.device), delta, 0.0)
    assert atom_mask is not None
    rows: list[Tensor] = []
    for idx, (ln, shp) in enumerate(zip(lens, shapes)):
        act = delta[idx, :ln].reshape(shp)
        am = atom_mask.reshape(
            *atom_mask.shape, *((1,) * (act.ndim - atom_mask.ndim))
        )
        m = torch.where(orbital_mask if idx == 0 else am, act, 0.0)
        rows.append(
            torch.cat((m.reshape(-1), delta.new_full((w - ln,), pad_value)))
        )
    return torch.stack(rows)


_QUAD_TENSOR_CACHE: dict[
    tuple[tuple[float, ...], torch.dtype, torch.device], Tensor
] = {}


def _scale_quad(val: Tensor, *, mul: bool) -> Tensor:
    if is_compiling():
        fac = val.new_tensor(_QUAD_WEIGHTS)
        return val * fac if mul else val / fac
    key = (_QUAD_WEIGHTS, val.dtype, val.device)
    fac = _QUAD_TENSOR_CACHE.get(key)
    if fac is None:
        with disable_functorch():
            fac = torch.tensor(
                _QUAD_WEIGHTS, dtype=val.dtype, device=val.device
            )
        _QUAD_TENSOR_CACHE[key] = fac
    return val * fac if mul else val / fac


def pack_raw_multipoles(
    mono: Tensor,
    dipole: Tensor | None,
    quad: Tensor | None,
    layout: _PackedLayout,
    *,
    mul_quad: bool,
) -> Tensor:
    """Pack raw ``(mono, dipole, quad)`` tensors without ``Node`` allocation."""
    if layout.dipole_shape is None and layout.quadrupole_shape is None:
        return mono.reshape(1, -1)
    m_f = mono.reshape(-1)
    rows = [m_f]
    if layout.dipole_shape is not None:
        assert dipole is not None
        rows.append(dipole.reshape(-1))
    if layout.quadrupole_shape is not None:
        assert quad is not None
        rows.append(_scale_quad(quad, mul=mul_quad).reshape(-1))
    w = max(r.shape[0] for r in rows)
    out = mono.new_full((len(rows), w), defaults.PADNZ)
    for idx, r in enumerate(rows):
        out[idx, : r.shape[0]] = r
    return out


def unpack_raw_multipoles(
    x: Tensor, layout: _PackedLayout, *, kind: str, mul_quad: bool
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Unpack a 2D iterate into raw ``(mono, dipole, quad)`` tensors."""
    v = _unpack_rows(x, layout.shapes, kind)
    dip = v[1] if layout.dipole_shape is not None else None
    quad = (
        None
        if layout.quadrupole_shape is None
        else _scale_quad(v[-1], mul=mul_quad)
    )
    return v[0], dip, quad


def pack_charges(charges: Charges, layout: ChargeLayout) -> Tensor:
    vals: list[Tensor] = []
    specs = (
        ("Monopole", charges.mono, layout.mono_shape),
        ("Dipole", charges.dipole, layout.dipole_shape),
        ("Quadrupole", charges.quad, layout.quadrupole_shape),
    )
    for lbl, val, shp in specs:
        if shp is None:
            continue
        if val is None:
            raise ValueError(f"{lbl} charge is required by this layout.")
        vals.append(
            (
                _scale_quad(val, mul=True) if lbl == "Quadrupole" else val
            ).reshape(-1)
        )
    return _pad_rows(vals)


def unpack_charges(x: Tensor, layout: ChargeLayout) -> Charges:
    m, d, q = unpack_raw_multipoles(x, layout, kind="charge", mul_quad=False)
    return Charges(mono=m, dipole=d, quad=q)


def potential_layout(pot: Potential) -> PotentialLayout:
    if pot.mono is None:
        raise ValueError("A potential requires a monopole row.")
    ds = None if pot.dipole is None else tuple(pot.dipole.shape)
    qs = None if pot.quad is None else tuple(pot.quad.shape)
    return PotentialLayout(tuple(pot.mono.shape), ds, qs)


def pack_potential(pot: Potential, layout: PotentialLayout) -> Tensor:
    vals: list[Tensor] = []
    specs = (
        ("mono", pot.mono, layout.mono_shape),
        ("dipole", pot.dipole, layout.dipole_shape),
        ("quad", pot.quad, layout.quadrupole_shape),
    )
    for name, val, shp in specs:
        if shp is None:
            if val is not None:
                raise ValueError(f"Unexpected {name} potential component.")
            continue
        if val is None:
            raise ValueError(f"{name.capitalize()} potential is required.")
        if tuple(val.shape) != shp:
            raise ValueError(
                f"{name.capitalize()} potential shape {tuple(val.shape)} != {shp}."
            )
        vals.append(
            (_scale_quad(val, mul=False) if name == "quad" else val).reshape(-1)
        )
    return _pad_rows(vals)


def unpack_potential(x: Tensor, layout: PotentialLayout) -> Potential:
    m, d, q = unpack_raw_multipoles(x, layout, kind="potential", mul_quad=True)
    return Potential(mono=m, dipole=d, quad=q)
