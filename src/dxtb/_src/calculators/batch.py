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
"""Precomputed ``BatchPlan``, single-boundary normalization, and ``vmap`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from tad_mctc.exceptions import DeviceError, DtypeError, StructureError
from torch.utils import _pytree as pytree

from dxtb import OutputHandler, labels
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.result import ChargeResult, PotentialResult, Result
from dxtb._src.calculators.singlepoint import (
    Scalar,
    _singlepoint_core,
    singlepoint,
)
from dxtb._src.components.interactions.field.efield import LABEL_EFIELD
from dxtb._src.components.interactions.field.efieldgrad import LABEL_EFIELD_GRAD
from dxtb._src.constants import defaults
from dxtb._src.scf.iterator import get_refocc, reference_electron_count
from dxtb._src.timing import timer
from dxtb._src.typing import DD, Tensor
from dxtb._src.typing.exceptions import (
    SCFConvergenceError,
    SCFConvergenceWarning,
)
from dxtb._src.utils.tensors import normalize_device, unwrap_functorch_tensor
from dxtb._src.wavefunction.filling import spin_electron_violations

__all__ = [
    "BatchPlan",
    "LaneGroup",
    "build_batch_plan",
    "can_vmap_system",
    "evaluate_batch_plan",
    "evaluate_batch_singlepoint",
    "evaluate_lane_group",
    "evaluate_packed_systems",
    "evaluate_systems_independently",
    "group_lanes",
    "normalize_batch_inputs",
    "pack_lane_results",
    "pack_system_results",
    "pad_atom_axes",
    "write_packed_integrals",
]

_T = TypeVar("_T")
_SP_OPTS = frozenset(
    {
        "write_overlap",
        "write_dipole",
        "write_quadrupole",
        "write_hcore",
        "cuda_sync_in_scf",
    }
)
_sp_fixed = partial(_singlepoint_core, eager=False)
_sp_eager = partial(_singlepoint_core, eager=True)


def _src_id(err: BaseException, lid: int) -> None:
    try:
        setattr(err, "source_id", lid)
    except AttributeError:
        pass


def _vmap_comps(sys: System) -> bool:
    terms = (*sys.classical_terms, *sys.interaction_terms)
    return all(getattr(t.component, "vmap_compatible", True) for t in terms)


def _vmap_eligible_no_raise(sys: System) -> bool:
    c = sys.config.scf
    imp0 = (
        c.requires_iterations
        and c.differentiation.value == "implicit"
        and c.maxiter == 0
    )
    return (
        _vmap_comps(sys)
        and not ({"all", "scf"} & set(sys.config.exclude))
        and sys.integral_setup is not None
        and sys.h0_setup is not None
        and sys.config.ints.level >= labels.INTLEVEL_HCORE
        and sys.integral_setup.driver_type == labels.INTDRIVER_PYTORCH
        and c.maxiter >= 0
        and c.fermi.etemp >= 0.0
        and c.fermi.maxiter >= 0
        and not imp0
    )


def can_vmap_system(system: System) -> bool:
    """Validate ``system`` and return whether it can execute under ``vmap``."""
    if not isinstance(system, System) or system.numbers.ndim != 1:
        raise ValueError("can_vmap_system expects a 1D single-molecule System.")
    system._validate()
    c = system.config.scf
    if c.maxiter < 0:
        raise ValueError("The SCF solver requires maxiter >= 0.")
    if c.fermi.etemp < 0.0:
        raise ValueError("Electronic Temperature must be non-negative.")
    if c.fermi.maxiter < 0:
        raise ValueError("Fermi maxiter must be non-negative.")
    if {"all", "scf"} & set(system.config.exclude):
        return False
    if system.h0_setup is None:
        raise NotImplementedError("Core Hamiltonian setup is missing.")
    if system.integral_setup is None:
        raise NotImplementedError("Single-system integral setup is missing.")
    if system.config.ints.level < labels.INTLEVEL_HCORE:
        raise NotImplementedError(
            f"Core Hamiltonian missing (int_level='{system.config.ints.level}')."
        )
    if (
        c.requires_iterations
        and c.differentiation.value == "implicit"
        and c.maxiter == 0
    ):
        return False
    return (
        system.integral_setup.driver_type == labels.INTDRIVER_PYTORCH
        and _vmap_comps(system)
    )


@dataclass(frozen=True)
class LaneGroup:
    """Homogeneous 1D composition group inside a :class:`BatchPlan`."""

    system: System
    lane_indices: tuple[int, ...]
    index_tensor: Tensor
    nat: int
    use_vmap: bool

    @property
    def source_ids(self) -> tuple[int, ...]:
        return self.lane_indices

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> LaneGroup:
        sys = self.system.to(device=device, dtype=dtype)
        idx = self.index_tensor.to(device=sys.device)
        return (
            self
            if sys is self.system and idx is self.index_tensor
            else replace(self, system=sys, index_tensor=idx)
        )


@dataclass(frozen=True)
class BatchPlan:
    """Precomputed composition grouping for 1D or right-padded 2D structures."""

    numbers: Tensor
    is_batched: bool
    batch_mode: int
    groups: tuple[LaneGroup, ...]
    lane_systems: tuple[System, ...]
    nats: tuple[int, ...]
    max_nat: int
    max_nsh: int
    max_nao: int

    @property
    def batch_size(self) -> int:
        return len(self.nats)

    def _lanes(self, groups: tuple[LaneGroup, ...]) -> tuple[System, ...]:
        out: list[System | None] = [None] * len(self.nats)
        for g in groups:
            for li in g.lane_indices:
                out[li] = g.system
        return tuple(s for s in out if s is not None)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> BatchPlan:
        gs = tuple(g.to(device=device, dtype=dtype) for g in self.groups)
        nums = self.numbers.to(device=gs[0].system.device)
        if nums is self.numbers and all(
            ng is og for ng, og in zip(gs, self.groups)
        ):
            return self
        return replace(
            self, numbers=nums, groups=gs, lane_systems=self._lanes(gs)
        )

    def with_live_parameters(self, model: Model, dd: DD) -> BatchPlan:
        sdev = normalize_device(model.par.device)
        sdd: DD = {"device": sdev, "dtype": model.par.dtype}
        tdev = normalize_device(
            model.par.device if dd.get("device") is None else dd["device"]
        )
        tdt = model.par.dtype if dd.get("dtype") is None else dd["dtype"]
        gs = tuple(
            replace(
                g,
                system=_slice_model(model, g.lane_indices[0], g.nat)
                .setup(g.system.numbers.to(sdev), dd=sdd)
                .to(tdev, tdt),
            )
            for g in self.groups
        )
        return replace(self, groups=gs, lane_systems=self._lanes(gs))


def _slice_comp(comp: Any, lane: int, nat: int) -> Any:
    cn = getattr(comp, "numbers", None)
    return (
        comp.replace(numbers=cn[lane, :nat])
        if isinstance(cn, Tensor) and cn.ndim == 2
        else comp
    )


def _slice_model(model: Model, lane: int, nat: int) -> Model:
    if not any(
        isinstance(getattr(c, "numbers", None), Tensor) and c.numbers.ndim == 2
        for c in (*model.classical, *model.interaction)
    ):
        return model
    cs = tuple(_slice_comp(c, lane, nat) for c in model.classical)
    ins = tuple(_slice_comp(i, lane, nat) for i in model.interaction)
    return replace(model, classical=cs, interaction=ins)


def build_batch_plan(
    numbers: Tensor,
    model: Model,
    *,
    batch_mode: int | None = None,
    dd: DD | None = None,
) -> BatchPlan:
    """Validate ``numbers`` once and build a reusable :class:`BatchPlan`."""
    if not isinstance(numbers, Tensor):
        raise TypeError("Atomic numbers must be a torch.Tensor.")
    if numbers.ndim not in (1, 2) or numbers.numel() == 0:
        raise ValueError(
            f"Atomic numbers must be non-empty 1D or 2D, got {tuple(numbers.shape)}."
        )
    if (
        numbers.is_floating_point()
        or numbers.is_complex()
        or numbers.dtype is torch.bool
    ):
        raise TypeError("Atomic numbers must have an integer dtype.")

    rdev = None if dd is None else dd.get("device")
    rdt = None if dd is None else dd.get("dtype")
    dev = normalize_device(model.par.device if rdev is None else rdev)
    rdd: DD = {"device": dev, "dtype": model.par.dtype if rdt is None else rdt}
    if normalize_device(numbers.device) != dev:
        raise ValueError("All input tensors must be on the same device")

    if numbers.ndim == 1:
        if batch_mode not in (None, 0):
            raise ValueError(
                f"1D atomic numbers require batch_mode=0, got {batch_mode!r}."
            )
        sys = model.setup(numbers, dd=rdd)
        nat = int(numbers.shape[0])
        grp = LaneGroup(
            sys, (0,), torch.zeros(1, dtype=torch.int64, device=dev), nat, False
        )
        return BatchPlan(
            numbers.clone(),
            False,
            0,
            (grp,),
            (sys,),
            (nat,),
            nat,
            sys.ihelp.nsh,
            sys.ihelp.nao,
        )

    mode = 1 if batch_mode is None else batch_mode
    if mode not in (1, 2):
        raise ValueError(
            f"2D atomic numbers require batch_mode 1 or 2, got {batch_mode!r}."
        )
    if numbers.device.type == "meta":
        raise ValueError("Batched atomic numbers must be concrete tensors.")

    rows: list[list[int]] = numbers.detach().tolist()
    B, max_nat = len(rows), len(rows[0])
    c2d: list[list[list[int]]] = []
    for c in (*model.classical, *model.interaction):
        cn = getattr(c, "numbers", None)
        if isinstance(cn, Tensor) and cn.ndim == 2:
            if cn.shape[0] != B or cn.shape[1] < max_nat:
                raise ValueError(
                    "2D component numbers shape incompatible with batch numbers."
                )
            c2d.append(cn.detach().tolist())

    nats: list[int] = []
    buckets: dict[Any, list[int]] = {}
    for lane, row in enumerate(rows):
        if min(row) < 0:
            raise StructureError("Atomic number smaller than 0 found.")
        if max(row) > model.config.max_element:
            raise StructureError(
                f"Atomic number larger than {model.config.max_element} found."
            )
        ni = sum(1 for z in row if z > 0)
        if ni == 0:
            raise ValueError(
                f"Batch lane {lane} contains only padding (Z == 0)."
            )
        if any(z == 0 for z in row[:ni]):
            raise ValueError(
                f"Batch lane {lane} has interior Z == 0 padding; must be right-padded."
            )
        if mode == 2 and (ni != max_nat or row != rows[0]):
            raise ValueError(
                "Conformer batch_mode=2 requires identical unpadded compositions."
            )
        nats.append(ni)
        key = (tuple(row[:ni]), tuple(tuple(cr[lane][:ni]) for cr in c2d))
        buckets.setdefault(key, []).append(lane)

    gs: list[LaneGroup] = []
    by_lane: list[System | None] = [None] * B
    for m in buckets.values():
        rep, ng = m[0], nats[m[0]]
        sys = _slice_model(model, rep, ng).setup(numbers[rep, :ng], dd=rdd)
        it = torch.tensor(m, dtype=torch.int64, device=dev)
        gs.append(
            LaneGroup(
                sys,
                tuple(m),
                it,
                ng,
                _vmap_eligible_no_raise(sys) and len(m) > 1,
            )
        )
        for li in m:
            by_lane[li] = sys

    lsys = tuple(s for s in by_lane if s is not None)
    mnsh, mnao = max(g.system.ihelp.nsh for g in gs), max(
        g.system.ihelp.nao for g in gs
    )
    return BatchPlan(
        numbers.clone(),
        True,
        mode,
        tuple(gs),
        lsys,
        tuple(nats),
        max_nat,
        mnsh,
        mnao,
    )


def _check_dd(
    name: str,
    val: Tensor,
    dev: torch.device,
    dt: torch.dtype,
    *,
    allow_int: bool,
) -> None:
    if val.dtype is torch.bool or val.is_complex():
        raise TypeError(f"{name} must be a real numeric tensor.")
    if normalize_device(val.device) != normalize_device(dev):
        raise DeviceError(
            f"Device mismatch: expected '{dev}', got '{val.device}' for {name}."
        )
    if (val.is_floating_point() or not allow_int) and val.dtype != dt:
        raise DtypeError(
            f"Dtype mismatch: expected '{dt}', got '{val.dtype}' for {name}."
        )


def _norm_scalar(
    name: str, val: Any, B: int, bat: bool, dev: torch.device, dt: torch.dtype
) -> Tensor:
    if isinstance(val, (list, tuple, bool)) or not isinstance(
        val, (int, float, Tensor)
    ):
        raise TypeError(
            f"{name} must be a Tensor or Python number, not {type(val).__name__}."
        )
    if isinstance(val, (int, float)):
        return torch.full((B, 1), float(val), device=dev, dtype=dt)
    _check_dd(name, val, dev, dt, allow_int=True)
    t = val if val.dtype == dt else val.to(dtype=dt)
    if not bat:
        if t.ndim == 0 or t.shape == (1,):
            return t.reshape(1, 1)
        raise ValueError(
            f"{name} must be scalar or shape (1,), got {tuple(val.shape)}."
        )
    if t.ndim == 0 or t.shape in ((1,), (1, 1)):
        return t.reshape(1, 1).expand(B, 1)
    if t.shape in ((B,), (B, 1)):
        return t.reshape(B, 1)
    raise ValueError(
        f"Batched {name} shape {tuple(val.shape)} incompatible with length {B}."
    )


def _norm_field(
    name: str,
    val: Any,
    shp: tuple[int, ...],
    B: int,
    bat: bool,
    dev: torch.device,
    dt: torch.dtype,
) -> Tensor | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) or not isinstance(val, Tensor):
        raise TypeError(
            f"{name} must be a Tensor or None, not {type(val).__name__}."
        )
    _check_dd(name, val, dev, dt, allow_int=False)
    if not bat:
        if val.shape != shp:
            raise ValueError(
                f"{name} must have shape {shp}, got {tuple(val.shape)}."
            )
        return val.unsqueeze(0)
    if val.shape == shp:
        return val.unsqueeze(0).expand(B, *shp)
    if val.shape == (B, *shp):
        return val
    raise ValueError(
        f"{name} must have shape {shp} or {(B, *shp)}, got {tuple(val.shape)}."
    )


def _validate_group_electrons(
    grp: LaneGroup,
    cb: Tensor,
    sb: Tensor | None,
    *,
    check_capacity: bool = False,
) -> None:
    sys = grp.system
    if (
        {"all", "scf"} & set(sys.config.exclude)
        or sys.h0_setup is None
        or (sb is None and not check_capacity)
    ):
        return
    rc = unwrap_functorch_tensor(cb, allow_vmap=False)
    rs = None if sb is None else unwrap_functorch_tensor(sb, allow_vmap=False)
    if (
        rc is None
        or rc.device.type == "meta"
        or (sb is not None and rs is None)
    ):
        return
    with torch.no_grad():
        idx = grp.index_tensor
        nel = reference_electron_count(sys.h0_setup.refocc, sys.ihelp).reshape(
            ()
        ) - rc.index_select(0, idx).reshape(-1)
        cbad = (
            (nel > 2.0 * sys.ihelp.nao)
            if check_capacity
            else torch.zeros_like(nel, dtype=torch.bool)
        )
        if rs is not None:
            tm, par = spin_electron_violations(
                nel, rs.index_select(0, idx).reshape(-1).to(nel.dtype)
            )
            sbad = tm | par
        else:
            sbad = torch.zeros_like(cbad)
        bad = torch.stack((sbad, cbad), dim=-1).tolist()
    for lid, (se, ce) in zip(grp.lane_indices, bad):
        if se:
            assert rs is not None
            try:
                get_refocc(
                    sys.h0_setup.refocc,
                    rc[lid].reshape(1),
                    rs[lid].reshape(1),
                    sys.ihelp,
                    validate_spin=True,
                )
            except Exception as err:
                _src_id(err, lid)
                raise
        if ce:
            err = ValueError(
                "Number of electrons exceeds the number of orbitals."
            )
            _src_id(err, lid)
            raise err


def normalize_batch_inputs(
    plan: BatchPlan,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    check_capacity: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    """Validate and normalize ``positions`` and perturbations once at the boundary."""
    if not isinstance(positions, Tensor):
        raise TypeError("positions must be a torch.Tensor.")
    dev, dt = plan.groups[0].system.device, plan.groups[0].system.dtype
    _check_dd("positions", positions, dev, dt, allow_int=False)
    exp = (
        (plan.batch_size, plan.max_nat, 3)
        if plan.is_batched
        else (plan.max_nat, 3)
    )
    if positions.shape != exp:
        raise ValueError(
            f"positions shape {tuple(positions.shape)} != expected {exp}."
        )

    B, bat = plan.batch_size, plan.is_batched
    pb = positions if bat else positions.unsqueeze(0)
    cb = _norm_scalar("charge", chrg, B, bat, dev, dt)
    sb = None if spin is None else _norm_scalar("spin", spin, B, bat, dev, dt)
    fb = _norm_field("field", field, (3,), B, bat, dev, dt)
    fgb = _norm_field("field_grad", field_grad, (3, 3), B, bat, dev, dt)

    for g in plan.groups:
        lvl, lbls = g.system.config.ints.level, {
            t.label for t in g.system.interaction_terms
        }
        if fb is not None:
            if lvl < labels.INTLEVEL_DIPOLE:
                raise RuntimeError(
                    "An electric field requires dipole integrals."
                )
            if LABEL_EFIELD in lbls:
                raise ValueError(
                    f"Explicit field= conflicts with '{LABEL_EFIELD}'."
                )
        if fgb is not None:
            if lvl < labels.INTLEVEL_QUADRUPOLE:
                raise RuntimeError(
                    "An electric field gradient requires quadrupole integrals."
                )
            if LABEL_EFIELD_GRAD in lbls:
                raise ValueError(
                    f"Explicit field_grad= conflicts with '{LABEL_EFIELD_GRAD}'."
                )
        _validate_group_electrons(g, cb, sb, check_capacity=check_capacity)
    return pb, cb, sb, fb, fgb


def _select_lane(mapped: Result, k: int) -> Result:
    def take(leaf: Any) -> Any:
        return leaf[k] if isinstance(leaf, Tensor) else leaf

    return pytree.tree_map(take, mapped)


def _idx(t: Tensor | None, idx: Tensor | int) -> Tensor | None:
    return (
        None
        if t is None
        else (t.index_select(0, idx) if isinstance(idx, Tensor) else t[idx])
    )


def evaluate_lane_group(
    group: LaneGroup,
    kernel: Callable[..., _T],
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
) -> _T:
    """Evaluate ``kernel(system, pos, chrg, spin, field, field_grad)`` across ``group``."""
    it, n = group.index_tensor, len(group.lane_indices)
    gp, gc = pb.index_select(0, it)[:, : group.nat, :], cb.index_select(0, it)
    gs, gf, gfg = _idx(sb, it), _idx(fb, it), _idx(fgb, it)
    bound = partial(kernel, group.system)

    if group.use_vmap and n > 1:
        dims = (
            0,
            0,
            None if gs is None else 0,
            None if gf is None else 0,
            None if gfg is None else 0,
        )
        try:
            return torch.func.vmap(bound, in_dims=dims)(gp, gc, gs, gf, gfg)
        except Exception as exc:
            if getattr(exc, "source_id", None) is None:
                _src_id(
                    exc,
                    group.lane_indices[
                        min(max(int(getattr(exc, "_vmap_lane", 0)), 0), n - 1)
                    ],
                )
            raise

    outs: list[_T] = []
    for k, lid in enumerate(group.lane_indices):
        try:
            outs.append(
                bound(gp[k], gc[k], _idx(gs, k), _idx(gf, k), _idx(gfg, k))
            )
        except Exception as exc:
            if getattr(exc, "source_id", None) is None:
                _src_id(exc, lid)
            raise
    return torch.stack(outs) if isinstance(outs[0], Tensor) else pack_lane_results(outs)  # type: ignore[arg-type, return-value]


def pad_atom_axes(
    lanes: Sequence[Tensor], max_nat: int, atom_axes: tuple[int, ...] = ()
) -> Tensor:
    """Right-pad ``lanes`` along ``atom_axes`` to ``max_nat`` and stack along dim 0."""
    if not atom_axes:
        return torch.stack(list(lanes), dim=0)
    ndim = lanes[0].ndim
    axes = {ax if ax >= 0 else ndim + ax for ax in atom_axes}
    out = []
    for t in lanes:
        spec = [
            x
            for d in range(ndim - 1, -1, -1)
            for x in (0, (max_nat - t.shape[d]) if d in axes else 0)
        ]
        out.append(F.pad(t, spec) if any(spec) else t)
    return torch.stack(out, dim=0)


def _direct_1g(plan: BatchPlan) -> bool:
    g0 = plan.groups[0]
    return (
        len(plan.groups) == 1
        and g0.nat == plan.max_nat
        and g0.lane_indices == tuple(range(plan.batch_size))
    )


def evaluate_batch_plan(
    plan: BatchPlan,
    kernel: Callable[..., Tensor],
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
    *,
    atom_axes: tuple[int, ...] = (),
) -> Tensor:
    """Evaluate a tensor-returning ``kernel`` over ``plan`` and right-pad to ``max_nat``."""
    if not plan.is_batched:
        return kernel(
            plan.groups[0].system,
            pb[0],
            cb[0],
            _idx(sb, 0),
            _idx(fb, 0),
            _idx(fgb, 0),
        )
    args = (pb, cb, sb, fb, fgb)
    if _direct_1g(plan):
        return evaluate_lane_group(plan.groups[0], kernel, *args)
    by_lane: list[Tensor | None] = [None] * plan.batch_size
    for grp in plan.groups:
        grouped = evaluate_lane_group(grp, kernel, *args)
        for k, li in enumerate(grp.lane_indices):
            by_lane[li] = grouped[k]
    return pad_atom_axes(
        [t for t in by_lane if t is not None], plan.max_nat, atom_axes
    )


def _pad_to(
    items: Sequence[Tensor | None], tail: tuple[int, ...], like: Tensor
) -> Tensor | None:
    sample = next((t for t in items if t is not None), None)
    if sample is None:
        return None
    nt, lead = len(tail), sample.shape[: -len(tail)]
    out: list[Tensor] = []
    for t in items:
        if t is None:
            out.append(like.new_zeros((*lead, *tail)))
        else:
            spec = [
                x
                for cur, tgt in zip(reversed(t.shape[-nt:]), reversed(tail))
                for x in (0, tgt - cur)
            ]
            out.append(F.pad(t, spec) if any(spec) else t)
    return torch.stack(out, dim=0)


def _pack_box(
    cls: type, items: Sequence[Any], mao: int, mat: int, ref: Tensor
) -> Any:
    if not any(x is not None for x in items):
        return None
    m = _pad_to([None if x is None else x.mono for x in items], (mao,), ref)
    d = _pad_to([None if x is None else x.dipole for x in items], (mat, 3), ref)
    q = _pad_to(
        [None if x is None else x.quadrupole for x in items], (mat, 6), ref
    )
    return cls(mono=m, dipole=d, quadrupole=q)


def _ao_len(r: Result) -> int:
    return (
        int(r.charges.mono.shape[-1])
        if r.charges is not None
        else (int(r.overlap.shape[-1]) if r.overlap is not None else 0)
    )


def _mo_len(r: Result, mao: int) -> int:
    return (
        int(r.emo.shape[-1])
        if r.emo is not None
        else (
            int(r.coefficients.shape[-1]) if r.coefficients is not None else mao
        )
    )


def pack_lane_results(
    results: Sequence[Result], *, target_atoms: int | None = None
) -> Result:
    """Right-pad per-lane 1D :class:`Result` instances into a batched :class:`Result`."""
    if not results:
        raise ValueError("pack_lane_results requires at least one Result.")
    ref = results[0].energy
    mat = max(int(r.energy.shape[-1]) for r in results)
    if target_atoms is not None:
        if target_atoms < mat:
            raise ValueError(f"target_atoms ({target_atoms}) < {mat}.")
        mat = target_atoms
    mao = max(_ao_len(r) for r in results)
    mmo = max(_mo_len(r, mao) for r in results)

    skeys: list[tuple[str, int]] = []
    lslots: list[dict[tuple[str, int], Tensor]] = []
    for r in results:
        occ: dict[str, int] = {}
        sm: dict[tuple[str, int], Tensor] = {}
        for lbl, val in r.classical:
            k = (lbl, occ.get(lbl, 0))
            occ[lbl] = k[1] + 1
            sm[k] = val
            if k not in skeys:
                skeys.append(k)
        lslots.append(sm)
    cls_p = tuple(
        (k[0], _pad_to([sm.get(k) for sm in lslots], (mat,), ref))
        for k in skeys
    )

    tt = torch.tensor(True, device=ref.device, dtype=torch.bool)
    has_c = any(r.converged is not None for r in results)
    conv = (
        torch.stack(
            [
                tt if r.converged is None else r.converged.reshape(())
                for r in results
            ]
        )
        if has_c
        else None
    )
    sr = next((r.residual for r in results if r.residual is not None), None)
    z_r = None if sr is None else sr.new_zeros(sr.shape)
    resid = None if sr is None else torch.stack([z_r if r.residual is None else r.residual.reshape(sr.shape) for r in results])  # type: ignore[misc]

    tails = (
        ("energy", (mat,)),
        ("scf", (mat,)),
        ("fenergy", (mat,)),
        ("density", (mao, mao)),
        ("coefficients", (mao, mmo)),
        ("emo", (mmo,)),
        ("occupation", (mmo,)),
        ("hamiltonian", (mao, mao)),
        ("overlap", (mao, mao)),
        ("hcore", (mao, mao)),
        ("dipole_integrals", (mao, mao)),
        ("quadrupole_integrals", (mao, mao)),
    )
    pad = {
        n: _pad_to([getattr(r, n) for r in results], tl, ref) for n, tl in tails
    }
    iters = torch.stack([r.iterations.reshape(()) for r in results])
    ch = _pack_box(ChargeResult, [r.charges for r in results], mao, mat, ref)
    pt = _pack_box(
        PotentialResult, [r.potential for r in results], mao, mat, ref
    )
    return Result(classical=cls_p, iterations=iters, charges=ch, potential=pt, converged=conv, residual=resid, **pad)  # type: ignore[arg-type]


pack_system_results = pack_lane_results


def _enforce_mapped_convergence(
    conv: Tensor | None, sys: System, lanes: tuple[int, ...]
) -> None:
    cfg = sys.config.scf
    if conv is None or not cfg.requires_iterations or cfg.maxiter == 0:
        return
    raw = unwrap_functorch_tensor(conv, allow_vmap=False)
    if raw is None or raw.device.type == "meta":
        return
    for k, bad in enumerate((~raw).reshape(-1).tolist()):
        if not bad:
            continue
        lid = lanes[k]
        msg = f"SCF did not converge after {cfg.maxiter} iterations (mixer={cfg.mixer_name}, lane={lid})."
        if cfg.force_convergence:
            err = SCFConvergenceError(msg)
            _src_id(err, lid)
            raise err
        OutputHandler.warn(msg, SCFConvergenceWarning)


def write_packed_integrals(
    result: Result, system: System, kwargs: dict[str, Any]
) -> None:
    """Persist requested integral matrices using the ``write_*`` contract."""
    sfx = (
        "libcint"
        if system.config.ints.driver == labels.INTDRIVER_LIBCINT
        else "pytorch"
    )
    hmap = {
        labels.GFN0_XTB: "gfn0hamiltonian.pt",
        labels.GFN1_XTB: "gfn1hamiltonian.pt",
        labels.GFN2_XTB: "gfn2hamiltonian.pt",
    }
    hc_dflt = hmap.get(system.config.method, "hamiltonian.pt")
    for key, mat, dflt in (
        ("write_overlap", result.overlap, f"overlap{sfx}.pt"),
        ("write_dipole", result.dipole_integrals, f"dipole{sfx}.pt"),
        (
            "write_quadrupole",
            result.quadrupole_integrals,
            f"quadrupole{sfx}.pt",
        ),
        ("write_hcore", result.hcore, hc_dflt),
    ):
        path = kwargs.get(key, False)
        if path is not False and mat is not None:
            torch.save(mat, dflt if path in (None, True) else path)


def evaluate_batch_singlepoint(
    plan: BatchPlan,
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
    *,
    eager_status_policy: bool = True,
    kwargs: dict[str, Any] | None = None,
) -> Result:
    """Evaluate singlepoint over ``plan`` and return a 1D or right-padded ``Result``."""
    old = timer.cuda_sync
    if kwargs and "cuda_sync_in_scf" in kwargs:
        timer.cuda_sync = bool(kwargs["cuda_sync_in_scf"])
    try:
        g0 = plan.groups[0]
        if not plan.is_batched:
            fn = _sp_eager if eager_status_policy else _sp_fixed
            res = fn(
                g0.system, pb[0], cb[0], _idx(sb, 0), _idx(fb, 0), _idx(fgb, 0)
            )
        elif _direct_1g(plan):
            fixed = g0.use_vmap or not eager_status_policy
            res = evaluate_lane_group(
                g0, _sp_fixed if fixed else _sp_eager, pb, cb, sb, fb, fgb
            )
            if eager_status_policy and g0.use_vmap:
                _enforce_mapped_convergence(
                    res.converged, g0.system, g0.lane_indices
                )
        else:
            by_lane: list[Result | None] = [None] * plan.batch_size
            for grp in plan.groups:
                fixed = (
                    grp.use_vmap and len(grp.lane_indices) > 1
                ) or not eager_status_policy
                gr = evaluate_lane_group(
                    grp, _sp_fixed if fixed else _sp_eager, pb, cb, sb, fb, fgb
                )
                if eager_status_policy and fixed:
                    _enforce_mapped_convergence(
                        gr.converged, grp.system, grp.lane_indices
                    )
                for k, li in enumerate(grp.lane_indices):
                    by_lane[li] = _select_lane(gr, k)
            res = pack_lane_results(
                [r for r in by_lane if r is not None], target_atoms=plan.max_nat
            )
        if kwargs:
            write_packed_integrals(res, g0.system, kwargs)
        return res
    finally:
        timer.cuda_sync = old


def group_lanes(systems: Sequence[System]) -> tuple[LaneGroup, ...]:
    """Group a sequence of 1D ``System`` instances by object identity."""
    if not systems:
        raise ValueError("group_lanes requires at least one System.")
    buckets: dict[int, tuple[System, list[int]]] = {}
    for idx, sys in enumerate(systems):
        key = id(sys) if can_vmap_system(sys) else -idx - 1
        buckets.setdefault(key, (sys, []))[1].append(idx)
    out = []
    for s, m in buckets.values():
        it = torch.tensor(m, dtype=torch.int64, device=s.device)
        out.append(
            LaneGroup(
                s,
                tuple(m),
                it,
                int(s.numbers.shape[0]),
                len(m) > 1 and _vmap_eligible_no_raise(s),
            )
        )
    return tuple(out)


def evaluate_systems_independently(
    systems: Sequence[System],
    positions: Sequence[Tensor] | Tensor,
    charges: Scalar = defaults.CHRG,
    spins: Scalar | None = defaults.SPIN,
    *,
    source_ids: Sequence[int] | None = None,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> tuple[Result, ...]:
    """Evaluate 1D ``System``s one by one with eager convergence diagnostics."""
    n = len(systems)
    if n == 0:
        raise ValueError("Independent evaluation requires at least one System.")
    sids = tuple(range(n)) if source_ids is None else source_ids
    if len(sids) != n or len(set(sids)) != n:
        raise ValueError("Source identifiers must be unique and aligned.")
    for sys in {id(s): s for s in systems}.values():
        can_vmap_system(sys)

    dev, dt = systems[0].device, systems[0].dtype
    cb = _norm_scalar("charge", charges, n, True, dev, dt)
    sb = (
        None if spins is None else _norm_scalar("spin", spins, n, True, dev, dt)
    )
    fb, fgb = _norm_field("field", field, (3,), n, True, dev, dt), _norm_field(
        "field_grad", field_grad, (3, 3), n, True, dev, dt
    )

    out: list[Result] = []
    for i, sid in enumerate(sids):
        pi = (
            positions[i, : int(systems[i].numbers.shape[0])]
            if isinstance(positions, Tensor)
            else positions[i]
        )
        try:
            out.append(
                singlepoint(
                    systems[i],
                    pi,
                    cb[i],
                    _idx(sb, i),
                    _idx(fb, i),
                    _idx(fgb, i),
                )
            )
        except Exception as err:
            _src_id(err, sid)
            raise
    return tuple(out)


def evaluate_packed_systems(
    systems: Sequence[System],
    positions: Tensor | Sequence[Tensor],
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    *,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    target_atoms: int | None = None,
    eager_status_policy: bool = False,
    **kwargs: Any,
) -> Result:
    """Evaluate a sequence of 1D ``System``s via grouped ``vmap`` and right-pad."""
    unk = sorted(set(kwargs) - _SP_OPTS)
    if unk:
        raise TypeError(
            f"evaluate_packed_systems() got an unexpected keyword argument {unk[0]!r}"
        )
    n = len(systems)
    if n == 0:
        raise ValueError(
            "evaluate_packed_systems requires at least one System."
        )
    nats = tuple(int(s.numbers.shape[0]) for s in systems)
    mnat = max(nats)
    if target_atoms is not None:
        if target_atoms < mnat:
            raise ValueError(f"target_atoms ({target_atoms}) < {mnat}.")
        mnat = target_atoms

    dev, dt = systems[0].device, systems[0].dtype
    for s in systems:
        if normalize_device(s.device) != normalize_device(dev):
            raise DeviceError(
                f"Device mismatch across Systems: '{dev}' vs '{s.device}'."
            )
        if s.dtype != dt:
            raise DtypeError(
                f"Dtype mismatch across Systems: '{dt}' vs '{s.dtype}'."
            )

    if isinstance(positions, Tensor):
        _check_dd("positions", positions, dev, dt, allow_int=False)
        if (
            positions.ndim != 3
            or positions.shape[0] != n
            or positions.shape[2] != 3
            or positions.shape[1] < max(nats)
        ):
            raise ValueError(
                f"Batched positions shape {tuple(positions.shape)} invalid."
            )
        mnat = max(mnat, int(positions.shape[1]))
        ppad = pad_atom_axes([positions[i] for i in range(n)], mnat, (0,))
    else:
        if len(positions) != n:
            raise ValueError("Systems and positions must have equal length.")
        for i, (s, p) in enumerate(zip(systems, positions)):
            _check_dd("positions", p, s.device, s.dtype, allow_int=False)
            if p.shape != (nats[i], 3):
                raise ValueError(
                    f"positions[{i}] must have shape {(nats[i], 3)}."
                )
        ppad = pad_atom_axes(list(positions), mnat, (0,))

    for gs in {id(s): s for s in systems}.values():
        lvl = gs.config.ints.level
        if field is not None and lvl < labels.INTLEVEL_DIPOLE:
            raise RuntimeError("An electric field requires dipole integrals.")
        if field_grad is not None and lvl < labels.INTLEVEL_QUADRUPOLE:
            raise RuntimeError(
                "An electric field gradient requires quadrupole integrals."
            )

    groups = group_lanes(systems)
    npad = torch.stack(
        [F.pad(s.numbers, (0, mnat - nats[i])) for i, s in enumerate(systems)]
    )
    mnsh, mnao = max(g.system.ihelp.nsh for g in groups), max(
        g.system.ihelp.nao for g in groups
    )
    plan = BatchPlan(
        npad, True, 1, groups, tuple(systems), nats, mnat, mnsh, mnao
    )
    norm = normalize_batch_inputs(
        plan,
        ppad,
        chrg,
        spin,
        field,
        field_grad,
        check_capacity=eager_status_policy,
    )
    return evaluate_batch_singlepoint(
        plan, *norm, eager_status_policy=eager_status_policy, kwargs=kwargs
    )
