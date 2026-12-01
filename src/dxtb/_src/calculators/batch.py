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
"""Precomputed ``BatchPlan``, boundary input normalization, and ``vmap`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from tad_mctc.exceptions import DeviceError, DtypeError, StructureError
from torch.utils import _pytree as pytree

from dxtb import OutputHandler, labels
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.result import Charges, Potential, Result
from dxtb._src.calculators.singlepoint import Scalar, _singlepoint_core
from dxtb._src.components.interactions.field.efield import LABEL_EFIELD
from dxtb._src.components.interactions.field.efieldgrad import LABEL_EFIELD_GRAD
from dxtb._src.constants import defaults
from dxtb._src.scf.iterator import get_refocc, reference_electron_count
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
    "evaluate_batch_plan",
    "evaluate_batch_singlepoint",
    "normalize_batch_inputs",
    "pack_lane_results",
    "pad_atom_axes",
]

_T = TypeVar("_T")
_sp_fixed = partial(_singlepoint_core, eager=False)
_sp_eager = partial(_singlepoint_core, eager=True)


def _is_vmap_eligible(sys: System) -> bool:
    """Return whether ``sys`` can evaluate homogeneous lanes under ``vmap``."""
    c = sys.config.scf
    # Implicit SCF with maxiter == 0 raises immediately and is handled serially.
    imp0 = (
        c.requires_iterations
        and c.differentiation.value == "implicit"
        and c.maxiter == 0
    )
    terms = (*sys.classical_terms, *sys.interaction_terms)
    comps_ok = all(getattr(t.component, "vmap_compatible", True) for t in terms)
    return (
        comps_ok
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


@dataclass(frozen=True)
class LaneGroup:
    """Homogeneous 1D composition group inside a :class:`BatchPlan`."""

    system: System
    lane_indices: tuple[int, ...]
    index_tensor: Tensor
    use_vmap: bool

    @property
    def nat(self) -> int:
        return int(self.system.numbers.shape[0])

    @cached_property
    def ref_nel(self) -> Tensor:
        assert self.system.h0_setup is not None
        return reference_electron_count(
            self.system.h0_setup.refocc, self.system.ihelp
        ).reshape(())

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> LaneGroup:
        sys = self.system.to(device=device, dtype=dtype)
        idx = self.index_tensor.to(device=sys.device)
        if sys is self.system and idx is self.index_tensor:
            return self
        return replace(self, system=sys, index_tensor=idx)


@dataclass(frozen=True)
class BatchPlan:
    """Precomputed composition grouping for 1D or right-padded 2D structures."""

    numbers: Tensor
    batch_mode: int
    groups: tuple[LaneGroup, ...]
    nats: tuple[int, ...]

    @property
    def is_batched(self) -> bool:
        return self.batch_mode > 0

    @property
    def batch_size(self) -> int:
        return len(self.nats)

    @property
    def max_nat(self) -> int:
        return int(self.numbers.shape[-1])

    @cached_property
    def lane_systems(self) -> tuple[System, ...]:
        out: list[System | None] = [None] * len(self.nats)
        for g in self.groups:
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
        return BatchPlan(nums, self.batch_mode, gs, self.nats)

    def with_live_parameters(self, model: Model, dd: DD) -> BatchPlan:
        """Rebuild group setups when ``model`` parameters change or track grad."""
        # Build H0/CGTO setups at model.par's dtype first (e.g. float64) before
        # casting to a lower calculator precision such as float32.
        sdev = normalize_device(model.par.device)
        sdd: DD = {"device": sdev, "dtype": model.par.dtype}
        tdev = normalize_device(dd.get("device") or model.par.device)
        tdt = dd.get("dtype") or model.par.dtype
        gs = tuple(
            replace(g, system=model.setup(g.system.numbers.to(sdev), dd=sdd))
            for g in self.groups
        )
        plan = BatchPlan(self.numbers, self.batch_mode, gs, self.nats)
        if (
            tdev == sdev
            and tdt == model.par.dtype
            and normalize_device(self.numbers.device) == tdev
            and all(normalize_device(g.index_tensor.device) == tdev for g in gs)
        ):
            return plan
        return plan.to(device=tdev, dtype=tdt)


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

    if numbers.ndim == 1:
        sys = model.setup(numbers, batch_mode=batch_mode, dd=dd)
        idx = torch.zeros(1, dtype=torch.int64, device=sys.device)
        grp = LaneGroup(sys, (0,), idx, use_vmap=False)
        return BatchPlan(sys.numbers, 0, (grp,), (grp.nat,))

    if (
        numbers.is_floating_point()
        or numbers.is_complex()
        or numbers.dtype is torch.bool
    ):
        raise TypeError("Atomic numbers must have an integer dtype.")

    dd = dd or {}
    dev = normalize_device(dd.get("device") or model.par.device)
    rdd: DD = {"device": dev, "dtype": dd.get("dtype") or model.par.dtype}
    if normalize_device(numbers.device) != dev:
        raise ValueError("All input tensors must be on the same device")

    mode = 1 if batch_mode is None else batch_mode
    if mode not in (1, 2):
        raise ValueError(
            f"2D atomic numbers require batch_mode 1 or 2, got {batch_mode!r}."
        )
    if numbers.device.type == "meta":
        raise ValueError("Batched atomic numbers must be concrete tensors.")

    # Single bulk host transfer to partition right-padded rows by composition.
    rows: list[list[int]] = numbers.detach().tolist()
    max_nat = len(rows[0])
    nats: list[int] = []
    buckets: dict[tuple[int, ...], list[int]] = {}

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
        buckets.setdefault(tuple(row[:ni]), []).append(lane)

    groups: list[LaneGroup] = []
    for lanes in buckets.values():
        rep = lanes[0]
        sys = model.setup(numbers[rep, : nats[rep]], dd=rdd)
        idx = torch.tensor(lanes, dtype=torch.int64, device=dev)
        groups.append(
            LaneGroup(
                sys,
                tuple(lanes),
                idx,
                use_vmap=len(lanes) > 1 and _is_vmap_eligible(sys),
            )
        )

    return BatchPlan(numbers.clone(), mode, tuple(groups), tuple(nats))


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


def _mapped_nel(grp: LaneGroup, rc: Tensor) -> Tensor:
    return grp.ref_nel - rc.index_select(0, grp.index_tensor).reshape(-1)


def _validate_mapped_spin(grp: LaneGroup, cb: Tensor, sb: Tensor) -> None:
    """Validate spin/electron parity outside ``vmap`` (where host reads fail)."""
    rc = unwrap_functorch_tensor(cb, allow_vmap=False)
    rs = unwrap_functorch_tensor(sb, allow_vmap=False)
    if rc is None or rs is None or rc.device.type == "meta":
        return
    sys = grp.system
    assert sys.h0_setup is not None
    with torch.no_grad():
        nel = _mapped_nel(grp, rc)
        tm, par = spin_electron_violations(
            nel, rs.index_select(0, grp.index_tensor).reshape(-1).to(nel.dtype)
        )
        bad_mask = tm | par
        if not bool(bad_mask.any()):
            return
        bad = bad_mask.tolist()
    for lid, is_bad in zip(grp.lane_indices, bad):
        if is_bad:
            get_refocc(
                sys.h0_setup.refocc,
                rc[lid].reshape(1),
                rs[lid].reshape(1),
                sys.ihelp,
                validate_spin=True,
            )


def normalize_batch_inputs(
    plan: BatchPlan,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    """Validate and normalize ``positions`` and perturbations once at the boundary."""
    if not isinstance(positions, Tensor):
        raise TypeError("positions must be a torch.Tensor.")
    sys0 = plan.groups[0].system
    dev, dt = sys0.device, sys0.dtype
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

    # All groups in a BatchPlan share one Model, so integral level and
    # interaction labels are identical across groups.
    lvl = sys0.config.ints.level
    lbls = {t.label for t in sys0.interaction_terms}
    if fb is not None:
        if lvl < labels.INTLEVEL_DIPOLE:
            raise RuntimeError("An electric field requires dipole integrals.")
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

    if sb is not None:
        for grp in plan.groups:
            if grp.use_vmap:
                _validate_mapped_spin(grp, cb, sb)
    return pb, cb, sb, fb, fgb


def _idx(t: Tensor | None, idx: Tensor | int) -> Tensor | None:
    if t is None:
        return None
    return t.index_select(0, idx) if isinstance(idx, Tensor) else t[idx]


def _take_lane(mapped: Any, k: int) -> Any:
    if isinstance(mapped, Tensor):
        return mapped[k]

    def _slice(leaf: Any) -> Any:
        return leaf[k] if isinstance(leaf, Tensor) else leaf

    return pytree.tree_map(_slice, mapped)


def _vmap_group(
    grp: LaneGroup,
    kernel: Callable[..., _T],
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
    *,
    direct: bool = False,
) -> _T:
    """Evaluate ``kernel(system, ...)`` across ``grp`` under ``torch.func.vmap``."""
    if direct:
        gp, gc, gs, gf, gfg = pb, cb, sb, fb, fgb
    else:
        it = grp.index_tensor
        gp = pb.index_select(0, it)[:, : grp.nat, :]
        gc = cb.index_select(0, it)
        gs, gf, gfg = _idx(sb, it), _idx(fb, it), _idx(fgb, it)
    dims = (
        0,
        0,
        None if gs is None else 0,
        None if gf is None else 0,
        None if gfg is None else 0,
    )
    bound = partial(kernel, grp.system)
    return torch.func.vmap(bound, in_dims=dims)(gp, gc, gs, gf, gfg)


def _run_batch(
    plan: BatchPlan,
    mapped_fn: Callable[..., _T],
    serial_fn: Callable[..., _T],
    pack_fn: Callable[[list[_T], int], _T],
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
    *,
    on_mapped: Callable[[LaneGroup, _T], None] | None = None,
) -> _T:
    g0 = plan.groups[0]
    if not plan.is_batched:
        return serial_fn(
            g0.system, pb[0], cb[0], _idx(sb, 0), _idx(fb, 0), _idx(fgb, 0)
        )
    if len(plan.groups) == 1 and g0.use_vmap and g0.nat == plan.max_nat:
        out = _vmap_group(g0, mapped_fn, pb, cb, sb, fb, fgb, direct=True)
        if on_mapped is not None:
            on_mapped(g0, out)
        return out

    by_lane: list[_T | None] = [None] * plan.batch_size
    for grp in plan.groups:
        if grp.use_vmap:
            grouped = _vmap_group(grp, mapped_fn, pb, cb, sb, fb, fgb)
            if on_mapped is not None:
                on_mapped(grp, grouped)
            for k, li in enumerate(grp.lane_indices):
                by_lane[li] = _take_lane(grouped, k)
        else:
            nat = grp.nat
            for li in grp.lane_indices:
                by_lane[li] = serial_fn(
                    grp.system,
                    pb[li, :nat],
                    cb[li],
                    _idx(sb, li),
                    _idx(fb, li),
                    _idx(fgb, li),
                )
    return pack_fn([x for x in by_lane if x is not None], plan.max_nat)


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
    pack = partial(pad_atom_axes, atom_axes=atom_axes)
    return _run_batch(plan, kernel, kernel, pack, pb, cb, sb, fb, fgb)


def _pad_to(
    items: Sequence[Tensor | None], tail: tuple[int, ...]
) -> Tensor | None:
    if items[0] is None:
        return None
    if not tail:
        shp = items[0].shape
        return torch.stack([t.reshape(shp) for t in items])  # type: ignore[union-attr]
    nt = len(tail)
    out: list[Tensor] = []
    for t in items:
        assert t is not None
        spec = [
            x
            for cur, tgt in zip(reversed(t.shape[-nt:]), reversed(tail))
            for x in (0, tgt - cur)
        ]
        out.append(F.pad(t, spec) if any(spec) else t)
    return torch.stack(out, dim=0)


def _pack_multipole(cls: type, items: Sequence[Any], mao: int, mat: int) -> Any:
    if items[0] is None:
        return None
    return cls(
        mono=_pad_to([x.mono for x in items], (mao,)),
        dipole=_pad_to([x.dipole for x in items], (mat, 3)),
        quadrupole=_pad_to([x.quadrupole for x in items], (mat, 6)),
    )


def pack_lane_results(
    results: Sequence[Result], target_atoms: int | None = None
) -> Result:
    """Right-pad per-lane 1D :class:`Result` instances from one ``Model``."""
    if not results:
        raise ValueError("pack_lane_results requires at least one Result.")
    r0 = results[0]
    mat = max(int(r.energy.shape[-1]) for r in results)
    if target_atoms is not None:
        if target_atoms < mat:
            raise ValueError(f"target_atoms ({target_atoms}) < {mat}.")
        mat = target_atoms
    mao = max(
        (
            int(r.charges.mono.shape[-1])
            if r.charges is not None
            else (int(r.overlap.shape[-1]) if r.overlap is not None else 0)
        )
        for r in results
    )
    mmo = max(
        (
            int(r.emo.shape[-1])
            if r.emo is not None
            else (
                int(r.coefficients.shape[-1])
                if r.coefficients is not None
                else mao
            )
        )
        for r in results
    )

    cls_p = tuple(
        (lbl, _pad_to([r.classical[i][1] for r in results], (mat,)))
        for i, (lbl, _) in enumerate(r0.classical)
    )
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
        ("iterations", ()),
        ("converged", ()),
        ("residual", ()),
    )
    pad = {n: _pad_to([getattr(r, n) for r in results], tl) for n, tl in tails}
    ch = _pack_multipole(Charges, [r.charges for r in results], mao, mat)
    pt = _pack_multipole(Potential, [r.potential for r in results], mao, mat)
    return Result(classical=cls_p, charges=ch, potential=pt, **pad)  # type: ignore[arg-type]


def _check_mapped_capacity(grp: LaneGroup, cb: Tensor) -> None:
    """Ensure mapped singlepoint rejects excess electrons like eager serial SCF."""
    rc = unwrap_functorch_tensor(cb, allow_vmap=False)
    if rc is None or rc.device.type == "meta":
        return
    with torch.no_grad():
        if bool((_mapped_nel(grp, rc) > 2.0 * grp.system.ihelp.nao).any()):
            raise ValueError(
                "Number of electrons exceeds the number of orbitals."
            )


def _enforce_mapped_convergence(grp: LaneGroup, res: Result) -> None:
    cfg = grp.system.config.scf
    if res.converged is None or not cfg.requires_iterations or cfg.maxiter == 0:
        return
    raw = unwrap_functorch_tensor(res.converged, allow_vmap=False)
    if raw is None or raw.device.type == "meta" or bool(raw.all()):
        return
    for k, bad in enumerate((~raw).reshape(-1).tolist()):
        if not bad:
            continue
        lid = grp.lane_indices[k]
        msg = (
            f"SCF did not converge after {cfg.maxiter} iterations "
            f"(mixer={cfg.mixer_name}, lane={lid})."
        )
        if cfg.force_convergence:
            raise SCFConvergenceError(msg)
        OutputHandler.warn(msg, SCFConvergenceWarning)


def evaluate_batch_singlepoint(
    plan: BatchPlan,
    pb: Tensor,
    cb: Tensor,
    sb: Tensor | None,
    fb: Tensor | None,
    fgb: Tensor | None,
) -> Result:
    """Evaluate singlepoint over ``plan`` and return a 1D or right-padded ``Result``."""
    for grp in plan.groups:
        if grp.use_vmap:
            _check_mapped_capacity(grp, cb)
    return _run_batch(
        plan,
        _sp_fixed,
        _sp_eager,
        pack_lane_results,
        pb,
        cb,
        sb,
        fb,
        fgb,
        on_mapped=_enforce_mapped_convergence,
    )
