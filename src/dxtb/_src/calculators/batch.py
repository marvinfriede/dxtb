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
"""Precomputed ``BatchPlan`` and unified 1D / conformer / padded-batch dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from tad_mctc.exceptions import DeviceError, StructureError
from torch.utils import _pytree as pytree

from dxtb import labels
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.result import Charges, Potential, Result
from dxtb._src.calculators.singlepoint import Scalar
from dxtb._src.constants import defaults
from dxtb._src.typing import DD, Tensor
from dxtb._src.utils.tensors import normalize_device

__all__ = [
    "BatchPlan",
    "LaneGroup",
    "build_batch_plan",
    "evaluate_batch",
    "pack_lane_results",
    "pad_atom_axes",
]

_T = TypeVar("_T")


def _is_vmap_eligible(sys: System) -> bool:
    """Return whether ``sys`` can evaluate homogeneous lanes under ``vmap``."""
    # Invalid SCF settings need no check here: `scf.solve` raises the same
    # error under `vmap` as in serial evaluation.
    terms = (*sys.classical_terms, *sys.interaction_terms)
    comps_ok = all(getattr(t.component, "vmap_compatible", True) for t in terms)
    return (
        comps_ok
        and not ({"all", "scf"} & set(sys.config.exclude))
        and sys.integral_setup is not None
        and sys.h0_setup is not None
        and sys.config.ints.level >= labels.INTLEVEL_HCORE
        and sys.integral_setup.driver_type == labels.INTDRIVER_PYTORCH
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
        """Convert all group systems and index tensors to ``device`` / ``dtype``."""
        dev = None if device is None else normalize_device(device)
        gs = tuple(
            replace(
                g,
                system=g.system.to(device=dev, dtype=dtype),
                index_tensor=(
                    g.index_tensor if dev is None else g.index_tensor.to(dev)
                ),
            )
            for g in self.groups
        )
        nums = self.numbers if dev is None else self.numbers.to(dev)
        return BatchPlan(nums, self.batch_mode, gs, self.nats)

    def rebuild(self, model: Model, dd: DD) -> BatchPlan:
        """Set up all groups again from ``model`` on ``dd``."""
        par_dev = model.par.device
        raw_dev = dd.get("device")
        t_dev = par_dev if raw_dev is None else normalize_device(raw_dev)
        sdd: DD = {
            "device": par_dev,
            "dtype": dd.get("dtype") or model.par.dtype,
        }
        gs = tuple(
            replace(
                g,
                system=model.setup(g.system.numbers.to(par_dev), dd=sdd),
                index_tensor=g.index_tensor.to(t_dev),
            )
            for g in self.groups
        )
        plan = BatchPlan(self.numbers.to(t_dev), self.batch_mode, gs, self.nats)
        return plan if t_dev == par_dev else plan.to(device=t_dev)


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
    raw_dev = dd.get("device")
    dev = model.par.device if raw_dev is None else normalize_device(raw_dev)
    rdd: DD = {"device": dev, "dtype": dd.get("dtype") or model.par.dtype}
    if numbers.device != dev:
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


def _batch_arg(
    name: str,
    val: Any,
    B: int,
    dev: torch.device,
    shp: tuple[int, ...] | None = None,
) -> tuple[Any, bool]:
    """Classify one batched perturbation as shared (``False``) or per-lane (``True``)."""
    if val is None:
        return None, False
    if shp is None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return val, False
        if not isinstance(val, Tensor):
            raise TypeError(
                f"{name} must be a Tensor or Python number, not {type(val).__name__}."
            )
        if val.device != dev:
            raise DeviceError(
                f"Device mismatch: expected '{dev}', got '{val.device}' for {name}."
            )
        if val.ndim == 0 or val.shape in ((1,), (1, 1)):
            return val.reshape(1), False
        if val.shape in ((B,), (B, 1)):
            return val.reshape(B, 1), True
        raise ValueError(
            f"Batched {name} shape {tuple(val.shape)} incompatible with length {B}."
        )
    if not isinstance(val, Tensor):
        raise TypeError(
            f"{name} must be a Tensor or None, not {type(val).__name__}."
        )
    if val.device != dev:
        raise DeviceError(
            f"Device mismatch: expected '{dev}', got '{val.device}' for {name}."
        )
    if val.shape == shp:
        return val, False
    if val.shape == (B, *shp):
        return val, True
    raise ValueError(
        f"{name} must have shape {shp} or {(B, *shp)}, got {tuple(val.shape)}."
    )


def _take_lane(mapped: Any, k: int) -> Any:
    if isinstance(mapped, Tensor):
        return mapped[k]

    def _slice(leaf: Any) -> Any:
        return leaf[k] if isinstance(leaf, Tensor) else leaf

    return pytree.tree_map(_slice, mapped)


def _vmap_group(
    grp: LaneGroup,
    kernel: Callable[..., _T],
    pos: Tensor,
    args: tuple[tuple[Any, bool], ...],
    *,
    direct: bool = False,
) -> _T:
    """Evaluate ``kernel(system, ...)`` across ``grp`` under ``torch.func.vmap``."""
    if direct:
        gp = pos
        gargs = tuple(v for v, _ in args)
    else:
        it = grp.index_tensor
        gp = pos.index_select(0, it)[:, : grp.nat, :]
        gargs = tuple(v.index_select(0, it) if bat else v for v, bat in args)
    dims = (0, *(0 if bat else None for _, bat in args))
    return torch.func.vmap(partial(kernel, grp.system), in_dims=dims)(
        gp, *gargs
    )


def evaluate_batch(
    plan: BatchPlan,
    kernel: Callable[..., _T],
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    pack: Callable[[list[_T], int], _T] | None = None,
    atom_axes: tuple[int, ...] = (),
) -> _T:
    """Evaluate ``kernel(system, ...)`` over 1D, homogeneous, or padded 2D batches."""
    g0 = plan.groups[0]
    if not plan.is_batched:
        return kernel(g0.system, positions, chrg, spin, field, field_grad)

    B, dev = plan.batch_size, g0.system.device
    if not isinstance(positions, Tensor):
        raise TypeError("positions must be a torch.Tensor.")
    if positions.device != dev:
        raise DeviceError(
            f"Device mismatch: expected '{dev}', got '{positions.device}' for positions."
        )
    if positions.shape != (B, plan.max_nat, 3):
        raise ValueError(
            f"positions shape {tuple(positions.shape)} != expected {(B, plan.max_nat, 3)}."
        )
    args = (
        _batch_arg("charge", chrg, B, dev),
        _batch_arg("spin", spin, B, dev),
        _batch_arg("field", field, B, dev, (3,)),
        _batch_arg("field_grad", field_grad, B, dev, (3, 3)),
    )

    if len(plan.groups) == 1 and g0.use_vmap and g0.nat == plan.max_nat:
        return _vmap_group(g0, kernel, positions, args, direct=True)

    by_lane: list[_T | None] = [None] * B
    for grp in plan.groups:
        if grp.use_vmap:
            grouped = _vmap_group(grp, kernel, positions, args)
            for k, li in enumerate(grp.lane_indices):
                by_lane[li] = _take_lane(grouped, k)
        else:
            nat = grp.nat
            for li in grp.lane_indices:
                largs = tuple(v[li] if bat else v for v, bat in args)
                by_lane[li] = kernel(grp.system, positions[li, :nat], *largs)

    pack_fn = (
        pack
        if pack is not None
        else partial(pad_atom_axes, atom_axes=atom_axes)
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
