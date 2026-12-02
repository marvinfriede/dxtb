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
"""Thin 1D runner and 2D right-padded compatibility adapter for ``Calculator``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, TypeVar

import torch
import torch.nn.functional as F

from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.singlepoint import Scalar
from dxtb._src.constants import defaults
from dxtb._src.typing import DD, Tensor
from dxtb._src.utils.tensors import normalize_device

__all__ = [
    "BatchRunner",
    "PaddedBatch",
    "SingleSystem",
    "make_runner",
    "pad_atom_axes",
]

_T = TypeVar("_T")


def _setup_on(model: Model, numbers: Tensor, dd: DD) -> System:
    """Build a 1D ``System`` on ``model.par.device``, then move to ``dd['device']``."""
    par_dev = model.par.device
    raw_dev = dd.get("device")
    t_dev = par_dev if raw_dev is None else normalize_device(raw_dev)
    sdd: DD = {
        "device": par_dev,
        "dtype": dd.get("dtype") or model.par.dtype,
    }
    sys = model.setup(numbers.to(par_dev), dd=sdd)
    return sys if t_dev == par_dev else sys.to(device=t_dev)


def _map_unique(
    systems: tuple[System, ...], fn: Callable[[System], System]
) -> tuple[System, ...]:
    """Apply ``fn`` once per unique :class:`System` identity, preserving sharing."""
    seen: dict[int, System] = {}
    out: list[System] = []
    for s in systems:
        key = id(s)
        if key not in seen:
            seen[key] = fn(s)
        out.append(seen[key])
    return tuple(out)


def _batch_arg(
    name: str, val: Any, nb: int, shp: tuple[int, ...] | None = None
) -> tuple[Any, bool]:
    """Classify a batched perturbation as shared (``False``) or per-entry (``True``)."""
    if val is None or (
        shp is None
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
    ):
        return val, False
    if not isinstance(val, Tensor):
        kind = "Tensor or Python number" if shp is None else "Tensor or None"
        raise TypeError(f"{name} must be a {kind}, not {type(val).__name__}.")
    if shp is None:
        if val.ndim == 0 or val.shape in ((1,), (1, 1)):
            return val.reshape(1), False
        if val.shape in ((nb,), (nb, 1)):
            return val.reshape(nb, 1), True
        raise ValueError(
            f"Batched {name} shape {tuple(val.shape)} incompatible with length {nb}."
        )
    if val.shape == shp:
        return val, False
    if val.shape == (nb, *shp):
        return val, True
    raise ValueError(
        f"{name} must have shape {shp} or {(nb, *shp)}, got {tuple(val.shape)}."
    )


def pad_atom_axes(
    items: Sequence[Tensor], max_nat: int, atom_axes: tuple[int, ...] = ()
) -> Tensor:
    """Right-pad ``items`` along ``atom_axes`` to ``max_nat`` and stack along dim 0."""
    if not atom_axes:
        return torch.stack(list(items), dim=0)
    ndim = items[0].ndim
    axes = {ax if ax >= 0 else ndim + ax for ax in atom_axes}
    out = []
    for t in items:
        spec = [
            x
            for d in range(ndim - 1, -1, -1)
            for x in (0, (max_nat - t.shape[d]) if d in axes else 0)
        ]
        out.append(F.pad(t, spec) if any(spec) else t)
    return torch.stack(out, dim=0)


class BatchRunner(Protocol):
    """Strategy evaluating a 1D ``kernel(system, ...)`` for a ``Calculator``."""

    batch_mode: int

    @property
    def systems(self) -> tuple[System, ...]: ...

    def run(
        self,
        kernel: Callable[..., _T],
        positions: Tensor,
        chrg: Scalar = defaults.CHRG,
        spin: Scalar | None = defaults.SPIN,
        field: Tensor | None = None,
        field_grad: Tensor | None = None,
        *,
        pack: Callable[[list[_T], int], _T] | None = None,
        atom_axes: tuple[int, ...] = (),
    ) -> _T: ...

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> BatchRunner: ...

    def rebuild(self, model: Model, dd: DD) -> BatchRunner: ...


@dataclass(frozen=True)
class SingleSystem:
    """Runner for one 1D :class:`System` (``batch_mode == 0``)."""

    system: System
    batch_mode: int = 0

    @property
    def systems(self) -> tuple[System, ...]:
        return (self.system,)

    def run(
        self,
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
        _ = (pack, atom_axes)
        return kernel(self.system, positions, chrg, spin, field, field_grad)

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> SingleSystem:
        return SingleSystem(self.system.to(device=device, dtype=dtype))

    def rebuild(self, model: Model, dd: DD) -> SingleSystem:
        return SingleSystem(_setup_on(model, self.system.numbers, dd))


@dataclass(frozen=True)
class PaddedBatch:
    """Compatibility runner for 2D right-padded batches (``batch_mode`` 1 or 2)."""

    systems: tuple[System, ...]
    nb: int
    max_nat: int
    batch_mode: int = 1

    def run(
        self,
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
        if not isinstance(positions, Tensor):
            raise TypeError("positions must be a torch.Tensor.")
        nb = self.nb
        if positions.shape != (nb, self.max_nat, 3):
            raise ValueError(
                f"positions shape {tuple(positions.shape)} != expected "
                f"{(nb, self.max_nat, 3)}."
            )
        args = (
            _batch_arg("charge", chrg, nb),
            _batch_arg("spin", spin, nb),
            _batch_arg("field", field, nb, (3,)),
            _batch_arg("field_grad", field_grad, nb, (3, 3)),
        )
        sys_list = self.systems * nb if len(self.systems) == 1 else self.systems
        out = [
            kernel(
                s,
                positions[b, : int(s.numbers.shape[0])],
                *(v[b] if bat else v for v, bat in args),
            )
            for b, s in enumerate(sys_list)
        ]
        pack_fn = pack or partial(pad_atom_axes, atom_axes=atom_axes)
        return pack_fn(out, self.max_nat)

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> PaddedBatch:
        def move(s: System) -> System:
            return s.to(device=device, dtype=dtype)

        return PaddedBatch(
            _map_unique(self.systems, move),
            self.nb,
            self.max_nat,
            self.batch_mode,
        )

    def rebuild(self, model: Model, dd: DD) -> PaddedBatch:
        def setup(s: System) -> System:
            return _setup_on(model, s.numbers, dd)

        return PaddedBatch(
            _map_unique(self.systems, setup),
            self.nb,
            self.max_nat,
            self.batch_mode,
        )


def make_runner(
    numbers: Tensor,
    model: Model,
    *,
    batch_mode: int | None = None,
    dd: DD | None = None,
) -> tuple[Tensor, BatchRunner]:
    """Validate ``numbers`` and construct the matching :class:`BatchRunner`."""
    if not isinstance(numbers, Tensor):
        raise TypeError("Atomic numbers must be a torch.Tensor.")
    if numbers.ndim == 1:
        sys = model.setup(numbers, batch_mode=batch_mode, dd=dd)
        return sys.numbers, SingleSystem(sys)
    if numbers.ndim != 2 or numbers.numel() == 0:
        raise ValueError(
            f"Atomic numbers must be non-empty 1D or 2D, got {tuple(numbers.shape)}."
        )
    mode = 1 if batch_mode is None else batch_mode
    if mode not in (1, 2):
        raise ValueError(
            f"2D atomic numbers require batch_mode 1 or 2, got {batch_mode!r}."
        )
    if numbers.device.type == "meta":
        raise ValueError("Batched atomic numbers must be concrete tensors.")

    rows: list[list[int]] = numbers.detach().tolist()
    max_nat = len(rows[0])
    nats: list[int] = []
    for idx, row in enumerate(rows):
        ni = sum(1 for z in row if z != 0)
        if ni == 0:
            raise ValueError(
                f"Batch entry {idx} contains only padding (Z == 0)."
            )
        if 0 in row[:ni]:
            raise ValueError(
                f"Batch entry {idx} has interior Z == 0 padding; must be right-padded."
            )
        if mode == 2 and (ni != max_nat or row != rows[0]):
            raise ValueError(
                "Conformer batch_mode=2 requires identical unpadded compositions."
            )
        nats.append(ni)

    if mode == 2:
        sys = model.setup(numbers[0], dd=dd)
        return numbers.clone(), PaddedBatch((sys,), len(nats), max_nat, 2)
    cache: dict[tuple[int, ...], System] = {}
    systems: list[System] = []
    for b, ni in enumerate(nats):
        key = tuple(rows[b][:ni])
        if key not in cache:
            cache[key] = model.setup(numbers[b, :ni], dd=dd)
        systems.append(cache[key])
    return numbers.clone(), PaddedBatch(tuple(systems), len(nats), max_nat, 1)
