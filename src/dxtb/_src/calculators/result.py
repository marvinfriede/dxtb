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
"""Immutable values produced by a single-point calculation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

from torch.utils import _pytree

from dxtb import OutputHandler
from dxtb._src.integral.container import IntegralMatrices
from dxtb._src.typing import Any, Tensor

__all__ = ["ChargeResult", "Multipoles", "PotentialResult", "Result"]


@dataclass(frozen=True, eq=False)
class ChargeResult:
    """Immutable charge tensors returned by a calculation."""

    mono: Tensor
    dipole: Tensor | None = None
    quadrupole: Tensor | None = None


@dataclass(frozen=True, eq=False)
class PotentialResult:
    """Immutable potential tensors returned by a calculation."""

    mono: Tensor | None = None
    dipole: Tensor | None = None
    quadrupole: Tensor | None = None


@dataclass(frozen=True, eq=False)
class Multipoles:
    """Immutable dipole and quadrupole charge outputs."""

    dipole: Tensor | None = None
    quadrupole: Tensor | None = None


@dataclass(frozen=True, eq=False)
class Result:
    """Immutable outputs of one evaluation of a Structure or a Batch."""

    energy: Tensor
    scf: Tensor | None
    classical: tuple[tuple[str, Tensor], ...]
    fenergy: Tensor | None
    iterations: Tensor
    charges: ChargeResult | None = None
    density: Tensor | None = None
    coefficients: Tensor | None = None
    emo: Tensor | None = None
    occupation: Tensor | None = None
    potential: PotentialResult | None = None
    hamiltonian: Tensor | None = None
    overlap: Tensor | None = None
    hcore: Tensor | None = None
    dipole_integrals: Tensor | None = None
    quadrupole_integrals: Tensor | None = None
    converged: Tensor | None = None
    residual: Tensor | None = None

    @classmethod
    def snapshot(
        cls,
        *,
        energy: Tensor,
        scf: Tensor | None,
        classical: tuple[tuple[str, Tensor], ...],
        fenergy: Tensor | None,
        iterations: Tensor,
        charges: Any = None,
        potential: Any = None,
        **kwargs: Any,
    ) -> Result:
        """Construct an immutable ``Result`` from call-local evaluation outputs."""
        ch = (
            None
            if charges is None
            else ChargeResult(charges.mono, charges.dipole, charges.quad)
        )
        pt = (
            None
            if potential is None
            else PotentialResult(
                potential.mono, potential.dipole, potential.quad
            )
        )
        return cls(
            energy=energy,
            scf=scf,
            classical=tuple(classical),
            fenergy=fenergy,
            iterations=iterations,
            charges=ch,
            potential=pt,
            **kwargs,
        )

    @property
    def multipoles(self) -> Multipoles | None:
        """Expose charge multipoles without duplicating their tensors."""
        return (
            None
            if self.charges is None
            else Multipoles(self.charges.dipole, self.charges.quadrupole)
        )

    @property
    def cenergies(self) -> dict[str, Tensor]:
        """Materialize classical-energy pairs as a new dictionary."""
        return dict(self.classical)

    @property
    def integrals(self) -> IntegralMatrices | None:
        """Return the immutable integral matrices when evaluated."""
        if self.hcore is None or self.overlap is None:
            return None
        return IntegralMatrices(
            hcore=self.hcore,
            overlap=self.overlap,
            dipole=self.dipole_integrals,
            quadrupole=self.quadrupole_integrals,
        )

    def get_energies(self) -> dict[str, dict[str, object]]:
        """Return energy contributions formatted for user-facing output."""
        totals: dict[str, int] = {}
        for name, _ in self.classical:
            totals[name] = totals.get(name, 0) + 1
        counts: dict[str, int] = {}
        cls_map: dict[str, dict[str, float]] = {}
        for name, val in self.classical:
            occ = counts.get(name, 0) + 1
            counts[name] = occ
            disp = (
                name
                if totals[name] == 1 and name not in cls_map
                else f"{name} ({occ})"
            )
            while disp in cls_map:
                occ += 1
                disp = f"{name} ({occ})"
            cls_map[disp] = {"value": val.sum().item()}
        ctotal = sum(v.sum().item() for _, v in self.classical)
        scf_e = 0.0 if self.scf is None else self.scf.sum().item()
        free_e = 0.0 if self.fenergy is None else self.fenergy.sum().item()
        elec_sub = {
            "SCF": {"value": scf_e},
            "Free Energy (Fermi)": {"value": free_e},
        }
        return {
            "total": {"value": self.energy.sum().item()},
            "Classical": {"value": ctotal, "sub": cls_map},
            "Electronic": {"value": scf_e + free_e, "sub": elec_sub},
        }

    def print_energies(self, v: int = 4, precision: int = 14) -> None:
        """Print energy contributions in a table."""
        cols = ["Contribution", "Energy (Eh)"]
        OutputHandler.write_table(
            self.get_energies(),
            title="Energies",
            columns=cols,
            v=v,
            precision=precision,
        )


def _flatten_opt_dc(val: object) -> tuple[list[object], tuple[str, ...]]:
    names = tuple(f.name for f in fields(val) if getattr(val, f.name) is not None)  # type: ignore[arg-type]
    return [getattr(val, n) for n in names], names


def _flatten_opt_dc_keys(
    val: object,
) -> tuple[list[tuple[_pytree.KeyEntry, object]], tuple[str, ...]]:
    ch, names = _flatten_opt_dc(val)
    return [(_pytree.GetAttrKey(n), c) for n, c in zip(names, ch)], names


def _make_unflatten_opt_dc(
    cls: type,
) -> Callable[[object, tuple[str, ...]], object]:
    def unflatten(children: object, active_names: tuple[str, ...]) -> object:
        vals = {f.name: None for f in fields(cls)}
        vals.update(zip(active_names, children))  # type: ignore[arg-type]
        return cls(**vals)

    return unflatten


for _dc_type in (ChargeResult, PotentialResult, Multipoles):
    _pytree.register_pytree_node(
        _dc_type,
        _flatten_opt_dc,
        _make_unflatten_opt_dc(_dc_type),
        flatten_with_keys_fn=_flatten_opt_dc_keys,
    )


def _flatten_result(
    res: Result,
) -> tuple[list[object], tuple[tuple[str, ...], tuple[str, ...]]]:
    names: list[str] = []
    ch: list[object] = []
    lbls = tuple(lbl for lbl, _ in res.classical)
    for f in fields(Result):
        val = getattr(res, f.name)
        if val is not None:
            names.append(f.name)
            ch.append(
                tuple(e for _, e in res.classical)
                if f.name == "classical"
                else val
            )
    return ch, (tuple(names), lbls)


def _flatten_result_keys(
    res: Result,
) -> tuple[
    list[tuple[_pytree.KeyEntry, object]],
    tuple[tuple[str, ...], tuple[str, ...]],
]:
    ch, ctx = _flatten_result(res)
    return [(_pytree.GetAttrKey(n), c) for n, c in zip(ctx[0], ch)], ctx


def _unflatten_result(
    children: object, ctx: tuple[tuple[str, ...], tuple[str, ...]]
) -> Result:
    names, lbls = ctx
    vals: dict[str, object] = {f.name: None for f in fields(Result)}
    for n, c in zip(names, children):  # type: ignore[arg-type]
        vals[n] = tuple(zip(lbls, c)) if n == "classical" else c
    return Result(**vals)  # type: ignore[arg-type]


_pytree.register_pytree_node(
    Result,
    _flatten_result,
    _unflatten_result,
    flatten_with_keys_fn=_flatten_result_keys,
)
