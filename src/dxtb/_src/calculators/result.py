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

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from tad_mctc.tree import Node, child
from tad_mctc.typing import Tensor
from torch.utils import _pytree

from dxtb import OutputHandler
from dxtb._src.components.interactions import Charges, Potential
from dxtb._src.integral.container import IntegralMatrices

__all__ = ["Charges", "Multipoles", "Potential", "Result"]


class Multipoles(Node):
    """Immutable dipole and quadrupole charge outputs."""

    dipole: Tensor | None = child(default=None)
    quadrupole: Tensor | None = child(default=None)


@dataclass(frozen=True, eq=False)
class Result:
    """Immutable outputs of one evaluation of a Structure or a Batch."""

    energy: Tensor
    scf: Tensor | None
    classical: tuple[tuple[str, Tensor], ...]
    fenergy: Tensor | None
    iterations: Tensor
    charges: Charges | None = None
    density: Tensor | None = None
    coefficients: Tensor | None = None
    emo: Tensor | None = None
    occupation: Tensor | None = None
    potential: Potential | None = None
    hamiltonian: Tensor | None = None
    overlap: Tensor | None = None
    hcore: Tensor | None = None
    dipole_integrals: Tensor | None = None
    quadrupole_integrals: Tensor | None = None
    converged: Tensor | None = None
    residual: Tensor | None = None
    status: Tensor | None = None
    """SCF failure bitmask (int64, shape: ``()`` or ``(B,)``), see
    :class:`~dxtb._src.scf.status.SCFStatus`; ``None`` without an SCF."""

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
            else (
                charges
                if isinstance(charges, Charges)
                else Charges(
                    mono=charges.mono,
                    dipole=charges.dipole,
                    quadrupole=charges.quadrupole,
                )
            )
        )
        pt = (
            None
            if potential is None
            else (
                potential
                if isinstance(potential, Potential)
                else Potential(
                    mono=potential.mono,
                    dipole=potential.dipole,
                    quadrupole=potential.quadrupole,
                )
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
            else Multipoles(
                dipole=self.charges.dipole, quadrupole=self.charges.quadrupole
            )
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

    @classmethod
    def pack(
        cls, results: Sequence[Result], target_atoms: int | None = None
    ) -> Result:
        """Right-pad and stack per-structure 1D :class:`Result` instances."""
        if not results:
            raise ValueError("Result.pack requires at least one Result.")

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
            ("status", ()),
        )
        pad = {
            n: _pad_to([getattr(r, n) for r in results], tl) for n, tl in tails
        }
        ch = _pack_multipole(Charges, [r.charges for r in results], mao, mat)
        pt = _pack_multipole(
            Potential, [r.potential for r in results], mao, mat
        )
        return cls(classical=cls_p, charges=ch, potential=pt, **pad)  # type: ignore[arg-type]


def _pad_to(
    items: Sequence[Tensor | None], tail: tuple[int, ...]
) -> Tensor | None:
    if items[0] is None:
        return None

    if not tail:
        shp = items[0].shape
        return torch.stack([t.reshape(shp) for t in items])  # type: ignore[union-attr]

    nt = len(tail)
    out = []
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
