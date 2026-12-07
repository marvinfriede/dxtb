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
Derivative status matrix (T0.3).

One test per cell (quantity, path, method, driver, SCF mode, input). Cells
that do not pass today are ``xfail(strict=True)`` with the recorded outcome
(``status/matrix.json``), so every change of status shows up in CI. Order 3,
batched inputs and the non-default SCF modes at order 2 are ``slow``.
Regenerate the status with ``python -m test.test_baseline.status matrix``.
"""

from __future__ import annotations

import json

import pytest

from dxtb._src.integral.driver.libcint.available import has_libcint

from .matrix import CELLS, Cell, run_cell
from .status import STATUS_DIR, run_isolated

_STATUS_FILE = STATUS_DIR / "matrix.json"
STATUS: dict[str, dict] = (
    json.loads(_STATUS_FILE.read_text()) if _STATUS_FILE.exists() else {}
)

# test/test_baseline/status/matrix.json is retained as an immutable historical
# snapshot of the initial Track-0 derivative baseline. All cells whose status
# improved to "pass" in subsequent work packages are consolidated into the
# single validated override set below:
# - Pure-PyTorch tad_dftd forward-mode AD (JVP) for GFN1-xTB (D3) and GFN2-xTB
#   (D4SC) dispersion parameter derivatives (dE_dparam, dforces_dparam).
# - Transform-compatible SCF/integral pipeline supporting single-system
#   forward-mode JVP (forces, dipole_deriv, hessian), functorch implicit
#   differentiation (dipole, forces), and reverse-mode parameter-force
#   mixed derivatives (dforces_dparam-autograd).
# - Forward-mode JVP through the implicit SCF for all single-system cells.
_VALIDATED_PASSING_CELLS: frozenset[str] = frozenset(
    {
        # Dispersion parameter forward-mode JVP cells (9)
        "dE_dparam-forward-gfn1-libcint-full-single",
        "dE_dparam-forward-gfn1-libcint-implicit-single",
        "dE_dparam-forward-gfn1-pytorch-implicit-single",
        "dE_dparam-forward-gfn2-libcint-full-single",
        "dE_dparam-forward-gfn2-libcint-implicit-single",
        "dE_dparam-forward-gfn2-pytorch-implicit-single",
        "dforces_dparam-forward-gfn1-libcint-full-single",
        "dforces_dparam-forward-gfn2-libcint-full-single",
        "dforces_dparam-forward-gfn2-pytorch-full-single",
        # Post-Track-0 SCF/integral transform cells (21)
        "dforces_dparam-autograd-gfn1-libcint-full-single",
        "dforces_dparam-autograd-gfn1-libcint-implicit-single",
        "dforces_dparam-autograd-gfn2-libcint-full-single",
        "dforces_dparam-autograd-gfn2-libcint-implicit-single",
        "dipole-functorch-gfn1-libcint-implicit-single",
        "dipole-functorch-gfn1-pytorch-implicit-single",
        "dipole-functorch-gfn2-libcint-implicit-single",
        "dipole-functorch-gfn2-pytorch-implicit-single",
        "dipole_deriv-forward-gfn1-libcint-full-single",
        "dipole_deriv-forward-gfn1-pytorch-full-single",
        "dipole_deriv-forward-gfn2-libcint-full-single",
        "forces-forward-gfn1-libcint-full-single",
        "forces-forward-gfn1-pytorch-full-single",
        "forces-forward-gfn2-libcint-full-single",
        "forces-functorch-gfn1-libcint-implicit-single",
        "forces-functorch-gfn1-pytorch-implicit-single",
        "forces-functorch-gfn2-libcint-implicit-single",
        "forces-functorch-gfn2-pytorch-implicit-single",
        "hessian-forward-gfn1-libcint-full-single",
        "hessian-forward-gfn1-pytorch-full-single",
        "hessian-forward-gfn2-libcint-full-single",
        # Forward-mode JVP through the implicit SCF (36)
        "dforces_dparam-forward-gfn1-libcint-implicit-single",
        "dforces_dparam-forward-gfn1-pytorch-implicit-single",
        "dforces_dparam-forward-gfn2-libcint-implicit-single",
        "dforces_dparam-forward-gfn2-pytorch-implicit-single",
        "dipole-forward-gfn1-libcint-implicit-single",
        "dipole-forward-gfn1-pytorch-implicit-single",
        "dipole-forward-gfn2-libcint-implicit-single",
        "dipole-forward-gfn2-pytorch-implicit-single",
        "dipole_deriv-forward-gfn1-libcint-implicit-single",
        "dipole_deriv-forward-gfn1-pytorch-implicit-single",
        "dipole_deriv-forward-gfn2-libcint-implicit-single",
        "dipole_deriv-forward-gfn2-pytorch-implicit-single",
        "forces-forward-gfn1-libcint-implicit-single",
        "forces-forward-gfn1-pytorch-implicit-single",
        "forces-forward-gfn2-libcint-implicit-single",
        "forces-forward-gfn2-pytorch-implicit-single",
        "hessian-forward-gfn1-libcint-implicit-single",
        "hessian-forward-gfn1-pytorch-implicit-single",
        "hessian-forward-gfn2-libcint-implicit-single",
        "hessian-forward-gfn2-pytorch-implicit-single",
        "hyperpolarizability-forward-gfn1-libcint-implicit-single",
        "hyperpolarizability-forward-gfn1-pytorch-implicit-single",
        "hyperpolarizability-forward-gfn2-libcint-implicit-single",
        "hyperpolarizability-forward-gfn2-pytorch-implicit-single",
        "pol_deriv-forward-gfn1-libcint-implicit-single",
        "pol_deriv-forward-gfn1-pytorch-implicit-single",
        "pol_deriv-forward-gfn2-libcint-implicit-single",
        "pol_deriv-forward-gfn2-pytorch-implicit-single",
        "polarizability-forward-gfn1-libcint-implicit-single",
        "polarizability-forward-gfn1-pytorch-implicit-single",
        "polarizability-forward-gfn2-libcint-implicit-single",
        "polarizability-forward-gfn2-pytorch-implicit-single",
        "third_order-forward-gfn1-libcint-implicit-single",
        "third_order-forward-gfn1-pytorch-implicit-single",
        "third_order-forward-gfn2-libcint-implicit-single",
        "third_order-forward-gfn2-pytorch-implicit-single",
    }
)


def _expected_status(cell: Cell) -> str | None:
    if cell.id in _VALIDATED_PASSING_CELLS:
        return "pass"

    recorded = STATUS.get(cell.id)
    return None if recorded is None else recorded["status"]


def _is_slow(cell: Cell) -> bool:
    if cell.order >= 3 or cell.input != "single":
        return True

    if cell.order == 2 and (cell.scf != "full" or cell.path == "numerical"):
        return True

    if cell.path == "numerical" and cell.scf == "implicit":
        return True

    if cell.path == "forward" and cell.quantity in (
        "dE_dparam",
        "dforces_dparam",
    ):
        return True

    return STATUS.get(cell.id, {}).get("seconds", 0.0) > 30.0


def _is_libcint_duplicate(cell: Cell) -> bool:
    """
    The libcint cells repeat the PyTorch-driver cells; the two drivers are
    compared directly on the integrals. They run nightly, except the cells
    with a recorded failure, which stay visible in the routine suite.
    """
    return cell.driver == "libcint" and _expected_status(cell) == "pass"


def _param(cell: Cell):
    marks = [pytest.mark.scf]
    if _is_slow(cell) or _is_libcint_duplicate(cell):
        marks.append(pytest.mark.slow)

    if cell.input != "single":
        marks.append(pytest.mark.batch_mode)

    if cell.quantity in ("dipole", "polarizability", "dipole_deriv"):
        marks.append(pytest.mark.efield)

    if cell.quantity in ("hyperpolarizability", "pol_deriv"):
        marks.append(pytest.mark.efield)

    if cell.driver == "libcint":
        marks.append(
            pytest.mark.skipif(not has_libcint, reason="libcint not available")
        )

    expected = _expected_status(cell)
    recorded = STATUS.get(cell.id)
    if expected is None or recorded is None:
        marks.append(pytest.mark.skip(reason="no recorded status"))
    elif expected != "pass":
        reason = f"{recorded['status']}: {recorded['message'] or ''}".strip()
        if recorded.get("max_abs") is not None:
            reason += f" (max_abs={recorded['max_abs']:.2e})"

        marks.append(pytest.mark.xfail(strict=True, reason=reason))

    return pytest.param(cell, marks=marks, id=cell.id)


@pytest.mark.parametrize("cell", [_param(c) for c in CELLS])
def test_cell(cell: Cell) -> None:
    if (_expected_status(cell) or "pass") != "pass":
        # may crash or exhaust memory: run with limits in a fresh process
        res = run_isolated("matrix", cell.id)
        assert res["status"] == "pass", res["message"]
        return

    result = run_cell(cell)
    assert result.status == "pass", (
        f"{cell.id}: {result.status} {result.message} "
        f"(max_abs={result.max_abs}, max_rel={result.max_rel})"
    )
