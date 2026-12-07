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
"""Tests for pure integral matrix transforms."""

from __future__ import annotations

import pytest
import torch
from torch.func import jvp, vmap

from dxtb import GFN1_XTB, IndexHelper
from dxtb._src.constants import labels
from dxtb._src.integral.driver.pytorch import (
    build_dipole,
    build_overlap,
    build_quadrupole,
    evaluate_moments,
)
from dxtb._src.integral.driver.pytorch.multipole import _AXIS_A, _AXIS_B
from dxtb._src.integral.driver.pytorch.setup import PytorchIntegralSetup
from dxtb._src.integral.evaluation import _make_quadrupole_traceless

from ..conftest import DEVICE
from ..utils import make_basis, pytorch_setup
from .samples import samples

_LOWER_TRIANGLE = [0, 3, 4, 6, 7, 8]  # xx, yx, yy, zx, zy, zz of the 9 raw


def test_pure_quadrupole_traceless_without_mutation() -> None:
    """Traceless quadrupole conversion is pure and does not mutate its input."""
    dd = {"device": DEVICE, "dtype": torch.double}
    raw6 = torch.randn(6, 3, 3, **dd)
    original = raw6.clone()

    traceless = _make_quadrupole_traceless(raw6)

    assert torch.equal(raw6, original)
    trace = traceless[0] + traceless[2] + traceless[5]
    torch.testing.assert_close(
        trace, torch.zeros_like(trace), atol=1e-13, rtol=0.0
    )


def _setup_and_inputs() -> (
    tuple[PytorchIntegralSetup, torch.Tensor, torch.Tensor, IndexHelper]
):
    """Create a reusable small PyTorch integral setup and geometry."""
    dd = {"device": DEVICE, "dtype": torch.double}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    basis = make_basis(torch.unique(numbers), GFN1_XTB, ihelp, **dd)
    return pytorch_setup(basis), numbers, positions, ihelp


def _evaluate_traceless_moments(
    setup: PytorchIntegralSetup,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate overlap, ket-centered dipole, and traceless quadrupole."""
    overlap, dipole, quadrupole = evaluate_moments(
        setup, positions, labels.INTLEVEL_QUADRUPOLE
    )
    assert dipole is not None and quadrupole is not None
    return overlap, dipole, _make_quadrupole_traceless(quadrupole)


def test_ket_centered_moments_match_shifted_origin_moments() -> None:
    """Direct ket-centered moments match origin-centered moments shifted analytically."""
    setup, _, positions, ihelp = _setup_and_inputs()

    overlap = build_overlap(setup, positions)
    dipole_0 = build_dipole(setup, positions)
    quad_0 = build_quadrupole(setup, positions)[_LOWER_TRIANGLE]

    ket_pos = ihelp.spread_atom_to_orbital(positions, dim=-2, extra=True)
    ref_dipole = dipole_0 - ket_pos.transpose(-1, -2).unsqueeze(
        -2
    ) * overlap.unsqueeze(-3)
    r_a = ket_pos[..., _AXIS_A].transpose(-1, -2).unsqueeze(-2)
    r_b = ket_pos[..., _AXIS_B].transpose(-1, -2).unsqueeze(-2)
    ref_quad = (
        quad_0
        - r_b * dipole_0[..., _AXIS_A, :, :]
        - r_a * dipole_0[..., _AXIS_B, :, :]
        + (r_a * r_b) * overlap.unsqueeze(-3)
    )

    ovlp_ket, dip_ket, quad_ket = evaluate_moments(
        setup, positions, labels.INTLEVEL_QUADRUPOLE
    )
    assert dip_ket is not None and quad_ket is not None
    torch.testing.assert_close(ovlp_ket, overlap, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(dip_ket, ref_dipole, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(quad_ket, ref_quad, atol=1e-12, rtol=1e-12)


def test_pure_transform_pipeline_is_call_local_and_differentiable() -> None:
    """Geometry order and prior backward calls do not affect transforms."""
    setup, _, positions, _ = _setup_and_inputs()
    first_positions = positions.clone().requires_grad_(True)
    first = _evaluate_traceless_moments(setup, first_positions)
    first_grad = torch.autograd.grad(
        sum(value.square().sum() for value in first), first_positions
    )[0]

    changed = positions.clone()
    changed[1, 0] += 0.17
    second = _evaluate_traceless_moments(setup, changed)
    repeated = _evaluate_traceless_moments(setup, positions.clone())
    cloned_leaf = positions.clone().requires_grad_(True)
    cloned = _evaluate_traceless_moments(setup, cloned_leaf)
    cloned_grad = torch.autograd.grad(
        sum(value.square().sum() for value in cloned), cloned_leaf
    )[0]

    assert torch.isfinite(first_grad).all()
    assert torch.allclose(first_grad, cloned_grad, atol=1e-11, rtol=1e-11)

    for original, again, clone_value in zip(first, repeated, cloned):
        assert torch.allclose(original, again, atol=1e-12, rtol=1e-12)
        assert torch.allclose(original, clone_value, atol=1e-12, rtol=1e-12)

    assert not torch.allclose(first[1], second[1], atol=1e-10, rtol=1e-10)
    assert not torch.allclose(first[2], second[2], atol=1e-10, rtol=1e-10)

    def eval_quad(pos: torch.Tensor) -> torch.Tensor:
        return _evaluate_traceless_moments(setup, pos)[2]

    _, tangent_result = jvp(
        eval_quad,
        (positions,),
        (torch.ones_like(positions),),
    )
    batched = vmap(eval_quad)(torch.stack((positions, positions.clone())))
    assert torch.isfinite(tangent_result).all()
    assert torch.allclose(batched[0], first[2], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_ket_centered_moments_are_translation_invariant(
    dtype: torch.dtype,
) -> None:
    """Moving the molecule far from the origin leaves the moments unchanged."""
    dd = {"device": DEVICE, "dtype": dtype}
    sample = samples["H2O"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ihelp = IndexHelper.from_numbers(numbers, GFN1_XTB)
    setup = pytorch_setup(
        make_basis(torch.unique(numbers), GFN1_XTB, ihelp, **dd)
    )

    reference = evaluate_moments(setup, positions, labels.INTLEVEL_QUADRUPOLE)
    translated = evaluate_moments(
        setup, positions + 100.0, labels.INTLEVEL_QUADRUPOLE
    )

    # translating rounds the positions themselves (eps * 100 Bohr)
    tol = torch.finfo(dtype).eps * 1e3
    for ref, value in zip(reference, translated):
        torch.testing.assert_close(value, ref, atol=tol, rtol=0.0)
