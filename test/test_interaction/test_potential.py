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
"""Tests for ``Charges``, ``Potential``, and ``MultipoleLayout``."""

from __future__ import annotations

import math

import pytest
import torch

from dxtb._src.components.interactions import (
    Charges,
    MultipoleLayout,
    Potential,
)

from ..conftest import DEVICE


def test_pack_empty_raises() -> None:
    """Packing an empty container without a monopole raises ValueError."""
    pot = Potential()
    with pytest.raises(ValueError, match="monopole"):
        pot.layout()

    with pytest.raises(ValueError, match="monopole"):
        pot.pack(MultipoleLayout(nao=6))


def test_pack_unpack_monopole_only() -> None:
    """Monopole-only containers pack/unpack as a 1D vector without padding."""
    vmono = torch.randn(6, device=DEVICE, dtype=torch.float64)
    pot = Potential(mono=vmono)
    layout = pot.layout()
    assert layout == MultipoleLayout(
        nao=6, nat=0, has_dipole=False, has_quadrupole=False
    )

    vec = pot.pack(layout)
    assert vec is vmono
    restored = Potential.unpack(vec, layout)
    assert restored.mono is vec
    assert restored.dipole is None
    assert restored.quadrupole is None


def test_pack_unpack_monopole_and_dipole() -> None:
    """Monopole + dipole packs into a contiguous 1D vector of size nao + 3*nat."""
    vmono = torch.randn(6, device=DEVICE, dtype=torch.float64)
    vdip = torch.randn((2, 3), device=DEVICE, dtype=torch.float64)
    pot = Potential(mono=vmono, dipole=vdip)
    layout = pot.layout()
    assert layout == MultipoleLayout(
        nao=6, nat=2, has_dipole=True, has_quadrupole=False
    )
    assert layout.size == 12

    vec = pot.pack(layout)
    assert vec.shape == (12,)
    torch.testing.assert_close(vec[:6], vmono)
    torch.testing.assert_close(vec[6:], vdip.reshape(-1))

    restored = Potential.unpack(vec, layout)
    torch.testing.assert_close(restored.mono, vmono)
    assert restored.dipole is not None
    torch.testing.assert_close(restored.dipole, vdip)
    assert restored.quadrupole is None


def test_pack_unpack_full_multipoles_and_batched() -> None:
    """Full multipoles round-trip in 1D and batched shapes with Frobenius scaling."""
    nbatch = 4
    mono = torch.randn((nbatch, 6), device=DEVICE, dtype=torch.float64)
    dip = torch.randn((nbatch, 2, 3), device=DEVICE, dtype=torch.float64)
    quad = torch.randn((nbatch, 2, 6), device=DEVICE, dtype=torch.float64)

    ch = Charges(mono=mono, dipole=dip, quadrupole=quad)
    pot = Potential(mono=mono, dipole=dip, quadrupole=quad)
    layout = pot.layout()
    assert layout == MultipoleLayout(
        nao=6, nat=2, has_dipole=True, has_quadrupole=True
    )
    assert layout.size == 24

    c_vec = ch.pack(layout)
    p_vec = pot.pack(layout)
    assert c_vec.shape == (nbatch, 24)
    assert p_vec.shape == (nbatch, 24)

    # Reciprocal sqrt(2) / (1/sqrt(2)) scaling preserves the dual pairing.
    raw_pair = (
        (mono * mono).sum(-1)
        + (dip * dip).sum((-2, -1))
        + (quad * quad).sum((-2, -1))
    )
    packed_pair = (c_vec * p_vec).sum(-1)
    torch.testing.assert_close(packed_pair, raw_pair, rtol=1e-14, atol=1e-14)

    # Check exact off-diagonal factor on unit quadrupole.
    unit_q = torch.ones((1, 6), device=DEVICE, dtype=torch.float64)
    u_lay = MultipoleLayout(nao=1, nat=1, has_dipole=False, has_quadrupole=True)
    u_vec = Charges(
        mono=torch.zeros(1, device=DEVICE, dtype=torch.float64),
        quadrupole=unit_q,
    ).pack(u_lay)
    s2 = math.sqrt(2.0)
    torch.testing.assert_close(
        u_vec[1:],
        torch.tensor(
            [1.0, s2, 1.0, s2, s2, 1.0], device=DEVICE, dtype=torch.float64
        ),
    )

    ch_rt = Charges.unpack(c_vec, layout)
    pot_rt = Potential.unpack(p_vec, layout)
    assert ch_rt.quadrupole is not None and pot_rt.quadrupole is not None
    torch.testing.assert_close(ch_rt.quadrupole, quad, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(pot_rt.quadrupole, quad, rtol=1e-14, atol=1e-14)


def test_container_addition_is_vector_space() -> None:
    """Adding two Potentials or Charges sums present components out of place."""
    m = torch.ones(4, device=DEVICE, dtype=torch.float64)
    d = torch.full((2, 3), 2.0, device=DEVICE, dtype=torch.float64)
    p1 = Potential(mono=m)
    p2 = Potential(mono=m, dipole=d)
    total = p1 + p2 + p1
    assert total.mono is not None and total.dipole is not None
    torch.testing.assert_close(total.mono, 3.0 * m)
    torch.testing.assert_close(total.dipole, d)
    assert total.quadrupole is None

    with pytest.raises(TypeError):
        _ = p1 + Charges(mono=m)  # type: ignore[operator]
