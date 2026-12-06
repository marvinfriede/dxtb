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
Element sets for the element-wise SCF tests.

The parameter files define one shell layout per element, and only a handful of
layouts exist (`ss`: H, `s`/`sp`: He and main-group elements, `spd`: heavier
main-group elements, and `dsp`: transition metals and lanthanides, in which the
d shell comes *first*). Checking every element in every configuration mostly
repeats identical code paths, so charged states and the SCF-mode comparison run
on a representative subset that covers every layout and period. The
neutral-atom energy is still checked for *all* elements to guard the
per-element parameter data. All element-wise tests run in double precision;
single precision on atoms is covered by the batched element tests.

Elements that are known to fail (42 and 75 in GFN2, 25 in the parametrized
Fermi-energy `test_element`) are included on purpose, so they are not hidden.
"""

from __future__ import annotations

from collections.abc import Collection


__all__ = [
    "ALL_ELEMENTS",
    "REPRESENTATIVE_ELEMENTS",
    "representative_elements",
]

ALL_ELEMENTS = list(range(1, 87))

REPRESENTATIVE_ELEMENTS = [
    # ss / s
    1,
    2,
    # sp: alkali, p-block, 3d/4d/5d closed-shell metals, heavy p-block
    3,
    6,
    9,
    11,
    19,
    30,
    37,
    48,
    55,
    80,
    82,
    # spd: noble gases and heavier main group
    10,
    14,
    17,
    20,
    35,
    53,
    86,
    # dsp (d shell first): 3d, 4d, 5d transition metals and lanthanides
    21,
    25,
    26,
    29,
    39,
    42,
    47,
    57,
    71,
    75,
    79,
]


def representative_elements(exclude: Collection[int] = ()) -> list[int]:
    """
    Representative elements without the ones in ``exclude``.

    Elements in ``exclude`` (e.g. no SCF convergence) are left out, so they
    do not show up as passing tests that check nothing.
    """
    return [n for n in REPRESENTATIVE_ELEMENTS if n not in exclude]
