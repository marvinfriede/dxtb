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
Test free energy calculation.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc.typing import DD

from dxtb import GFN1_XTB, Calculator

from ..conftest import DEVICE
from ..utils import scf_options
from .element_sets import REPRESENTATIVE_ELEMENTS

opts = {
    "fermi_etemp": 300,
    "fermi_maxiter": 500,
    "differentiation": "implicit",
    # potential variable: important for atoms (better convergence)
    **scf_options("anderson", "potential"),
    "verbosity": 0,
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "number",
    [
        (
            pytest.param(
                n,
                marks=pytest.mark.xfail(
                    reason="Mn: the SCF does not converge within maxiter in "
                    "either mode, so both end in different iterates."
                ),
            )
            if n == 25
            else n
        )
        for n in REPRESENTATIVE_ELEMENTS
    ],
)
@pytest.mark.parametrize("partition", ["equal", "atomic"])
def test_element(partition: str, number: int) -> None:
    """
    Comparison of implicit vs. full (unrolled) SCF.

    Different solvers (Broyden vs. Anderson) stop anywhere within the SCF
    tolerance, so the modes can only agree to that tolerance. Both are
    converged tightly and compared with 1e-8.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    scf_tol = 1e-10
    tol = 1e-8

    numbers = torch.tensor([number], device=DEVICE)
    positions = torch.zeros((1, 3), **dd)
    charges = torch.tensor(0.0, **dd)

    options = dict(
        opts,
        **{
            "x_atol": scf_tol,
            "fermi_partition": partition,
            "fermi_thresh": 1e-10,
            "maxiter": 100,
        },
    )

    o = dict(options, **{"differentiation": "implicit"})
    calc1 = Calculator(numbers, GFN1_XTB, opts=o, **dd)
    result1 = calc1.singlepoint(positions, charges)

    o = dict(options, **{"differentiation": "unrolled"})
    calc2 = Calculator(numbers, GFN1_XTB, opts=o, **dd)
    result2 = calc2.singlepoint(positions, charges)

    f1 = result1.fenergy.cpu()
    f2 = result2.fenergy.cpu()
    torch.testing.assert_close(f2, f1, atol=tol, rtol=0.0)

    e1 = result1.energy.sum(-1).cpu()
    e2 = result2.energy.sum(-1).cpu()
    torch.testing.assert_close(e2, e1, atol=tol, rtol=0.0)
