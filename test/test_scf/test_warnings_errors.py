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
"""Test warnings and errors emitted by the SCF."""

from __future__ import annotations

import pytest
import torch
from tad_mctc import read
from tad_mctc.typing import DD, Tensor

from dxtb import GFN1_XTB, Calculator, OutputHandler
from dxtb._src.constants import labels
from dxtb._src.exceptions import SCFConvergenceError, SCFConvergenceWarning
from dxtb._src.scf.iterator import _check_codes, _check_mask

from ..conftest import DEVICE
from ..utils import coordfile_lih, scf_options

opts = {
    "verbosity": 0,
    "maxiter": 50,
    "differentiation": "implicit",
    **scf_options("anderson", "potential"),
}


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_scf_full_unconverged_warning(dtype: torch.dtype) -> None:
    # avoid pollution from previous tests
    OutputHandler.clear_warnings()

    dd: DD = {"device": DEVICE, "dtype": dtype}

    maxiter = 3
    opts = {
        "damp": 0.3,
        **scf_options("anderson", damp_init=0.01, soft_start=True),
        "mix_guess": False,
        "differentiation": "unrolled",
        "maxiter": maxiter,
        "verbosity": 0,
        "int_driver": labels.INTDRIVER_PYTORCH,
    }

    _struct = read(coordfile_lih, **dd)
    numbers, positions = _struct.numbers, _struct.positions
    calc = Calculator(numbers, GFN1_XTB, opts=opts, **dd)

    energy = calc.get_energy(positions).sum(-1)
    torch.testing.assert_close(
        energy.item(), -0.8806441129803488, atol=1e-12, rtol=1e-6
    )

    # warnings

    assert len(OutputHandler.warnings) == 1

    warning_message, warning_type = OutputHandler.warnings[0]
    assert warning_type is SCFConvergenceWarning
    assert f"after {maxiter} iterations" in warning_message

    # avoid pollution for other tests
    OutputHandler.clear_warnings()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_scf_full_unconverged_error(dtype: torch.dtype) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    maxiter = 3
    opts = {
        "differentiation": "unrolled",
        "maxiter": maxiter,
        "verbosity": 0,
        "force_convergence": True,
    }

    _struct = read(coordfile_lih, **dd)
    numbers, positions = _struct.numbers, _struct.positions
    calc = Calculator(numbers, GFN1_XTB, opts=opts, **dd)

    with pytest.raises(SCFConvergenceError):
        calc.get_energy(positions)


@pytest.mark.parametrize("force", [False, True])
def test_user_vmap_reports_each_unconverged_element(force: bool) -> None:
    """A user ``vmap`` over a Calculator warns per element, or raises."""
    OutputHandler.clear_warnings()
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    opts = {
        "differentiation": "unrolled",
        "maxiter": 1,
        "verbosity": 0,
        "force_convergence": force,
        "int_driver": labels.INTDRIVER_PYTORCH,
    }

    _struct = read(coordfile_lih, **dd)
    calc = Calculator(_struct.numbers, GFN1_XTB, opts=opts, **dd)
    positions = torch.stack([_struct.positions, _struct.positions + 0.01])

    def energy(pos: Tensor) -> Tensor:
        return calc.get_energy(pos)

    if force:
        with pytest.raises(SCFConvergenceError, match="after 1 iterations"):
            torch.func.vmap(energy)(positions)

        return

    torch.func.vmap(energy)(positions)
    types = [w_type for _, w_type in OutputHandler.warnings]
    assert types == [SCFConvergenceWarning, SCFConvergenceWarning]

    OutputHandler.clear_warnings()


def test_checks_skip_meta_tensors() -> None:
    """Failure checks are skipped for meta tensors, whose values are unknown."""
    ok = torch.zeros(2, dtype=torch.bool, device="meta")
    code = torch.ones(2, dtype=torch.int64, device="meta")

    _check_mask(ok, "unconverged", code)
    _check_codes(code)
