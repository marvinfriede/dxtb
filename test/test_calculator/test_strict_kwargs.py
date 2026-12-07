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
"""Calculator methods reject keyword arguments that nothing takes."""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN1_XTB, Calculator

from ..conftest import DEVICE

DD = {"device": DEVICE, "dtype": torch.float64}
OPTS = {"verbosity": 0, "int_driver": "pytorch", "fermi_etemp": 0.0}

H2 = torch.tensor([1, 1], device=DEVICE)
H2_POS = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], **DD)


def _calc(batched: bool = False) -> tuple[Calculator, torch.Tensor]:
    if batched:
        numbers = torch.stack([H2, H2])
        positions = torch.stack([H2_POS, H2_POS + 0.1])
    else:
        numbers, positions = H2, H2_POS

    return Calculator(numbers, GFN1_XTB, opts=OPTS, **DD), positions


def test_constructor_rejects_unknown_keyword_arguments() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'typo'"):
        Calculator(H2, GFN1_XTB, opts=OPTS, typo=True, **DD)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("method", ["singlepoint", "energy", "forces"])
def test_methods_reject_unknown_keyword_arguments(
    batched: bool, method: str
) -> None:
    calc, positions = _calc(batched)
    positions = positions.clone().requires_grad_(method == "forces")
    with pytest.raises(TypeError, match="unexpected keyword argument 'typo'"):
        getattr(calc, method)(positions, typo=True)


@pytest.mark.parametrize("batched", [False, True])
def test_ignore_unknown_kwargs_is_unknown(batched: bool) -> None:
    calc, positions = _calc(batched)
    with pytest.raises(
        TypeError, match="unexpected keyword argument 'ignore_unknown_kwargs'"
    ):
        calc.singlepoint(positions, ignore_unknown_kwargs=True)


def test_energy_keepdim_and_singlepoint_options() -> None:
    calc, positions = _calc()
    energy = calc.energy(positions, keepdim=True, cuda_sync_in_scf=False)
    assert energy.shape == (1,)


def test_calculate_gives_each_property_its_keyword_arguments() -> None:
    """``matrix`` reaches the Hessian, not the single point."""
    calc, positions = _calc()
    values = calc.calculate(
        ["energy", "charges", "hessian"],
        positions.clone().requires_grad_(True),
        matrix=True,
        keepdim=True,
    )
    assert values["energy"].shape == (1,)
    assert values["hessian"].shape == (6, 6)


@pytest.mark.parametrize(
    "properties,name",
    [
        (["energy"], "typo"),
        (["energy", "charges"], "matrix"),
        (["hessian"], "use_functorch"),
        (["dipole"], "keepdim"),
    ],
)
def test_calculate_rejects_keyword_arguments_no_property_takes(
    properties: list[str], name: str
) -> None:
    calc, positions = _calc()
    with pytest.raises(
        TypeError, match=f"unexpected keyword argument '{name}'"
    ):
        calc.calculate(properties, positions, **{name: True})


def test_singlepoint_write_integrals_and_cuda_sync_options(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify write_*/cuda_sync_in_scf side effects on singlepoint."""
    from dxtb import labels
    from dxtb._src.calculators.batch import PaddedBatch
    from dxtb._src.timing import timer

    numbers = torch.tensor([[1, 1, 0], [8, 1, 1]], device=DEVICE)
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        ],
        **DD,
    )
    opts = {**OPTS, "int_level": labels.INTLEVEL_QUADRUPOLE}
    calc = Calculator(numbers, GFN1_XTB, opts=opts, **DD)

    explicit_paths = {
        "write_overlap": tmp_path / "ovlp.pt",
        "write_dipole": tmp_path / "dip.pt",
        "write_quadrupole": tmp_path / "quad.pt",
        "write_hcore": tmp_path / "hcore.pt",
    }
    res = calc.singlepoint(positions, **explicit_paths)
    for key, attr in (
        ("write_overlap", "overlap"),
        ("write_dipole", "dipole_integrals"),
        ("write_quadrupole", "quadrupole_integrals"),
        ("write_hcore", "hcore"),
    ):
        saved = torch.load(explicit_paths[key], weights_only=True)
        expected = getattr(res, attr)
        assert expected is not None
        torch.testing.assert_close(saved, expected, atol=0.0, rtol=0.0)

    dir_default = tmp_path / "default_paths"
    dir_default.mkdir()
    monkeypatch.chdir(dir_default)
    calc.singlepoint(
        positions,
        write_overlap=True,
        write_dipole=True,
        write_quadrupole=True,
        write_hcore=True,
    )
    for fname in (
        "overlappytorch.pt",
        "dipolepytorch.pt",
        "quadrupolepytorch.pt",
        "gfn1hamiltonian.pt",
    ):
        assert (dir_default / fname).exists()

    observed_sync: list[bool] = []
    orig_run = PaddedBatch.run

    def spy_run(self, *args, **kwargs):
        observed_sync.append(bool(timer.cuda_sync))
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(PaddedBatch, "run", spy_run)
    old_sync = timer.cuda_sync
    timer.cuda_sync = False
    try:
        calc.singlepoint(positions, cuda_sync_in_scf=True)
        assert observed_sync and all(observed_sync)
        assert timer.cuda_sync is False
    finally:
        timer.cuda_sync = old_sync
