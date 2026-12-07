# This file is part of dxtb.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2026 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Parameter training: mark parameters with ``set_differentiable`` and evaluate
through one :class:`~dxtb.Calculator`; it uses the current parameters after
every optimizer step.
"""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN2_XTB, Calculator, ParamModule

DD = {"dtype": torch.float64, "device": torch.device("cpu")}
NUMBERS = torch.tensor([8, 1, 1])
POSITIONS = torch.tensor(
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [1.7, 0.0, -0.5]], **DD
)


def _train(key: str, fresh_calculator: bool) -> list[float]:
    """Run three SGD steps on an energy and force loss; return the energies."""
    par = ParamModule(GFN2_XTB, **DD)
    par.set_differentiable(key)
    opt = torch.optim.SGD([par.get(key)], lr=0.05)
    calc = Calculator(NUMBERS, par, opts={"verbosity": 0}, **DD)

    energies = []
    for _ in range(3):
        if fresh_calculator:
            calc = Calculator(NUMBERS, par, opts={"verbosity": 0}, **DD)

        opt.zero_grad()
        pos = POSITIONS.clone().requires_grad_(True)
        energy = calc.energy(pos)
        (grad,) = torch.autograd.grad(energy, pos, create_graph=True)
        (energy + (grad**2).sum()).backward()
        opt.step()
        energies.append(energy.item())

    return energies


@pytest.mark.parametrize("key", ["element.H.slater", "element.O.gam"])
def test_one_calculator_follows_optimizer_steps(key: str) -> None:
    """One Calculator gives the energies of a new Calculator in every step."""
    energies = _train(key, fresh_calculator=False)
    assert energies == _train(key, fresh_calculator=True)
    assert energies[0] != energies[-1]


def test_evaluation_without_grad_after_optimizer_step() -> None:
    """An evaluation under ``no_grad`` uses the parameters after the step."""
    par = ParamModule(GFN2_XTB, **DD)
    par.set_differentiable("element.O.gam")
    opt = torch.optim.SGD([par.get("element.O.gam")], lr=0.05)
    calc = Calculator(NUMBERS, par, opts={"verbosity": 0}, **DD)

    with torch.no_grad():
        before = calc.energy(POSITIONS)

    opt.zero_grad()
    calc.energy(POSITIONS).backward()
    opt.step()

    with torch.no_grad():
        after = calc.energy(POSITIONS)
        fresh = Calculator(NUMBERS, par, opts={"verbosity": 0}, **DD)
        assert after == fresh.energy(POSITIONS)

    assert after != before
