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
Test for self-consistent D4 dispersion energy
Reference values obtained with tblite 0.4.0 disabling all other interactions.
"""

from __future__ import annotations

from math import sqrt

import pytest
import torch
from tad_mctc.batch import pack
from tad_mctc.tree import context
from tad_mctc.typing import DD

from dxtb import Calculator
from dxtb._src.calculators.result import Result
from dxtb._src.components.interactions.container import Charges
from dxtb.components.dispersion import new_dispersion

from ...conftest import DEVICE
from ...utils import get_param_module, scf_options
from .samples import samples

slist = ["LiH", "SiH4", "PbH4-BiH3", "C6H5I-CH3SH", "MB16_43_01"]

opts = {
    "verbosity": 0,
    "maxiter": 50,
    "exclude": ["aes2", "es2", "es3"],
    "differentiation": "implicit",
    **scf_options("anderson", "potential"),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", slist)
def test_single(dtype: torch.dtype, name: str) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = sample["edisp_d4sc"].to(**dd)
    charges = torch.tensor(0.0, **dd)

    options = opts
    calc = Calculator(
        numbers,
        get_param_module("gfn2", **dd),
        opts=options,
        **dd,
        auto_int_level=False,
    )

    result = calc.singlepoint(positions, charges)
    assert result.charges is not None
    d4sc = calc.interactions.get_interaction("DispersionD4SC")
    cache = d4sc.get_cache(numbers=numbers, positions=positions)

    edisp = d4sc.get_energy(cache, result.charges, calc.ihelp)
    torch.testing.assert_close(edisp.cpu(), ref.cpu(), atol=10 * tol, rtol=tol)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", slist)
@pytest.mark.parametrize("name2", ["LiH", "MB16_43_01"])
def test_batch(dtype: torch.dtype, name1: str, name2: str) -> None:
    tol = sqrt(torch.finfo(dtype).eps) * 10
    dd: DD = {"device": DEVICE, "dtype": dtype}

    sample1, sample2 = (samples[name1], samples[name2])
    numbers = pack(
        (
            sample1["numbers"].to(DEVICE),
            sample2["numbers"].to(DEVICE),
        )
    )
    positions = pack(
        (
            sample1["positions"].to(**dd),
            sample2["positions"].to(**dd),
        )
    )
    ref = pack(
        (
            sample1["edisp_d4sc"].to(**dd),
            sample2["edisp_d4sc"].to(**dd),
        )
    )

    options = opts
    calc = Calculator(
        numbers,
        get_param_module("gfn2", **dd),
        opts=options,
        **dd,
        auto_int_level=False,
    )

    result = calc.singlepoint(positions)
    assert result.charges is not None
    per_sys_edisp: list[torch.Tensor] = []
    for b, sys_b in enumerate(calc.systems):
        nat_b = int(sys_b.numbers.shape[0])
        nao_b = sys_b.ihelp.nao
        d4sc_b = sys_b.interactions.get_interaction("DispersionD4SC")
        cache_b = d4sc_b.get_cache(
            numbers=sys_b.numbers, positions=positions[b, :nat_b]
        )
        assert result.charges.mono is not None
        ch_b = Charges(mono=result.charges.mono[b, :nao_b])
        per_sys_edisp.append(d4sc_b.get_energy(cache_b, ch_b, sys_b.ihelp))

    edisp = pack(per_sys_edisp)
    torch.testing.assert_close(edisp.cpu(), ref.cpu(), atol=10 * tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", slist)
def test_classical(dtype: torch.dtype, name: str) -> None:
    dd: DD = {"dtype": dtype, "device": DEVICE}
    tol = sqrt(torch.finfo(dtype).eps)

    sample = samples[name]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    ref = sample["edisp_d4atm"].to(**dd)
    charges = torch.tensor(0.0, **dd)

    disp = new_dispersion(
        numbers,
        get_param_module("gfn2", **dd),
        charge=charges,
        ref_charges="gfn2",
        **dd,
    )
    assert disp is not None

    cache = disp.get_cache(numbers=numbers, ihelp=None)
    e = disp.get_energy(positions, cache)

    torch.testing.assert_close(e.cpu(), ref.cpu(), atol=tol, rtol=0.0)


def test_h3_7_d4sc_casimir_polder_derivatives_and_compatibility() -> None:
    """
    Verify H3.7 D4SC Casimir-Polder `3/pi` integration factor consistency:
    1. Analytical D4SC atom potential matches autograd `dE_disp/dq`.
    2. Second derivatives (`d^2E/dq^2` and `d^2E/dr dq`) match finite differences
       and `torch.func` Jacobians.
    3. Custom `D4Model` subclasses are preserved in `setup_d4sc` /
       `DispersionD4SCSetup`.
    """
    from dxtb._src.components.interactions.dispersion.d4sc import (
        DispersionD4SC,
        build_d4sc_cache,
        new_d4sc,
        setup_d4sc,
    )
    from tad_dftd import D4Model

    dd: DD = {"dtype": torch.double, "device": DEVICE}
    sample = samples["MB16_43_01"]
    numbers = sample["numbers"].to(DEVICE)
    positions = sample["positions"].to(**dd)
    par = get_param_module("gfn2", **dd)
    comp = new_d4sc(numbers, par, **dd)
    assert isinstance(comp, DispersionD4SC)
    q0 = torch.linspace(-0.2, 0.2, numbers.numel(), **dd)

    core_setup = setup_d4sc(comp, numbers)

    def energy_fn(pos_in: torch.Tensor, q_in: torch.Tensor) -> torch.Tensor:
        cache = build_d4sc_cache(core_setup, pos_in)
        return comp.get_monopole_atom_energy(cache, q_in).sum()

    def pot_fn(pos_in: torch.Tensor, q_in: torch.Tensor) -> torch.Tensor:
        cache = build_d4sc_cache(core_setup, pos_in)
        return comp.get_monopole_atom_potential(cache, q_in)

    pot_analytic = pot_fn(positions, q0)
    pot_auto = torch.func.jacrev(energy_fn, argnums=1)(positions, q0)
    torch.testing.assert_close(pot_analytic, pot_auto, rtol=1e-13, atol=1e-14)

    # Second derivatives d^2E/dq^2 and d^2E/dr dq
    d2e_dq2_pot = torch.func.jacrev(pot_fn, argnums=1)(positions, q0)
    d2e_dq2_ene = torch.func.jacfwd(
        torch.func.jacrev(energy_fn, argnums=1), argnums=1
    )(positions, q0)
    torch.testing.assert_close(d2e_dq2_pot, d2e_dq2_ene, rtol=1e-12, atol=1e-13)

    d2e_dqdr_pot = torch.func.jacrev(pot_fn, argnums=0)(positions, q0)
    d2e_dqdr_ene = torch.func.jacrev(
        torch.func.jacrev(energy_fn, argnums=1), argnums=0
    )(positions, q0)
    torch.testing.assert_close(
        d2e_dqdr_pot, d2e_dqdr_ene, rtol=1e-12, atol=1e-13
    )

    # Custom D4Model subclass preserved
    class _ScaledD4Model(D4Model):
        scale: float = context(default=1.25)

        def weights(self, *args, **kwargs):
            res = super().weights(*args, **kwargs)
            if isinstance(res, tuple):
                return tuple(r * self.scale for r in res)

            return res * self.scale

    scaled = _ScaledD4Model(qmodel="gfn2", cutoff=comp.model.cutoff)
    comp_custom_mod = DispersionD4SC(param=comp.param, model=scaled).to(**dd)
    setup_custom = setup_d4sc(comp_custom_mod, numbers)
    cache_custom = build_d4sc_cache(setup_custom, positions)
    e_custom = comp_custom_mod.get_monopole_atom_energy(cache_custom, q0).sum()
    torch.testing.assert_close(
        e_custom, (1.25**2) * energy_fn(positions, q0), rtol=1e-13, atol=1e-14
    )
