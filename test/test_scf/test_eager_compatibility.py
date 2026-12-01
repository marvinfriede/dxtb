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
"""Public ``scf.solve`` contract tests, eager and fixed-trip."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from dxtb import (
    GFN0_XTB,
    GFN1_XTB,
    GFN2_XTB,
    Calculator,
    OutputHandler,
    ParamModule,
    labels,
)
from dxtb._src.calculators.model import Model
from dxtb._src.calculators.properties.functional import system_energy
from dxtb._src.components.interactions.field.efield import ElectricField
from dxtb._src.scf.data import InteractionEntry
from dxtb._src.scf.iterator import solve
from dxtb._src.typing.exceptions import (
    SCFConvergenceError,
    SCFConvergenceWarning,
)
from dxtb.config import Config, ConfigFermi, ConfigSCF

from ..utils import scf_options
from .test_map import _prepare_case


def _call_solve(case, *, config: ConfigSCF | None = None, **overrides):
    """Invoke ``scf.solve`` on ``case`` with optional field overrides."""
    return solve(
        overrides.get("numbers", case.system.numbers),
        overrides.get("positions", case.positions),
        overrides.get("charge", case.charge),
        overrides.get("spin", case.spin),
        overrides.get("entries", case.entries),
        overrides.get("ihelp", case.system.ihelp),
        case.system.config.scf if config is None else config,
        overrides.get("integrals", case.integrals),
        overrides.get("refocc", case.refocc),
    )


def test_legacy_engine_overrides_are_retired() -> None:
    """Opaque legacy engine keyword or positional arguments raise TypeError."""
    case = _prepare_case(GFN1_XTB)
    with pytest.raises(TypeError):
        solve(
            case.system.numbers,
            case.positions,
            case.charge,
            case.spin,
            case.entries,
            case.system.ihelp,
            case.system.config.scf,
            case.integrals,
            case.refocc,
            fwd_options={"method": "exacteig"},  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        solve(
            case.system.numbers,
            case.positions,
            case.charge,
            case.spin,
            case.entries,
            case.system.ihelp,
            case.system.config.scf,
            case.integrals,
            case.refocc,
            object(),  # type: ignore[call-arg]
        )


def test_invalid_scf_and_fermi_budgets() -> None:
    """Invalid temperature and iteration budgets raise ValueError."""
    case = _prepare_case(GFN1_XTB)
    with pytest.raises(ValueError, match="Temperature must be non-negative"):
        _call_solve(
            case,
            config=replace(
                case.system.config.scf, fermi=ConfigFermi(etemp=-1.0)
            ),
        )
    with pytest.raises(ValueError, match="Fermi maxiter must be non-negative"):
        _call_solve(
            case,
            config=replace(
                case.system.config.scf, fermi=ConfigFermi(maxiter=-1)
            ),
        )
    with pytest.raises(ValueError, match="maxiter >= 0"):
        _call_solve(case, config=replace(case.system.config.scf, maxiter=-1))


def test_custom_interaction_subclass_is_supported() -> None:
    """A custom Interaction subclass runs through the SCF."""
    case = _prepare_case(GFN1_XTB)

    class ExtendedField(ElectricField):
        """Custom field subclass evaluated through the Node Interaction path."""

    field = ExtendedField(
        field=torch.zeros(
            3, dtype=case.positions.dtype, device=case.positions.device
        )
    )
    cache = field.get_cache(
        numbers=case.system.numbers,
        positions=case.positions,
        ihelp=case.system.ihelp,
    )
    entries = (*case.entries, InteractionEntry(component=field, cache=cache))
    res = _call_solve(case, entries=entries)
    assert bool(res.converged)


@pytest.mark.parametrize("force_convergence", [False, True])
def test_unrolled_nonconvergence_warns_or_raises(
    force_convergence: bool,
) -> None:
    """Unrolled SCF warns when force_convergence=False and raises when True."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            **scf_options("linear", "potential"),
            "differentiation": "unrolled",
            "maxiter": 1,
            "force_convergence": force_convergence,
            "x_atol": 0.0,
            "x_atol_max": 0.0,
        },
    )
    OutputHandler.clear_warnings()
    if force_convergence:
        with pytest.raises(SCFConvergenceError):
            _call_solve(case)
        assert OutputHandler.warnings == []
    else:
        res = _call_solve(case)
        assert not bool(res.converged)
        assert len(OutputHandler.warnings) == 1
        assert OutputHandler.warnings[0][1] is SCFConvergenceWarning


@pytest.mark.parametrize(
    ("mixer", "variable"),
    [("broyden", "potential"), ("anderson", "charge"), ("cdiis", "fock")],
)
def test_eager_solve_and_fixed_trip_match_at_convergence(
    mixer: str, variable: str
) -> None:
    """Eager and fixed-trip solve agree across mixers and variables."""
    case = _prepare_case(
        GFN2_XTB,
        scf_options={
            **scf_options(mixer, variable),
            "differentiation": "implicit",
            "maxiter": 60,
            "x_atol": 1.0e-10,
            "x_atol_max": 1.0e-10,
        },
    )
    eager = _call_solve(case)
    fixed = solve(
        case.system.numbers,
        case.positions,
        case.charge,
        case.spin,
        case.entries,
        case.system.ihelp,
        case.system.config.scf,
        case.integrals,
        case.refocc,
        eager=False,
    )
    assert bool(eager.converged) and bool(fixed.converged)
    assert torch.equal(eager.iterations, fixed.iterations)
    torch.testing.assert_close(
        eager.energy, fixed.energy, rtol=0.0, atol=1.0e-12
    )
    torch.testing.assert_close(
        eager.density, fixed.density, rtol=0.0, atol=1.0e-12
    )


def test_iterative_eager_false_skips_spin_host_sync() -> None:
    """Iterative eager=False paths execute zero host spin-validation syncs."""
    dtype = torch.float64
    numbers = torch.tensor([1, 1], dtype=torch.int64)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=dtype)
    pos2 = torch.stack((pos, pos * 1.05))
    cfg = Config.create(
        method=labels.GFN1_XTB, int_driver=labels.INTDRIVER_PYTORCH
    )
    sys = Model(par=ParamModule(GFN1_XTB, dtype=dtype), config=cfg).setup(
        numbers
    )

    mapped_sp = torch.func.vmap(sys.singlepoint, in_dims=(0, None, None))
    grad_e = torch.func.grad(system_energy, argnums=1)
    jac_e = torch.func.jacrev(system_energy, argnums=1)

    with patch(
        "dxtb._src.wavefunction.filling._check_spin",
        side_effect=AssertionError("unexpected host spin sync"),
    ):
        assert bool(sys.singlepoint(pos, 0.0, 0.0).converged)
        assert bool(mapped_sp(pos2, 0.0, 0.0).converged.all())
        assert torch.isfinite(grad_e(sys, pos, 0.0, 0.0)).all()
        assert torch.isfinite(jac_e(sys, pos, 0.0, 0.0)).all()


@pytest.mark.parametrize("prop", ["forces", "hessian", "dipole"])
@pytest.mark.parametrize("spin", [1.0, 20.0])
def test_vmap_fast_response_validates_spin(prop: str, spin: float) -> None:
    """Homogeneous 2D vmap fast-response properties reject invalid spin."""
    dtype = torch.float64
    numbers = torch.tensor([[1, 1], [1, 1]], dtype=torch.int64)
    pos1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=dtype)
    pos2 = torch.stack((pos1, pos1 * 1.05))
    calc = Calculator(
        numbers,
        GFN2_XTB,
        dtype=dtype,
        opts={"verbosity": 0, "int_driver": labels.INTDRIVER_PYTORCH},
    )

    with pytest.raises(ValueError, match="unpaired electrons"):
        getattr(calc, prop)(pos2, spin=spin)


def test_gfn0_fermi_failure_eager_raises_and_non_eager_matches_vmap() -> None:
    """GFN0 eager=False matches vmap on Fermi failure while eager=True raises."""
    dtype = torch.float64
    nums = torch.tensor([1, 1], dtype=torch.int64)
    nums2 = torch.stack((nums, nums))
    pos1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=dtype)
    pos2 = torch.stack((pos1, pos1 * 1.05))
    opts = {
        "verbosity": 0,
        "int_driver": labels.INTDRIVER_PYTORCH,
        "int_level": labels.INTLEVEL_HCORE,
        "fermi_etemp": 300.0,
    }

    cfg = Config.create(
        method=labels.GFN0_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_HCORE,
        fermi_etemp=300.0,
    )
    sys = Model(par=ParamModule(GFN0_XTB, dtype=dtype), config=cfg).setup(nums)
    mapped_sp = torch.func.vmap(sys.singlepoint, in_dims=(0, None))

    r1 = sys.singlepoint(pos1, chrg=-6.5)
    r2 = mapped_sp(pos2, -6.5)
    assert not bool(r1.converged)
    assert torch.equal(r2.converged, torch.tensor([False, False]))
    torch.testing.assert_close(r2.energy[0], r1.energy)

    calc1 = Calculator(nums, GFN0_XTB, dtype=dtype, opts=opts)
    calc2 = Calculator(nums2, GFN0_XTB, dtype=dtype, opts=opts)
    with pytest.raises(ValueError, match="exceeds the number of orbitals"):
        calc1.singlepoint(pos1, chrg=-6.5)
    with pytest.raises(ValueError, match="exceeds the number of orbitals"):
        calc2.singlepoint(pos2, chrg=-6.5)
