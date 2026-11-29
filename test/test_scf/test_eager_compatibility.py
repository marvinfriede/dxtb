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
"""Public ``scf.solve`` and ``run_system_fixed_trip`` contract tests."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from dxtb import GFN1_XTB, GFN2_XTB, OutputHandler
from dxtb._src.components.interactions import InteractionList
from dxtb._src.components.interactions.field.efield import ElectricField
from dxtb._src.scf.iterator import run_system_fixed_trip, solve
from dxtb._src.typing.exceptions import (
    SCFConvergenceError,
    SCFConvergenceWarning,
)
from dxtb.config import ConfigFermi, ConfigSCF

from ..utils import scf_options
from .test_map import _prepare_case


def _call_solve(case, *, config: ConfigSCF | None = None, **overrides):
    """Invoke ``scf.solve`` on ``case`` with optional field overrides."""
    return solve(
        overrides.get("numbers", case.system.numbers),
        overrides.get("positions", case.positions),
        overrides.get("charge", case.charge),
        overrides.get("spin", case.spin),
        overrides.get("interactions", case.interactions),
        overrides.get("interaction_data", case.interaction_data),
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
            case.interactions,
            case.interaction_data,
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
            case.interactions,
            case.interaction_data,
            case.system.ihelp,
            case.system.config.scf,
            case.integrals,
            case.refocc,
            object(),  # type: ignore[call-arg]
        )


def test_invalid_scf_and_fermi_budgets_and_missing_integrals() -> None:
    """Invalid temperature, iteration budgets, and missing integrals raise ValueError."""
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
    for missing in ("hcore", "overlap"):
        vals = {
            "hcore": case.integrals.hcore,
            "overlap": case.integrals.overlap,
            "dipole": case.integrals.dipole,
            "quadrupole": case.integrals.quadrupole,
            missing: None,
        }
        with pytest.raises(ValueError, match="hcore and overlap"):
            _call_solve(case, integrals=SimpleNamespace(**vals))


def test_custom_interaction_supported_and_non_interaction_rejected() -> None:
    """Custom Interaction subclasses run while non-Interaction objects are rejected."""
    case = _prepare_case(GFN1_XTB)

    class ExtendedField(ElectricField):
        """Custom field subclass evaluated through the Node Interaction path."""

    field = ExtendedField(
        field=torch.zeros(
            3, dtype=case.positions.dtype, device=case.positions.device
        )
    )
    interactions = InteractionList(*case.interactions.components, field)
    cache = interactions.get_cache(
        case.system.numbers, case.positions, case.system.ihelp
    )
    res = _call_solve(case, interactions=interactions, interaction_data=cache)
    assert bool(res.converged)

    invalid = InteractionList(*case.interactions.components)
    invalid.components.append(object())  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="interaction extension"):
        _call_solve(case, interactions=invalid)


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
    """Eager solve and run_system_fixed_trip agree across mixers and variables."""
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
    fixed = run_system_fixed_trip(
        case.system.numbers,
        case.positions,
        case.charge,
        case.spin,
        case.interactions,
        case.interaction_data,
        case.system.ihelp,
        case.system.config.scf,
        case.integrals,
        case.refocc,
    )
    assert bool(eager.converged) and bool(fixed.converged)
    assert torch.equal(eager.iterations, fixed.iterations)
    torch.testing.assert_close(
        eager.energy, fixed.energy, rtol=0.0, atol=1.0e-12
    )
    torch.testing.assert_close(
        eager.density, fixed.density, rtol=0.0, atol=1.0e-12
    )
