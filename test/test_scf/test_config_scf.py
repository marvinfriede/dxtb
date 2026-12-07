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
"""Flattened ``ConfigSCF`` contract tests."""

from __future__ import annotations

import pytest
import torch

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, scf
from dxtb._src.constants import defaults
from dxtb.config import Config, ConfigSCF


def test_default_config_scf_is_broyden_potential_implicit() -> None:
    """Default ConfigSCF uses Broyden in POTENTIAL space and implicit AD."""
    for cfg in (ConfigSCF(), Config.create().scf):
        assert cfg.mixer == "broyden"
        assert isinstance(cfg.converger, scf.BroydenConverger)
        assert cfg.variable is scf.SCFVariable.POTENTIAL
        assert cfg.differentiation is scf.SCFDifferentiation.IMPLICIT
        assert cfg.convergence is scf.SCFConvergenceProfile.STANDARD
        assert cfg.x_atol == defaults.X_ATOL
        assert cfg.x_atol_max == defaults.X_ATOL_MAX
        assert cfg.response_rtol == 1.0e-10
        assert cfg.response_atol == 1.0e-12
        assert cfg.response_maxiter is None
        assert cfg.fermi.diff_order == 4

    assert ConfigSCF() == Config.create().scf
    assert hash(ConfigSCF()) == hash(Config.create().scf)


def test_cdiis_auto_defaults_variable_to_fock_and_rejects_other_variables() -> (
    None
):
    """CDIIS auto-selects FOCK when variable is omitted and rejects non-FOCK."""
    cfg = Config.create(mixer="cdiis").scf
    assert cfg.mixer == "cdiis"
    assert isinstance(cfg.converger, scf.CDIISConverger)
    assert cfg.variable is scf.SCFVariable.FOCK

    cfg_obj = ConfigSCF(mixer=scf.CDIISConverger())
    assert cfg_obj.variable is scf.SCFVariable.FOCK

    with pytest.raises(ValueError, match="variable='fock'"):
        Config.create(mixer="cdiis", variable="potential")


@pytest.mark.parametrize(
    ("mixer", "expected_cls", "expected_var"),
    [
        ("broyden", scf.BroydenConverger, scf.SCFVariable.POTENTIAL),
        ("cdiis", scf.CDIISConverger, scf.SCFVariable.FOCK),
        ("anderson", scf.AndersonConverger, scf.SCFVariable.POTENTIAL),
        ("simple", scf.LinearConverger, scf.SCFVariable.POTENTIAL),
        ("linear", scf.LinearConverger, scf.SCFVariable.POTENTIAL),
    ],
)
def test_mixer_presets_and_convergence_profiles(
    mixer: str, expected_cls: type, expected_var: scf.SCFVariable
) -> None:
    """All supported mixers and convergence shorthands resolve cleanly."""
    cfg = Config.create(mixer=mixer, convergence="tight").scf
    assert isinstance(cfg.converger, expected_cls)
    assert cfg.variable is expected_var
    assert cfg.x_atol == 1.0e-10
    assert cfg.x_atol_max == 1.0e-10

    cfg_ho = Config.create(mixer=mixer, convergence="higher_order").scf
    assert cfg_ho.x_atol == 1.0e-12
    assert cfg_ho.x_atol_max == 1.0e-12


def test_all_mixers_converge_to_consistent_gfn1_and_gfn2_energies() -> None:
    """Broyden, CDIIS, Anderson, and Simple agree across GFN1 and GFN2."""
    numbers = torch.tensor([8, 1, 1], dtype=torch.long)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.8, 0.0]],
        dtype=torch.float64,
    )
    for par in (GFN1_XTB, GFN2_XTB):
        ref = Calculator(
            numbers,
            par,
            opts={"verbosity": 0, "mixer": "broyden", "convergence": "tight"},
            dtype=torch.float64,
        ).singlepoint(positions)
        assert bool(ref.converged)
        for mixer, var in (
            ("cdiis", None),
            ("anderson", "potential"),
            ("anderson", "charge"),
            ("simple", "potential"),
        ):
            opts = {
                "verbosity": 0,
                "mixer": mixer,
                "convergence": "tight",
                "maxiter": 120,
            }
            if var is not None:
                opts["variable"] = var

            res = Calculator(
                numbers, par, opts=opts, dtype=torch.float64
            ).singlepoint(positions)
            assert bool(res.converged)
            torch.testing.assert_close(
                res.energy.sum(), ref.energy.sum(), atol=1e-9, rtol=1e-9
            )
