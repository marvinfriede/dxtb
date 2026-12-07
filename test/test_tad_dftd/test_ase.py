# This file is part of tad-dftd.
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
Tests for the native ASE calculator interface ``tad_dftd.ase``.
"""

from __future__ import annotations

import math

from typing import Any

import numpy as np
import pytest
import torch

ase = pytest.importorskip("ase")
from ase.atoms import Atoms  # type: ignore[import-untyped]
from ase.build import molecule  # type: ignore[import-untyped]
from ase.calculators.calculator import (  # type: ignore[import-untyped]
    Calculator,
    InputError,
    PropertyNotImplementedError,
)
from ase.stress import (  # type: ignore[import-untyped]
    full_3x3_to_voigt_6_stress,
)
from ase.units import Bohr, Hartree  # type: ignore[import-untyped]
from tad_mctc import Structure
from tad_mctc.data.structures import get_structure

from tad_dftd import Cutoff, Damping, DampingParam, dftd, param
from tad_dftd.ase import DFTD, DFTD3, DFTD4
from tad_dftd.damping import (
    FermiTwoBody,
    ModifiedZeroTwoBody,
    OptimizedPowerTwoBody,
    RationalTwoBody,
    ThreeBodyDamping,
    TwoBodyDamping,
    ZeroThreeBodyD3,
    ZeroThreeBodyD4,
    ZeroTwoBody,
)
from tad_dftd.model.catalogue import DispersionModelId

from .test_ase_isolation import run_ase_isolation_check


def test_public_interface_and_convenience_subclasses() -> None:
    """Verify DFTD, DFTD3, and DFTD4 subclass ASE Calculator and set default models."""
    assert issubclass(DFTD, Calculator)
    assert issubclass(DFTD3, DFTD)
    assert issubclass(DFTD4, DFTD)

    calc_default = DFTD(method="PBE")
    assert calc_default.parameters["model"] == "d4"
    assert calc_default.parameters["device"] == "cpu"
    assert calc_default.parameters["dtype"] == torch.float64
    assert calc_default.parameters["compute_stress"] is True
    assert "stress" in calc_default.implemented_properties

    calc_d4 = DFTD4(method="PBE")
    assert calc_d4.parameters["model"] == "d4"
    assert calc_d4._resolved_config is not None
    assert calc_d4._resolved_config.model_id == DispersionModelId.D4

    calc_d3 = DFTD3(method="PBE")
    assert calc_d3.parameters["model"] == "d3"
    assert calc_d3._resolved_config is not None
    assert calc_d3._resolved_config.model_id == DispersionModelId.D3


def test_parameter_modes() -> None:
    """Verify parameter resolution modes 1 (method), 2 (tweaks), 3 (method+tweaks), and 4 (damping_hint)."""
    # Mode 1: Functional name
    calc1 = DFTD(method="PBE", model="d4")
    cfg1 = calc1._resolved_config
    assert cfg1 is not None
    assert isinstance(cfg1.damping.two, RationalTwoBody)
    assert isinstance(cfg1.damping.three, ZeroThreeBodyD4)
    assert cfg1.param.s6 is not None
    torch.testing.assert_close(float(cfg1.param.s6), 1.0, atol=1e-12, rtol=1e-6)
    assert cfg1.param.s9 is not None
    torch.testing.assert_close(float(cfg1.param.s9), 1.0, atol=1e-12, rtol=1e-6)

    # Mode 2: Explicit parameters without method
    calc2 = DFTD(
        model="d3",
        params_tweaks={
            "s6": 1.0,
            "s8": 0.7875,
            "a1": 0.4289,
            "a2": 4.4407,
        },
    )
    cfg2 = calc2._resolved_config
    assert cfg2 is not None
    assert isinstance(cfg2.damping.two, RationalTwoBody)
    assert cfg2.damping.three is None
    assert cfg2.param.s8 is not None
    torch.testing.assert_close(
        float(cfg2.param.s8), 0.7875, atol=1e-12, rtol=1e-6
    )

    # Mode 3: Functional parameters with explicit overrides (including s9=0.0)
    calc3 = DFTD(
        method="PBE",
        model="d4",
        params_tweaks={"s9": 0.0, "s8": 0.5},
    )
    cfg3 = calc3._resolved_config
    assert cfg3 is not None
    assert cfg3.damping.three is None
    assert cfg3.param.s9 is not None and float(cfg3.param.s9) == 0.0
    assert cfg3.param.s8 is not None
    torch.testing.assert_close(float(cfg3.param.s8), 0.5, atol=1e-12, rtol=1e-6)

    # Mode 4: Explicit damping choice
    calc4 = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": "zero", "3b": "none"},
    )
    cfg4 = calc4._resolved_config
    assert cfg4 is not None
    assert isinstance(cfg4.damping.two, ZeroTwoBody)
    assert cfg4.damping.three is None
    assert cfg4.param.rs6 is not None
    torch.testing.assert_close(
        float(cfg4.param.rs6), 1.217, atol=1e-12, rtol=1e-6
    )

    # Mode 4b: D3 with explicit 3B zero-avg enabled
    calc4b = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": "rational", "3b": "zero-avg"},
    )
    cfg4b = calc4b._resolved_config
    assert cfg4b is not None
    assert isinstance(cfg4b.damping.two, RationalTwoBody)
    assert isinstance(cfg4b.damping.three, ZeroThreeBodyD3)


@pytest.mark.parametrize(
    ("model", "method", "tweaks", "expected_2b"),
    [
        ("d1", "BLYP", None, FermiTwoBody),
        ("d2", "PBE", None, FermiTwoBody),
        ("d3", "PBE", None, RationalTwoBody),
        ("d3s", "BLYP", None, RationalTwoBody),
        ("d4", "PBE", None, RationalTwoBody),
        ("d4s", "PBE", None, RationalTwoBody),
        (
            "d4srev",
            None,
            {"s6": 1.0, "s8": 0.9, "a1": 0.4, "a2": 4.5, "s9": 1.0},
            RationalTwoBody,
        ),
    ],
)
def test_all_seven_supported_models_configuration(
    model: str,
    method: str | None,
    tweaks: dict[str, float] | None,
    expected_2b: type[object],
) -> None:
    """Verify all 7 supported dispersion models resolve configuration cleanly."""
    calc = DFTD(method=method, model=model, params_tweaks=tweaks)
    assert calc._resolved_config is not None
    assert isinstance(calc._resolved_config.damping.two, expected_2b)


def test_damping_aliases_and_cutoff_conversion() -> None:
    """Verify damping name aliases across validation, parameter lookup, and dispatch, plus cutoff conversion."""
    atoms = molecule("H2O")

    # Rational / BJ / BJM aliases on D3
    for alias in ("rational", "bj"):
        calc = DFTD(
            method="PBE", model="d3", damping_hint={"2b": alias, "3b": "none"}
        )
        assert calc._resolved_config is not None
        assert isinstance(calc._resolved_config.damping.two, RationalTwoBody)

    # BJM variant lookup on D3 (e.g., B3LYP has distinct bj vs bjm parameters)
    calc_bj = DFTD(
        method="B3LYP", model="d3", damping_hint={"2b": "bj", "3b": "none"}
    )
    calc_bjm = DFTD(
        method="B3LYP", model="d3", damping_hint={"2b": "bjm", "3b": "none"}
    )
    assert (
        calc_bj._resolved_config is not None
        and calc_bjm._resolved_config is not None
    )
    assert isinstance(calc_bjm._resolved_config.damping.two, RationalTwoBody)
    assert not math.isclose(
        float(calc_bj._resolved_config.param.s8),  # type: ignore[arg-type]
        float(calc_bjm._resolved_config.param.s8),  # type: ignore[arg-type]
        rel_tol=1e-6,
        abs_tol=1e-12,
    )

    # Zero / CHG aliases on D3
    e_zero_ref: float | None = None
    for alias in ("zero", "chg"):
        calc_z = DFTD(
            method="PBE", model="d3", damping_hint={"2b": alias, "3b": "none"}
        )
        assert calc_z._resolved_config is not None
        assert isinstance(calc_z._resolved_config.damping.two, ZeroTwoBody)
        atoms.calc = calc_z
        e_val = atoms.get_potential_energy()
        if e_zero_ref is None:
            e_zero_ref = e_val
        else:
            torch.testing.assert_close(
                e_val, e_zero_ref, atol=1e-14, rtol=1e-14
            )

    # Modified zero aliases on D3
    e_mzero_ref: float | None = None
    for alias in ("mzero", "zerom", "m-zero"):
        calc_mz = DFTD(
            method="PBE", model="d3", damping_hint={"2b": alias, "3b": "none"}
        )
        assert calc_mz._resolved_config is not None
        assert isinstance(
            calc_mz._resolved_config.damping.two, ModifiedZeroTwoBody
        )
        atoms.calc = calc_mz
        e_val = atoms.get_potential_energy()
        if e_mzero_ref is None:
            e_mzero_ref = e_val
        else:
            torch.testing.assert_close(
                e_val, e_mzero_ref, atol=1e-14, rtol=1e-14
            )

    # Optimized power aliases on D3
    e_op_ref: float | None = None
    for alias in (
        "optimizedpower",
        "op",
        "optpower",
        "opt-power",
        "optimized-power",
        "optimised-power",
    ):
        calc_op = DFTD(
            method="PBE", model="d3", damping_hint={"2b": alias, "3b": "none"}
        )
        assert calc_op._resolved_config is not None
        assert isinstance(
            calc_op._resolved_config.damping.two, OptimizedPowerTwoBody
        )
        atoms.calc = calc_op
        e_val = atoms.get_potential_energy()
        if e_op_ref is None:
            e_op_ref = e_val
        else:
            torch.testing.assert_close(e_val, e_op_ref, atol=1e-14, rtol=1e-14)

    # Fermi aliases on D1 and D2
    for model_name, method_name, alias in (
        ("d1", "BLYP", "fermi"),
        ("d1", "BLYP", "d1"),
        ("d2", "PBE", "fermi"),
        ("d2", "PBE", "d2"),
    ):
        calc_f = DFTD(
            method=method_name,
            model=model_name,
            damping_hint={"2b": alias},
        )
        assert calc_f._resolved_config is not None
        assert isinstance(calc_f._resolved_config.damping.two, FermiTwoBody)

    # Cutoff conversion from Angstrom to Bohr, and pass-through of native Cutoff object
    calc_cut = DFTD(
        method="PBE",
        model="d4",
        realspace_cutoff={
            "disp2": 25.0,
            "disp3": 15.0,
            "cn": 10.0,
            "cn_eeq": 12.0,
        },
    )
    cutoff = calc_cut._resolved_config.cutoff  # type: ignore[union-attr]
    torch.testing.assert_close(
        25.0 / Bohr, float(cutoff.disp2), atol=1e-12, rtol=1e-6
    )
    torch.testing.assert_close(
        15.0 / Bohr, float(cutoff.disp3), atol=1e-12, rtol=1e-6
    )
    torch.testing.assert_close(
        10.0 / Bohr, float(cutoff.cn), atol=1e-12, rtol=1e-6
    )
    torch.testing.assert_close(
        12.0 / Bohr, float(cutoff.cn_eeq), atol=1e-12, rtol=1e-6
    )

    native_cut = Cutoff(disp2=45.0, disp3=22.0, cn=18.0, cn_eeq=20.0)
    calc_native_cut = DFTD(
        method="PBE",
        model="d4",
        realspace_cutoff=native_cut,
    )
    assert calc_native_cut._resolved_config is not None
    torch.testing.assert_close(
        45.0,
        float(calc_native_cut._resolved_config.cutoff.disp2),
        atol=1e-12,
        rtol=1e-6,
    )


def test_damping_object_dispatch_and_parameter_resolution() -> None:
    """
    Verify A1-F.1: explicit TwoBodyDamping, ThreeBodyDamping, and Damping objects
    in damping_hint are preserved by reference and resolve matching parameters.
    """
    atoms = molecule("H2O")
    pos_bohr = (
        torch.tensor(atoms.get_positions(), dtype=torch.float64) / Bohr
    ).requires_grad_(True)
    numbers = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)

    def assert_native_parity(calc: DFTD) -> None:
        atoms.calc = calc
        e_ase = atoms.get_potential_energy()
        f_ase = atoms.get_forces()

        cfg = calc._resolved_config
        assert cfg is not None
        pos_grad = pos_bohr.detach().clone().requires_grad_(True)
        struct = Structure(
            numbers=numbers,
            positions=pos_grad,
            charge=torch.tensor(0.0, dtype=torch.float64),
        )
        extra_kw: dict[str, Any] = {}
        if cfg.qmodel is not None:
            extra_kw["qmodel"] = cfg.qmodel

        e_nat = dftd(
            struct,
            cfg.param,
            model=cfg.model_id,
            damping=cfg.damping,
            cutoff=cfg.cutoff,
            **extra_kw,
        ).sum()
        g_nat = torch.autograd.grad(e_nat, pos_grad)[0]
        f_nat = (-g_nat.detach().numpy()) * (Hartree / Bohr)
        torch.testing.assert_close(
            e_ase, float(e_nat.item()) * Hartree, atol=1e-14, rtol=1e-14
        )
        np.testing.assert_allclose(f_ase, f_nat, rtol=1e-13, atol=1e-13)

    # 1. Explicit TwoBodyDamping instances in damping_hint={"2b": ...}
    d2_cases: list[tuple[str, str, TwoBodyDamping, type[TwoBodyDamping]]] = [
        ("d3", "PBE", RationalTwoBody(), RationalTwoBody),
        ("d3", "PBE", ZeroTwoBody(), ZeroTwoBody),
        ("d3", "PBE", ModifiedZeroTwoBody(), ModifiedZeroTwoBody),
        ("d3", "PBE", OptimizedPowerTwoBody(), OptimizedPowerTwoBody),
        ("d2", "PBE", FermiTwoBody(), FermiTwoBody),
        ("d1", "BLYP", FermiTwoBody(), FermiTwoBody),
        ("d4", "PBE", RationalTwoBody(), RationalTwoBody),
    ]
    for model_name, method_name, two_inst, expected_cls in d2_cases:
        calc = DFTD(
            method=method_name,
            model=model_name,
            damping_hint={"2b": two_inst},
        )
        cfg = calc._resolved_config
        assert cfg is not None
        assert isinstance(cfg.damping.two, expected_cls)
        assert cfg.damping.two is two_inst
        assert_native_parity(calc)

        # Also compare against string-named equivalent to ensure identical parameter lookup
        d2_str = (
            "fermi"
            if expected_cls is FermiTwoBody
            else (
                "zero"
                if expected_cls is ZeroTwoBody
                else (
                    "mzero"
                    if expected_cls is ModifiedZeroTwoBody
                    else (
                        "optimizedpower"
                        if expected_cls is OptimizedPowerTwoBody
                        else "rational"
                    )
                )
            )
        )
        calc_str = DFTD(
            method=method_name,
            model=model_name,
            damping_hint={"2b": d2_str},
        )
        atoms.calc = calc_str
        e_str = atoms.get_potential_energy()
        atoms.calc = calc
        torch.testing.assert_close(
            atoms.get_potential_energy(), e_str, atol=1e-14, rtol=1e-14
        )

    # 2. Explicit ThreeBodyDamping instances in damping_hint={"3b": ...}
    three_d3_inst = ZeroThreeBodyD3()
    calc_3b_d3 = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"3b": three_d3_inst},
    )
    assert calc_3b_d3._resolved_config is not None
    assert calc_3b_d3._resolved_config.damping.three is three_d3_inst
    assert_native_parity(calc_3b_d3)

    three_d4_inst = ZeroThreeBodyD4()
    calc_3b_d4 = DFTD(
        method="PBE",
        model="d4",
        damping_hint={"3b": three_d4_inst},
    )
    assert calc_3b_d4._resolved_config is not None
    assert calc_3b_d4._resolved_config.damping.three is three_d4_inst
    assert_native_parity(calc_3b_d4)

    # 3. Full Damping(two=..., three=...) container instances in damping_hint=...
    damping_container_cases: list[tuple[str, str, Damping]] = [
        ("d3", "PBE", Damping(two=RationalTwoBody(), three=ZeroThreeBodyD3())),
        ("d3", "PBE", Damping(two=ZeroTwoBody(), three=None)),
        ("d3", "PBE", Damping(two=ZeroTwoBody(), three=ZeroThreeBodyD3())),
        ("d4", "PBE", Damping(two=RationalTwoBody(), three=ZeroThreeBodyD4())),
        ("d4", "PBE", Damping(two=RationalTwoBody(), three=None)),
    ]
    for model_name, method_name, damp_obj in damping_container_cases:
        calc_d = DFTD(
            method=method_name,
            model=model_name,
            damping_hint=damp_obj,
        )
        cfg = calc_d._resolved_config
        assert cfg is not None
        assert cfg.damping is damp_obj
        assert cfg.damping.two is damp_obj.two
        assert cfg.damping.three is damp_obj.three
        assert_native_parity(calc_d)

    # 4. Stateful subclass of built-in TwoBodyDamping preserves instance state and resolves family params
    class _ScaledRationalTwoBody(RationalTwoBody):
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.scale * super().__call__(*args, **kwargs)

    scaled_inst = _ScaledRationalTwoBody(scale=0.35)
    calc_scaled = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": scaled_inst, "3b": "none"},
    )
    assert calc_scaled._resolved_config is not None
    assert calc_scaled._resolved_config.damping.two is scaled_inst
    assert_native_parity(calc_scaled)

    # 5. Direct custom subclass of TwoBodyDamping (not subclassing a catalogue class):
    #    - With method="PBE": raises a clear error because no functional lookup table exists
    #    - With method=None and explicit params_tweaks: preserved by reference and evaluated
    class _DirectCustomTwoBody(TwoBodyDamping):
        def __init__(self, factor: float) -> None:
            self.factor = factor

        def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.factor * RationalTwoBody()(*args, **kwargs)

    direct_inst = _DirectCustomTwoBody(factor=0.6)
    with pytest.raises(
        (InputError, ValueError), match="Custom damping class|method=None"
    ):
        DFTD(method="PBE", model="d3", damping_hint={"2b": direct_inst})

    calc_direct = DFTD(
        model="d3",
        damping_hint={"2b": direct_inst},
        params_tweaks={"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407},
    )
    assert calc_direct._resolved_config is not None
    assert calc_direct._resolved_config.damping.two is direct_inst
    assert_native_parity(calc_direct)


def test_configuration_validation_errors() -> None:
    """Verify clear exceptions for invalid methods, parameters, dampings, models, and devices."""
    # Missing both method and params_tweaks
    with pytest.raises(
        (InputError, ValueError), match="Either a functional 'method'"
    ):
        DFTD(model="d4")

    # Unknown functional method
    with pytest.raises(
        (InputError, ValueError), match="(?i)unknown|no .* parameters"
    ):
        DFTD(method="not-a-real-functional", model="d4")

    # Missing required parameters in Mode 2
    with pytest.raises(
        (InputError, ValueError), match="requires the parameter"
    ):
        DFTD(model="d3", params_tweaks={"s6": 1.0, "s8": 0.5})

    # Unsupported parameter name in params_tweaks
    with pytest.raises(
        (InputError, TypeError, ValueError),
        match="Unsupported damping parameter",
    ):
        DFTD(method="PBE", model="d4", params_tweaks={"not_a_param": 1.0})

    # Incompatible model and damping combination (e.g. D1 with rational)
    with pytest.raises((InputError, ValueError), match="not supported"):
        DFTD(method="BLYP", model="d1", damping_hint={"2b": "rational"})

    # Incompatible model and damping combination (e.g. D4 with cso)
    with pytest.raises((InputError, ValueError), match="not supported"):
        DFTD(
            model="d4",
            damping_hint={"2b": "cso"},
            params_tweaks={
                "s6": 1.0,
                "a1": 1.0,
                "a2": 2.5,
                "a3": 0.0,
                "a4": 6.0,
            },
        )

    # D4 with method and non-rational damping that has no D4 functional table
    with pytest.raises(
        (InputError, ValueError), match="No D4 functional parameters"
    ):
        DFTD(method="PBE", model="d4", damping_hint={"2b": "zero"})

    # D4Srev with functional name (no published method table)
    with pytest.raises((InputError, ValueError), match="d4srev"):
        DFTD(method="PBE", model="d4srev")

    # Excluded D5 model
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        DFTD(method="PBE", model="d5")

    # Excluded EEQBC charge model
    with pytest.raises(
        NotImplementedError, match="not supported in this release"
    ):
        DFTD(method="PBE", model="d4", qmodel="eeqbc")

    with pytest.raises(
        NotImplementedError, match="not supported in this release"
    ):
        DFTD(method="PBE", model="d4", qmodel="eeqbc2025")

    # Unknown dispersion model
    with pytest.raises(ValueError, match="Unknown dispersion model"):
        DFTD(method="PBE", model="d99")

    # charges_key on charge-independent model (D3)
    with pytest.raises(
        (InputError, ValueError), match="does not use atomic partial charges"
    ):
        DFTD(method="PBE", model="d3", charges_key="q")

    # Unknown cutoff key
    with pytest.raises((InputError, ValueError), match="Unknown key"):
        DFTD(method="PBE", model="d4", realspace_cutoff={"bad_cutoff": 10.0})

    # Non-positive cutoff value
    with pytest.raises((InputError, ValueError), match="strictly positive"):
        DFTD(method="PBE", model="d4", realspace_cutoff={"disp2": -5.0})

    # Invalid device or dtype
    with pytest.raises(
        (InputError, ValueError),
        match="Invalid PyTorch device|Unsupported PyTorch device",
    ):
        DFTD(method="PBE", model="d4", device="opencl:0")

    with pytest.raises(
        (InputError, ValueError), match="Unsupported dtype|Unknown dtype"
    ):
        DFTD(method="PBE", model="d4", dtype=torch.int64)

    # Unexpected keyword argument in set() / __init__()
    with pytest.raises(
        (InputError, TypeError, ValueError), match="Unexpected keyword argument"
    ):
        DFTD(method="PBE", model="d4", cache_api=True)


def test_optional_ase_dependency_isolation() -> None:
    """Verify tad_dftd imports and runs without ASE using a deterministic import blocker."""
    run_ase_isolation_check()


@pytest.mark.parametrize(
    ("model", "method", "tweaks"),
    [
        ("d1", "BLYP", None),
        ("d2", "PBE", None),
        ("d3", "PBE", None),
        ("d3s", "BLYP", None),
        ("d4", "PBE", None),
        ("d4s", "PBE", None),
        (
            "d4srev",
            None,
            {"s6": 1.0, "s8": 0.9589, "a1": 0.3857, "a2": 4.8069, "s9": 1.0},
        ),
    ],
)
def test_all_seven_models_energy_and_forces_evaluation(
    model: str,
    method: str | None,
    tweaks: dict[str, float] | None,
) -> None:
    """Verify energy, per-atom energies, and forces for all 7 supported dispersion models."""
    atoms = molecule("H2O")
    orig_pos = atoms.get_positions().copy()

    atoms.calc = DFTD(method=method, model=model, params_tweaks=tweaks)
    energy = atoms.get_potential_energy()
    energies = atoms.get_potential_energies()
    forces = atoms.get_forces()

    assert isinstance(energy, float)
    assert energy < 0.0
    assert isinstance(energies, np.ndarray)
    assert energies.shape == (3,)
    torch.testing.assert_close(
        energy, float(energies.sum()), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        energy, atoms.calc.results["free_energy"], atol=1e-14, rtol=1e-14
    )

    assert isinstance(forces, np.ndarray)
    assert forces.shape == (3, 3)
    assert np.all(np.isfinite(forces))

    # Net translational force on an isolated molecule must vanish
    assert np.max(np.abs(forces.sum(axis=0))) < 1e-12

    # Input Atoms positions must not be mutated
    np.testing.assert_allclose(
        atoms.get_positions(), orig_pos, atol=0.0, rtol=0.0
    )


@pytest.mark.parametrize(
    ("model", "method", "tweaks", "invalid_z"),
    [
        ("d1", "BLYP", None, 11),
        ("d2", "PBE", None, 87),
        ("d3", "PBE", None, 104),
        ("d3s", "BLYP", None, 95),
        ("d4", "PBE", None, 119),
    ],
)
def test_element_range_validation(
    model: str,
    method: str | None,
    tweaks: dict[str, float] | None,
    invalid_z: int,
) -> None:
    """Verify element-range limits are enforced via the catalogue without duplication."""
    atoms = Atoms(
        numbers=[1, invalid_z],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    )
    atoms.calc = DFTD(method=method, model=model, params_tweaks=tweaks)
    with pytest.raises(ValueError, match="Unsupported|unsupported"):
        atoms.get_potential_energy()

    # Dummy Z=0 atom must also be rejected
    atoms_zero = Atoms(
        numbers=[0, 1],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )
    atoms_zero.calc = DFTD(method="PBE", model="d4")
    with pytest.raises(ValueError, match="Unsupported atomic number"):
        atoms_zero.get_potential_energy()


@pytest.mark.parametrize(
    ("model", "method", "damping_hint", "tweaks"),
    [
        ("d1", "BLYP", None, None),
        ("d2", "PBE", None, None),
        ("d3", "PBE", None, None),
        ("d3", "PBE", {"2b": "zero", "3b": "none"}, None),
        ("d3", "PBE", {"2b": "rational", "3b": "zero-avg"}, None),
        ("d3s", "BLYP", None, None),
        ("d4", "PBE", None, None),
        ("d4", "PBE", {"3b": "none"}, None),
        ("d4s", "PBE", None, None),
        (
            "d4srev",
            None,
            None,
            {"s6": 1.0, "s8": 0.9589, "a1": 0.3857, "a2": 4.8069, "s9": 1.0},
        ),
    ],
)
def test_direct_numerical_parity_with_native_dftd(
    model: str,
    method: str | None,
    damping_hint: dict[str, str] | None,
    tweaks: dict[str, float] | None,
) -> None:
    """Verify exact numerical parity between tad_dftd.ase.DFTD and native tad_dftd.dftd()."""
    atoms = molecule("CH3CH2OH")
    calc = DFTD(
        method=method,
        model=model,
        damping_hint=damping_hint,
        params_tweaks=tweaks,
    )
    atoms.calc = calc
    e_ase = atoms.get_potential_energy()
    es_ase = atoms.get_potential_energies()
    f_ase = atoms.get_forces()

    cfg = calc._resolved_config
    assert cfg is not None
    pos_bohr = (
        torch.tensor(atoms.get_positions(), dtype=torch.float64) / Bohr
    ).requires_grad_(True)
    numbers = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
    structure = Structure(
        numbers=numbers,
        positions=pos_bohr,
        charge=torch.tensor(0.0, dtype=torch.float64),
    )
    extra_kwargs: dict[str, Any] = {}
    if cfg.qmodel is not None:
        extra_kwargs["qmodel"] = cfg.qmodel

    es_native = dftd(
        structure,
        cfg.param,
        model=cfg.model_id,
        damping=cfg.damping,
        cutoff=cfg.cutoff,
        **extra_kwargs,
    )
    e_native = es_native.sum()
    grad_native = torch.autograd.grad(e_native, pos_bohr)[0]
    f_native = (-grad_native.detach().numpy()) * (Hartree / Bohr)

    torch.testing.assert_close(
        e_ase, float(e_native.item()) * Hartree, atol=1e-14, rtol=1e-14
    )
    np.testing.assert_allclose(
        es_ase, es_native.detach().numpy() * Hartree, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(f_ase, f_native, rtol=1e-13, atol=1e-13)


def test_fortran_dftd_ase_reference_parity() -> None:
    """Verify against independent Fortran grimme-lab/dftd python/dftd/test_ase.py reference values."""
    # 1. SCAN-D4 on methylenecyclopropane (energy + forces)
    atoms1 = molecule("methylenecyclopropane")
    atoms1.calc = DFTD4(method="SCAN")
    ref_forces1 = np.array(
        [
            [-7.90552684e-21, -1.15811595e-19, -2.80061133e-05],
            [+4.61502216e-20, +4.26735028e-04, +4.94269127e-04],
            [+2.28682834e-19, -4.26735028e-04, +4.94269127e-04],
            [+1.39725405e-20, -9.71924142e-20, -7.95205193e-04],
            [-1.08042249e-04, -8.23929519e-05, +2.31098749e-05],
            [+1.08042249e-04, -8.23929519e-05, +2.31098749e-05],
            [+1.08042249e-04, +8.23929519e-05, +2.31098749e-05],
            [-1.08042249e-04, +8.23929519e-05, +2.31098749e-05],
            [+1.07391220e-20, -4.98420762e-05, -1.28883224e-04],
            [+5.97028977e-21, +4.98420762e-05, -1.28883224e-04],
        ]
    )
    torch.testing.assert_close(
        atoms1.get_potential_energy(),
        -0.021665446836610567,
        atol=1e-9,
        rtol=0.0,
    )
    np.testing.assert_allclose(atoms1.get_forces(), ref_forces1, atol=1e-6)

    # 2. PBE-D4S on bicyclobutane (energy + forces)
    atoms2 = molecule("bicyclobutane")
    atoms2.calc = DFTD(method="PBE", model="d4s")
    ref_forces2 = np.array(
        [
            [-1.05900228e-18, -1.47186433e-03, -2.08505399e-03],
            [-8.94454333e-19, 1.47186433e-03, -2.08505399e-03],
            [-2.48990627e-03, -1.06729670e-18, 2.15375860e-03],
            [2.48990627e-03, -1.91047493e-19, 2.15375860e-03],
            [-4.33024525e-22, -2.06112648e-03, -6.95481292e-05],
            [2.47579260e-21, -2.26182709e-03, -5.56758674e-04],
            [3.90654502e-20, 2.06112648e-03, -6.95481292e-05],
            [4.57489295e-20, 2.26182709e-03, -5.56758674e-04],
            [-1.57814347e-03, 6.44754156e-19, 5.57602199e-04],
            [1.57814347e-03, 5.62735538e-19, 5.57602199e-04],
        ]
    )
    torch.testing.assert_close(
        atoms2.get_potential_energy(),
        -0.16377494406788423,
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(atoms2.get_forces(), ref_forces2, atol=1e-6)

    # 3. BLYP-D3S on OH2LiNi
    bohr_codata2018 = 0.529177210903
    atoms3 = Atoms(
        "OH2LiNi",
        positions=bohr_codata2018
        * np.array(
            [
                [+0.00000000000000, +0.00000000000000, -0.73578586109551],
                [+1.44183152868459, +0.00000000000000, +0.36789293054775],
                [-1.44183152868459, +0.00000000000000, +0.36789293054775],
                [+0.00000000000000, +0.00000000000000, +3.90000000000000],
                [+0.00000000000000, +5.00000000000000, +0.00000000000000],
            ]
        ),
    )
    atoms3.calc = DFTD(method="BLYP", model="d3s")
    torch.testing.assert_close(
        atoms3.get_potential_energy(),
        -1.0101127823439129e-02 * Hartree,
        atol=1e-9,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.sum(atoms3.get_forces(), axis=0), np.zeros(3), atol=1e-12
    )

    # 4. PBE-D4 without ATM (3b="none") on bicyclobutane
    atoms4 = molecule("bicyclobutane")
    atoms4.calc = DFTD(method="PBE", model="d4", damping_hint={"3b": "none"})
    torch.testing.assert_close(
        atoms4.get_potential_energy(),
        -0.15427642282371362,
        atol=1e-12,
        rtol=0.0,
    )

    # 5. TPSS-D4 on C2H6CHOH (energy + forces)
    atoms5 = molecule("C2H6CHOH")
    atoms5.calc = DFTD4(method="tpss")
    ref_forces5 = np.array(
        [
            [-8.27697238e-04, -1.74116189e-02, +9.50315402e-05],
            [-3.00615825e-04, +3.51410800e-04, -3.12339518e-03],
            [-9.55691674e-04, -4.05325537e-03, +7.33934018e-05],
            [+2.70525425e-04, -1.91784287e-03, -6.13796425e-04],
            [+1.56444473e-02, +5.71643192e-03, +6.29706049e-04],
            [-1.43399413e-02, +7.36397630e-03, +7.87584027e-04],
            [+4.41551907e-03, +4.04705396e-04, +1.42098826e-03],
            [-4.17670039e-03, +1.57923335e-03, +1.60488604e-03],
            [+4.66065256e-03, +7.97764912e-05, -3.60249901e-05],
            [-4.95386767e-03, +1.38115911e-03, -1.63079386e-05],
            [+5.36717422e-03, +2.78165913e-03, -4.68647341e-04],
            [-4.80380448e-03, +3.72436466e-03, -3.53417437e-04],
        ]
    )
    torch.testing.assert_close(
        atoms5.get_potential_energy(), -0.24206732765720423, atol=1e-8, rtol=0.0
    )
    np.testing.assert_allclose(atoms5.get_forces(), ref_forces5, atol=1e-6)

    # 6. PBE-D4 on H2O
    atoms6 = molecule("H2O")
    atoms6.calc = DFTD4(method="pbe")
    torch.testing.assert_close(
        atoms6.get_potential_energy(),
        -0.005358475432239303,
        atol=1e-10,
        rtol=0.0,
    )

    # 7. PBE-D3(BJ) on MB16-43-01 (from Fortran test_ase_dftd3_bj)
    atoms7 = Atoms(
        numbers=[11, 1, 8, 1, 9, 1, 1, 8, 7, 1, 1, 17, 5, 5, 7, 13],
        positions=(
            np.array(
                [
                    [-1.85528263484662, +3.58670515364616, -2.41763729306344],
                    [+4.40178023537845, +0.02338844412653, -4.95457749372945],
                    [-2.98706033463438, +4.76252065456814, +1.27043301573532],
                    [+0.79980886075526, +1.41103455609189, -5.04655321620119],
                    [-4.20647469409936, +1.84275767548460, +4.55038084858449],
                    [-3.54356121843970, -3.18835665176557, +1.46240021785588],
                    [+2.70032160109941, +1.06818452504054, -1.73234650374438],
                    [+3.73114088824361, -2.07001543363453, +2.23160937604731],
                    [-1.75306819230397, +0.35951417150421, +1.05323406177129],
                    [+5.41755788583825, -1.57881830078929, +1.75394002750038],
                    [-2.23462868255966, -2.13856505054269, +4.10922285746451],
                    [+1.01565866207568, -3.21952154552768, -3.36050963020778],
                    [+2.42119255723593, +0.26626435093114, -3.91862474360560],
                    [-3.02526098819107, +2.53667889095925, +2.31664984740423],
                    [-2.00438948664892, -2.29235136977220, +2.19782807357059],
                    [+1.12226554109716, -1.36942007032045, +0.48455055461782],
                ]
            )
            * Bohr
        ),
    )
    atoms7.calc = DFTD3(method="PBE")
    torch.testing.assert_close(
        atoms7.get_potential_energy(),
        -1.7882220155186028e-02 * Hartree,
        atol=1e-9,
        rtol=0.0,
    )

    # 8. RPBE-D3(0) on MB16-43-09 (from Fortran test_ase_dftd3_zero)
    atoms8 = Atoms(
        numbers=[1, 1, 1, 1, 3, 1, 6, 5, 1, 1, 14, 1, 17, 9, 1, 5],
        positions=(
            np.array(
                [
                    [+3.97360649552839, +1.71723751297383, -0.51862929250676],
                    [+0.16903666216522, +1.73154352333176, -0.40099024352959],
                    [-3.94463844105182, -1.24346369608005, +0.09565841726334],
                    [+2.21647168119803, +4.10625979391554, +2.61391340002321],
                    [-0.04488993380842, -2.16288302687041, +4.48488595610432],
                    [+3.52287141817194, -0.90500888687059, -5.00916337263077],
                    [+1.95336082370762, -0.83849036872324, -3.65515970516029],
                    [+2.05706981818495, +1.70095588601056, -2.06303335904159],
                    [-6.40097100472159, -1.71072935987273, +3.14621771036234],
                    [+2.04751538182937, -2.55691868000982, -2.49926722310562],
                    [+2.03251078714394, +1.35094356516468, +2.02150308748654],
                    [+0.20477572129201, -0.93291693232462, -4.76431390827476],
                    [-2.67673272939098, +1.40764602033672, +4.10347165469140],
                    [-2.75901984658887, -3.73954809548334, +3.19373273207227],
                    [+1.96938102642596, +3.74070925169244, -3.03185101883736],
                    [-4.32034786008576, -1.66533650719069, +2.28302516508337],
                ]
            )
            * Bohr
        ),
    )
    atoms8.calc = DFTD3(
        method="RPBE", damping_hint={"2b": "zero", "3b": "none"}
    )
    torch.testing.assert_close(
        atoms8.get_potential_energy(),
        -2.0178760785797962e-02 * Hartree,
        atol=1e-9,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("model", "method", "damping_hint"),
    [
        ("d3", "PBE", {"2b": "rational", "3b": "none"}),
        ("d3", "PBE", {"2b": "rational", "3b": "zero-avg"}),
        ("d3", "PBE", {"2b": "zero", "3b": "none"}),
        ("d3", "PBE", {"2b": "mzero", "3b": "none"}),
        ("d3", "PBE", {"2b": "optimizedpower", "3b": "none"}),
        ("d4", "PBE", {"2b": "rational", "3b": "zero-avg"}),
        ("d4", "PBE", {"2b": "rational", "3b": "none"}),
    ],
)
def test_molecular_forces_central_finite_differences(
    model: str,
    method: str,
    damping_hint: dict[str, str],
) -> None:
    """Compare analytical autograd forces against central finite differences of ASE energy."""
    atoms = molecule("H2O")

    # Perturb slightly to break exact symmetry so all force components are non-trivial
    pos0 = atoms.get_positions().copy()
    pos0[0] += np.array([0.02, -0.01, 0.03])
    pos0[1] += np.array([-0.01, 0.03, -0.02])
    atoms.set_positions(pos0)

    atoms.calc = DFTD(
        method=method,
        model=model,
        damping_hint=damping_hint,
        dtype=torch.float64,
    )
    f_analytic = atoms.get_forces().copy()

    eps = 1.0e-6
    f_num = np.zeros_like(f_analytic)
    for idx in range(len(atoms)):
        for alpha in range(3):
            pos_plus = pos0.copy()
            pos_plus[idx, alpha] += eps
            atoms.set_positions(pos_plus)
            e_plus = atoms.get_potential_energy()

            pos_minus = pos0.copy()
            pos_minus[idx, alpha] -= eps
            atoms.set_positions(pos_minus)
            e_minus = atoms.get_potential_energy()

            f_num[idx, alpha] = -(e_plus - e_minus) / (2.0 * eps)

    np.testing.assert_allclose(f_analytic, f_num, rtol=1e-7, atol=1e-8)


def test_dtype_and_gradient_contexts() -> None:
    """Verify float64/float32 execution and safe force evaluation under no_grad and inference_mode."""
    default_dtype_before = torch.get_default_dtype()

    atoms64 = molecule("H2O")
    atoms64.calc = DFTD(method="PBE", model="d4", dtype=torch.float64)
    e64 = atoms64.get_potential_energy()
    f64 = atoms64.get_forces()

    atoms32 = molecule("H2O")
    atoms32.calc = DFTD(method="PBE", model="d4", dtype=torch.float32)
    e32 = atoms32.get_potential_energy()
    f32 = atoms32.get_forces()

    torch.testing.assert_close(e32, e64, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(f32, f64, rtol=1e-4, atol=1e-5)
    assert torch.get_default_dtype() == default_dtype_before

    # Test under torch.no_grad()
    with torch.no_grad():
        assert not torch.is_grad_enabled()
        atoms_ng = molecule("H2O")
        atoms_ng.calc = DFTD(method="PBE", model="d4")
        e_ng = atoms_ng.get_potential_energy()
        f_ng = atoms_ng.get_forces()
        assert not torch.is_grad_enabled()

    torch.testing.assert_close(e_ng, e64, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f_ng, f64, rtol=1e-13, atol=1e-13)

    # Test under torch.inference_mode()
    with torch.inference_mode():
        assert torch.is_inference_mode_enabled()
        atoms_im = molecule("H2O")
        atoms_im.calc = DFTD(method="PBE", model="d4")
        e_im = atoms_im.get_potential_energy()
        f_im = atoms_im.get_forces()
        assert torch.is_inference_mode_enabled()

    torch.testing.assert_close(e_im, e64, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f_im, f64, rtol=1e-13, atol=1e-13)


def test_periodic_fortran_reference_parity_all_models() -> None:
    """Verify 1D/2D/3D periodic energies, forces, and 3D Voigt stress against Fortran libdftd.so references."""
    from .test_periodic_and_transforms import (
        _FORTRAN_PERIODIC_REFS,
        _fortran_ref_cell,
    )

    q_zero2 = np.zeros(2, dtype=np.float64)
    for pbc_key, pbc_flags in (
        ("1d", (True, False, False)),
        ("2d", (True, True, False)),
        ("3d", (True, True, True)),
    ):
        cell, cutoffs, params = _fortran_ref_cell(pbc_flags)
        assert cell.lattice is not None
        pos_ang = cell.positions.numpy() * Bohr
        lat_ang = cell.lattice.numpy() * Bohr
        nums = cell.numbers.numpy()
        vol_ang3 = abs(float(np.linalg.det(lat_ang)))

        for model_name in ("d1", "d2", "d3", "d3s", "d4", "d4s", "d4srev"):
            ref = _FORTRAN_PERIODIC_REFS[pbc_key][model_name]
            cut = cutoffs[model_name]
            p = params[model_name]

            atoms = Atoms(
                numbers=nums,
                positions=pos_ang,
                cell=lat_ang,
                pbc=pbc_flags,
            )
            charges_key: str | None = None
            if model_name in ("d4", "d4s", "d4srev") and pbc_key != "3d":
                atoms.set_array("q_ext", q_zero2.copy())
                charges_key = "q_ext"

            cut_ang = {
                "disp2": float(cut.disp2) * Bohr,
                "disp3": float(cut.disp3) * Bohr,
                "cn": float(cut.cn) * Bohr,
                "cn_eeq": float(cut.cn_eeq) * Bohr,
            }
            atoms.calc = DFTD(
                model=model_name,
                params_tweaks=p,
                realspace_cutoff=cut_ang,
                charges_key=charges_key,
            )

            e_ase = atoms.get_potential_energy()
            f_ase = atoms.get_forces()

            ref_e_ev = float(np.asarray(ref["energy"])) * Hartree
            ref_f0_ev_ang = -np.asarray(ref["grad0"], dtype=np.float64) * (
                Hartree / Bohr
            )
            torch.testing.assert_close(e_ase, ref_e_ev, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(
                f_ase[0], ref_f0_ev_ang, rtol=1e-11, atol=1e-11
            )

            if pbc_key == "3d":
                s_ase = atoms.get_stress()
                ref_sigma_3x3 = np.asarray(ref["sigma"], dtype=np.float64) * (
                    Hartree / vol_ang3
                )
                ref_voigt = np.asarray(
                    full_3x3_to_voigt_6_stress(ref_sigma_3x3), dtype=np.float64
                )
                assert s_ase.shape == (6,)
                np.testing.assert_allclose(
                    s_ase, ref_voigt, rtol=1e-11, atol=1e-11
                )

    # Also verify X23 3D molecular crystal references via ASE calculator
    cut_x23_d12 = {
        "cn": 30.0 * Bohr,
        "disp2": 60.0 * Bohr,
        "disp3": 15.0 * Bohr,
    }
    cut_x23_d3 = {"cn": 40.0 * Bohr, "disp2": 60.0 * Bohr, "disp3": 15.0 * Bohr}

    for dataset_name, model_name, method_name, hint, cut_dict, ref_eh in [
        ("ammonia", "d1", "PBE", None, cut_x23_d12, -2.1111064217077948e-02),
        ("ammonia", "d2", "PBE", None, cut_x23_d12, -2.9729958659375735e-02),
        ("acetic", "d3", "PBE", None, cut_x23_d3, -0.066727625533349),
        ("acetic", "d3s", "PBE", None, cut_x23_d3, -0.066728412990681),
        (
            "benzene",
            "d3",
            "BLYP",
            {"2b": "zero", "3b": "none"},
            cut_x23_d3,
            -0.16644876006925308,
        ),
    ]:
        s_x23 = get_structure("x23", dataset_name, dtype=torch.float64)
        assert s_x23.lattice is not None
        atoms_x23 = Atoms(
            numbers=s_x23.numbers.numpy(),
            positions=s_x23.positions.numpy() * Bohr,
            cell=s_x23.lattice.numpy() * Bohr,
            pbc=[True, True, True],
        )
        atoms_x23.calc = DFTD(
            method=method_name,
            model=model_name,
            damping_hint=hint,
            realspace_cutoff=cut_dict,
        )
        torch.testing.assert_close(
            atoms_x23.get_potential_energy(),
            ref_eh * Hartree,
            atol=1e-11,
            rtol=1e-11,
        )


@pytest.mark.parametrize("model_name", ["d3", "d4"])
def test_periodic_stress_central_finite_differences_and_virial_identity(
    model_name: str,
) -> None:
    """Compare analytical ASE 3D periodic Voigt stress against central finite differences under homogeneous strain."""
    numbers = [14, 8, 6, 1]
    positions_ang = (
        np.array(
            [
                [0.10, 0.20, 0.30],
                [2.40, 2.10, 1.90],
                [1.30, 3.60, 0.80],
                [3.70, 1.20, 3.80],
            ],
            dtype=np.float64,
        )
        * Bohr
    )
    cell_ang = (
        np.array(
            [
                [7.5, 0.2, 0.0],
                [0.1, 7.8, 0.1],
                [0.0, 0.1, 8.0],
            ],
            dtype=np.float64,
        )
        * Bohr
    )
    cut_ang = {
        "cn": 9.0 * Bohr,
        "disp2": 10.0 * Bohr,
        "disp3": 8.0 * Bohr,
        "width2": 2.0 * Bohr,
        "width3": 2.0 * Bohr,
        "cn_eeq": 9.0 * Bohr,
    }
    q_fixed = np.array([0.20, -0.25, 0.15, -0.10], dtype=np.float64)

    atoms = Atoms(
        numbers=numbers,
        positions=positions_ang.copy(),
        cell=cell_ang.copy(),
        pbc=[True, True, True],
    )
    charges_key: str | None = None
    if model_name == "d4":
        atoms.set_array("q_ext", q_fixed.copy())
        charges_key = "q_ext"

    calc = DFTD(
        method="PBE",
        model=model_name,
        damping_hint={"2b": "rational", "3b": "zero-avg"},
        realspace_cutoff=cut_ang,
        charges_key=charges_key,
    )
    atoms.calc = calc
    stress_voigt = atoms.get_stress().copy()
    forces_ase = atoms.get_forces().copy()
    assert stress_voigt.shape == (6,)

    # Verify agreement with (dE/dr)^T r + (dE/dL)^T L from native tad_dftd
    cfg = calc._resolved_config
    assert cfg is not None
    pos_t = (
        torch.tensor(positions_ang, dtype=torch.float64) / Bohr
    ).requires_grad_(True)
    lat_t = (torch.tensor(cell_ang, dtype=torch.float64) / Bohr).requires_grad_(
        True
    )
    s_native = Structure(
        numbers=torch.tensor(numbers, dtype=torch.long),
        positions=pos_t,
        lattice=lat_t,
        periodic=torch.tensor([True, True, True]),
    )
    extra_kw: dict[str, Any] = {}
    if model_name == "d4":
        extra_kw["q"] = torch.tensor(q_fixed, dtype=torch.float64)

    e_nat = dftd(
        s_native,
        cfg.param,
        model=cfg.model_id,
        damping=cfg.damping,
        cutoff=cfg.cutoff,
        **extra_kw,
    ).sum()
    g_pos, g_lat = torch.autograd.grad(e_nat, (pos_t, lat_t))
    virial_ident = (g_pos.T @ pos_t.detach() + g_lat.T @ lat_t.detach()).numpy()
    vol_ang3 = abs(float(np.linalg.det(cell_ang)))
    voigt_ident = np.asarray(
        full_3x3_to_voigt_6_stress(virial_ident * (Hartree / vol_ang3)),
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        stress_voigt, voigt_ident, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        forces_ase,
        -g_pos.detach().numpy() * (Hartree / Bohr),
        rtol=1e-13,
        atol=1e-13,
    )

    # Central finite differences over all 3x3 strain components (diagonal and off-diagonal)
    eps = 1.0e-6
    stress_3x3_fd = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for alpha in range(3):
        for beta in range(3):
            scale_p = eye3.copy()
            scale_p[alpha, beta] += eps
            atoms.set_positions(positions_ang @ scale_p.T)
            atoms.set_cell(cell_ang @ scale_p.T, scale_atoms=False)
            e_p = atoms.get_potential_energy()

            scale_m = eye3.copy()
            scale_m[alpha, beta] -= eps
            atoms.set_positions(positions_ang @ scale_m.T)
            atoms.set_cell(cell_ang @ scale_m.T, scale_atoms=False)
            e_m = atoms.get_potential_energy()

            stress_3x3_fd[alpha, beta] = (e_p - e_m) / (2.0 * eps * vol_ang3)

    stress_voigt_fd = np.asarray(
        full_3x3_to_voigt_6_stress(stress_3x3_fd), dtype=np.float64
    )

    # Check Voigt ordering explicitly: xx, yy, zz, yz, xz, xy
    torch.testing.assert_close(
        stress_voigt_fd[0], stress_3x3_fd[0, 0], atol=1e-12, rtol=1e-14
    )
    torch.testing.assert_close(
        stress_voigt_fd[1], stress_3x3_fd[1, 1], atol=1e-12, rtol=1e-14
    )
    torch.testing.assert_close(
        stress_voigt_fd[2], stress_3x3_fd[2, 2], atol=1e-12, rtol=1e-14
    )
    torch.testing.assert_close(
        stress_voigt_fd[3],
        0.5 * (stress_3x3_fd[1, 2] + stress_3x3_fd[2, 1]),
        atol=1e-12,
        rtol=1e-14,
    )
    torch.testing.assert_close(
        stress_voigt_fd[4],
        0.5 * (stress_3x3_fd[0, 2] + stress_3x3_fd[2, 0]),
        atol=1e-12,
        rtol=1e-14,
    )
    torch.testing.assert_close(
        stress_voigt_fd[5],
        0.5 * (stress_3x3_fd[0, 1] + stress_3x3_fd[1, 0]),
        atol=1e-12,
        rtol=1e-14,
    )

    np.testing.assert_allclose(
        stress_voigt, stress_voigt_fd, rtol=1e-6, atol=1e-8
    )


def test_stress_restrictions_and_errors() -> None:
    """Verify stress raises a clear error for 0D, 1D, 2D, degenerate 3D cells, and compute_stress=False."""
    # 0D molecular system
    mol = molecule("H2O")
    mol.calc = DFTD(method="PBE", model="d4")
    assert mol.get_potential_energy() < 0.0
    with pytest.raises(
        (PropertyNotImplementedError, ValueError), match="3D periodic"
    ):
        mol.get_stress()

    # 1D periodic system
    chain = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
        cell=[3.5, 10.0, 10.0],
        pbc=[True, False, False],
    )
    chain.calc = DFTD(method="PBE", model="d3")
    assert chain.get_potential_energy() < 0.0
    assert chain.get_forces().shape == (2, 3)
    with pytest.raises(
        (PropertyNotImplementedError, ValueError), match="3D periodic"
    ):
        chain.get_stress()

    # 2D periodic slab
    slab = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.2, 1.2, 0.0]],
        cell=[3.5, 3.5, 10.0],
        pbc=[True, True, False],
    )
    slab.calc = DFTD(method="PBE", model="d3")
    assert slab.get_potential_energy() < 0.0
    assert slab.get_forces().shape == (2, 3)
    with pytest.raises(
        (PropertyNotImplementedError, ValueError), match="3D periodic"
    ):
        slab.get_stress()

    # Degenerate 3D periodic cell (zero volume)
    degen = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
        cell=[[3.5, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 0.0, 3.5]],
        pbc=[True, True, True],
    )
    degen.calc = DFTD(method="PBE", model="d3")
    with pytest.raises(
        (PropertyNotImplementedError, ValueError),
        match="degenerate|zero volume",
    ):
        degen.get_stress()

    # 3D periodic cell with compute_stress=False
    cryst = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.2, 1.2, 1.2]],
        cell=[3.5, 3.5, 3.5],
        pbc=[True, True, True],
    )
    cryst.calc = DFTD(method="PBE", model="d3", compute_stress=False)
    assert "stress" not in cryst.calc.implemented_properties
    with pytest.raises(PropertyNotImplementedError):
        cryst.get_stress()


def test_charge_workflows_and_validation() -> None:
    """Verify automatic EEQ total charge, external charges_key, invalid arrays, and 1D/2D EEQ restrictions."""
    # 1. Molecular automatic EEQ: neutral vs nonzero charge vs initial_charges
    atoms_neutral = molecule("H2O")
    atoms_neutral.calc = DFTD(method="PBE", model="d4")
    e_neutral = atoms_neutral.get_potential_energy()

    atoms_cation = molecule("H2O")
    atoms_cation.calc = DFTD(method="PBE", model="d4", charge=1.0)
    e_cation = atoms_cation.get_potential_energy()
    assert abs(e_cation - e_neutral) > 1e-4

    # Initial charges sum to +1.0 when charge=None
    atoms_initq = molecule("H2O")
    atoms_initq.set_initial_charges([0.4, 0.3, 0.3])
    atoms_initq.calc = DFTD(method="PBE", model="d4")
    torch.testing.assert_close(
        atoms_initq.get_potential_energy(), e_cation, atol=1e-14, rtol=1e-14
    )

    # Explicit charge=0.0 overrides nonzero initial_charges
    atoms_override = molecule("H2O")
    atoms_override.set_initial_charges([0.4, 0.3, 0.3])
    atoms_override.calc = DFTD(method="PBE", model="d4", charge=0.0)
    torch.testing.assert_close(
        atoms_override.get_potential_energy(), e_neutral, atol=1e-14, rtol=1e-14
    )

    # 2. 3D periodic automatic EEQ
    cryst = Atoms(
        numbers=[14, 6],
        positions=[[0.0, 0.0, 0.0], [1.9, 1.9, 1.9]],
        cell=[[4.0, 0.1, 0.0], [0.1, 4.1, 0.0], [0.0, 0.1, 4.2]],
        pbc=[True, True, True],
    )
    cryst.calc = DFTD(
        method="PBE",
        model="d4",
        realspace_cutoff={
            "disp2": 10.0,
            "disp3": 8.0,
            "cn": 8.0,
            "cn_eeq": 8.0,
        },
    )
    assert cryst.get_potential_energy() < 0.0
    assert cryst.get_forces().shape == (2, 3)
    assert cryst.get_stress().shape == (6,)

    # 3. External partial charges via charges_key on 0D, 1D, 2D, and 3D
    q_custom = np.array([-0.55, 0.30, 0.25], dtype=np.float64)
    atoms_ext = molecule("H2O")
    atoms_ext.set_array("dftd_partial_charges", q_custom)
    atoms_ext.calc = DFTD(
        method="PBE",
        model="d4",
        charges_key="dftd_partial_charges",
    )
    e_ext = atoms_ext.get_potential_energy()
    f_ext = atoms_ext.get_forces()

    # Compare directly against native tad_dftd.dftd(..., q=q_custom)
    cfg = atoms_ext.calc._resolved_config
    assert cfg is not None
    pos_t = (
        torch.tensor(atoms_ext.get_positions(), dtype=torch.float64) / Bohr
    ).requires_grad_(True)
    s_ext = Structure(
        numbers=torch.tensor(atoms_ext.get_atomic_numbers(), dtype=torch.long),
        positions=pos_t,
        charge=torch.tensor(0.0, dtype=torch.float64),
    )
    e_nat_ext = dftd(
        s_ext,
        cfg.param,
        model="d4",
        damping=cfg.damping,
        cutoff=cfg.cutoff,
        q=torch.tensor(q_custom, dtype=torch.float64),
    ).sum()
    g_nat_ext = torch.autograd.grad(e_nat_ext, pos_t)[0]
    torch.testing.assert_close(
        e_ext, float(e_nat_ext.item()) * Hartree, atol=1e-14, rtol=1e-14
    )
    np.testing.assert_allclose(
        f_ext,
        -g_nat_ext.detach().numpy() * (Hartree / Bohr),
        rtol=1e-13,
        atol=1e-13,
    )

    # 4. Automatic 1D and 2D periodic EEQ is rejected, while external charges_key works
    for pbc_partial in ([True, False, False], [True, True, False]):
        partial_atoms = Atoms(
            numbers=[14, 6],
            positions=[[0.0, 0.0, 0.0], [1.9, 1.9, 0.5]],
            cell=[4.5, 4.5, 10.0],
            pbc=pbc_partial,
        )
        partial_atoms.calc = DFTD(
            method="PBE",
            model="d4",
            realspace_cutoff={
                "disp2": 10.0,
                "disp3": 8.0,
                "cn": 8.0,
                "cn_eeq": 8.0,
            },
        )
        with pytest.raises((NotImplementedError, ValueError), match="1D|2D|3D"):
            partial_atoms.get_potential_energy()

        # Supplying external charges makes 1D/2D D4 work
        partial_atoms.set_array(
            "q_ext", np.array([0.15, -0.15], dtype=np.float64)
        )
        partial_atoms.calc = DFTD(
            method="PBE",
            model="d4",
            charges_key="q_ext",
            realspace_cutoff={
                "disp2": 10.0,
                "disp3": 8.0,
                "cn": 8.0,
                "cn_eeq": 8.0,
            },
        )
        assert partial_atoms.get_potential_energy() < 0.0
        assert partial_atoms.get_forces().shape == (2, 3)

    # 5. Invalid external charge arrays raise clear ValueErrors
    atoms_missing = molecule("H2O")
    atoms_missing.calc = DFTD(method="PBE", model="d4", charges_key="missing_q")
    with pytest.raises(ValueError, match="not found in 'atoms.arrays'"):
        atoms_missing.get_potential_energy()

    atoms_badshape = molecule("H2O")
    atoms_badshape.set_array("bad_q", np.zeros((3, 2), dtype=np.float64))
    atoms_badshape.calc = DFTD(method="PBE", model="d4", charges_key="bad_q")
    with pytest.raises(ValueError, match="1D shape"):
        atoms_badshape.get_potential_energy()

    atoms_baddtype = molecule("H2O")
    atoms_baddtype.set_array("bool_q", np.array([True, False, True]))
    atoms_baddtype.calc = DFTD(method="PBE", model="d4", charges_key="bool_q")
    with pytest.raises(ValueError, match="real numeric dtype"):
        atoms_baddtype.get_potential_energy()

    atoms_nan = molecule("H2O")
    atoms_nan.set_array("nan_q", np.array([0.0, np.nan, 0.0], dtype=np.float64))
    atoms_nan.calc = DFTD(method="PBE", model="d4", charges_key="nan_q")
    with pytest.raises(ValueError, match="non-finite"):
        atoms_nan.get_potential_energy()


def test_ase_lifecycle_parameter_set_and_defensive_copies() -> None:
    """Verify parameter updates via .set() and defensive copying of mutable mappings."""
    atoms = molecule("H2O")
    tweaks = {"s6": 1.0, "s8": 0.9, "a1": 0.4, "a2": 4.5, "s9": 1.0}
    hint = {"2b": "rational", "3b": "zero_d4"}
    cut = {"disp2": 30.0, "disp3": 20.0, "cn": 16.0, "cn_eeq": 20.0}

    calc = DFTD(
        model="d4",
        params_tweaks=tweaks,
        damping_hint=hint,
        realspace_cutoff=cut,
    )
    atoms.calc = calc
    e0 = atoms.get_potential_energy()

    # Mutating the caller's dicts after construction must NOT affect internal state
    tweaks["s8"] = 99.0
    hint["3b"] = "none"
    cut["disp2"] = 1.0
    torch.testing.assert_close(
        calc.parameters["params_tweaks"]["s8"], 0.9, atol=1e-12, rtol=1e-6
    )
    assert calc.parameters["damping_hint"]["3b"] == "zero_d4"
    torch.testing.assert_close(
        calc.parameters["realspace_cutoff"]["disp2"],
        30.0,
        atol=1e-12,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        atoms.get_potential_energy(), e0, atol=1e-15, rtol=1e-15
    )

    # Updating method and model via .set() clears results and recomputes
    calc.set(method="PBE", model="d3", params_tweaks=None, damping_hint=None)
    assert calc.results == {}
    e_d3_pbe = atoms.get_potential_energy()
    assert not math.isclose(e_d3_pbe, e0, rel_tol=1e-4, abs_tol=1e-12)

    # Updating method changes energy
    calc.set(method="B3LYP")
    assert calc.results == {}
    e_d3_b3lyp = atoms.get_potential_energy()
    assert not math.isclose(e_d3_b3lyp, e_d3_pbe, rel_tol=1e-4, abs_tol=1e-12)

    # Updating damping_hint to zero damping changes energy
    calc.set(method="PBE", damping_hint={"2b": "zero"})
    assert calc.results == {}
    e_d3_zero = atoms.get_potential_energy()
    assert not math.isclose(e_d3_zero, e_d3_pbe, rel_tol=1e-4, abs_tol=1e-12)

    # Updating params_tweaks changes energy
    calc.set(damping_hint={"2b": "rational"}, params_tweaks={"s8": 2.5})
    assert calc.results == {}
    e_d3_tweaked = atoms.get_potential_energy()
    assert not math.isclose(e_d3_tweaked, e_d3_pbe, rel_tol=1e-4, abs_tol=1e-12)

    # Updating realspace_cutoff changes energy when cutoff is shorter than bond distance
    calc.set(params_tweaks=None, realspace_cutoff={"disp2": 0.5})
    assert calc.results == {}
    torch.testing.assert_close(
        atoms.get_potential_energy(), 0.0, atol=1e-12, rtol=0.0
    )

    # Updating model to d4 and changing charge, charges_key, dtype, compute_stress
    calc.set(
        model="d4",
        method="PBE",
        realspace_cutoff=None,
        charge=0.0,
    )
    e_d4_q0 = atoms.get_potential_energy()
    calc.set(charge=1.0)
    assert calc.results == {}
    e_d4_q1 = atoms.get_potential_energy()
    assert not math.isclose(e_d4_q1, e_d4_q0, rel_tol=1e-4, abs_tol=1e-12)

    atoms.set_array("ext_q", np.array([-0.5, 0.25, 0.25], dtype=np.float64))
    calc.set(charge=None, charges_key="ext_q")
    assert calc.results == {}
    e_d4_ext = atoms.get_potential_energy()
    assert not math.isclose(e_d4_ext, e_d4_q0, rel_tol=1e-4, abs_tol=1e-12)

    calc.set(dtype=torch.float32)
    assert calc.results == {}
    e_d4_f32 = atoms.get_potential_energy()
    torch.testing.assert_close(e_d4_f32, e_d4_ext, atol=1e-5, rtol=1e-5)

    calc.set(dtype=torch.float64, compute_stress=False)
    assert "stress" not in calc.implemented_properties
    calc.set(compute_stress=True)
    assert "stress" in calc.implemented_properties


def test_ase_lifecycle_geometry_and_charge_array_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify cache invalidation on geometry changes, initial_charges changes, and
    both set_array() and in-place mutation of atoms.arrays[charges_key].
    """
    import tad_dftd.ase as ase_mod

    call_count = 0
    orig_calc_fn = ase_mod._calculate_energy_and_derivatives

    def counting_calc(
        atoms: Atoms, cfg: Any, properties: set[str]
    ) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return orig_calc_fn(atoms, cfg, properties)

    monkeypatch.setattr(
        ase_mod, "_calculate_energy_and_derivatives", counting_calc
    )

    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=[True, True, True],
    )
    atoms.set_array("q_custom", np.array([-0.8, 0.4, 0.4], dtype=np.float64))
    calc = DFTD(
        method="PBE",
        model="d4",
        charges_key="q_custom",
        realspace_cutoff={
            "disp2": 10.0,
            "disp3": 8.0,
            "cn": 8.0,
            "cn_eeq": 8.0,
        },
    )
    atoms.calc = calc

    # 1. First get_potential_energy() evaluates energy
    e1 = atoms.get_potential_energy()
    assert call_count == 1
    assert "energy" in calc.results
    assert "forces" not in calc.results
    assert "stress" not in calc.results

    # 2. Repeated get_potential_energy() hits ASE cache without re-evaluating
    e1_cached = atoms.get_potential_energy()
    assert call_count == 1
    assert e1_cached == e1

    # 3. Calling get_forces() after get_potential_energy() computes forces and preserves energy
    f1 = atoms.get_forces()
    assert call_count == 2
    assert f1.shape == (3, 3)
    assert "energy" in calc.results and "forces" in calc.results
    assert atoms.get_forces() is not f1  # ASE returns a copy
    assert call_count == 2

    # 4. Calling get_stress() after get_forces() computes stress and preserves both energy and forces
    s1 = atoms.get_stress()
    assert call_count == 3
    assert s1.shape == (6,)
    assert "energy" in calc.results
    assert "forces" in calc.results
    assert "stress" in calc.results
    _ = atoms.get_potential_energy()
    _ = atoms.get_forces()
    _ = atoms.get_stress()
    assert call_count == 3

    # 5. Replacing atoms.arrays[charges_key] via set_array invalidates cache
    atoms.set_array("q_custom", np.array([0.2, -0.1, -0.1], dtype=np.float64))
    assert "arrays:q_custom" in calc.check_state(atoms)
    e2 = atoms.get_potential_energy()
    assert call_count == 4
    assert not math.isclose(e2, e1, rel_tol=1e-4, abs_tol=1e-12)

    # 6. In-place mutation of atoms.arrays[charges_key][i] also invalidates cache!
    atoms.arrays["q_custom"][0] = -0.9
    atoms.arrays["q_custom"][1] = 0.45
    atoms.arrays["q_custom"][2] = 0.45
    assert "arrays:q_custom" in calc.check_state(atoms)
    e3 = atoms.get_potential_energy()
    assert call_count == 5
    assert not math.isclose(e3, e2, rel_tol=1e-4, abs_tol=1e-12)

    # 7. Standard ASE geometry changes: positions, cell, numbers, pbc, initial_charges
    atoms.positions[1, 0] += 0.08
    e4 = atoms.get_potential_energy()
    assert call_count == 6
    assert not math.isclose(e4, e3, rel_tol=1e-4, abs_tol=1e-12)

    atoms.set_cell([6.3, 6.3, 6.3], scale_atoms=True)
    e5 = atoms.get_potential_energy()
    assert call_count == 7
    assert not math.isclose(e5, e4, rel_tol=1e-4, abs_tol=1e-12)

    atoms.numbers[0] = 16  # O -> S
    e6 = atoms.get_potential_energy()
    assert call_count == 8
    assert not math.isclose(e6, e5, rel_tol=1e-4, abs_tol=1e-12)

    atoms.set_pbc([False, False, False])
    e7 = atoms.get_potential_energy()
    assert call_count == 9
    assert not math.isclose(e7, e6, rel_tol=1e-4, abs_tol=1e-12)

    # Switch to automatic EEQ (charges_key=None) and verify initial_charges invalidation
    calc.set(charges_key=None)
    e8 = atoms.get_potential_energy()
    assert call_count == 10
    atoms.set_initial_charges([1.0, 0.0, 0.0])
    e9 = atoms.get_potential_energy()
    assert call_count == 11
    assert not math.isclose(e9, e8, rel_tol=1e-4, abs_tol=1e-12)


def test_ase_lifecycle_isolation_copy_and_repeated_updates() -> None:
    """
    Verify two calculator instances do not share mutable state, Atoms.copy()
    independence, and 30 successive geometry updates without leaked tensors.
    """
    atoms1 = molecule("H2O")
    atoms2 = molecule("CH4")

    calc1 = DFTD(method="PBE", model="d4")
    calc2 = DFTD(method="B3LYP", model="d3")
    atoms1.calc = calc1
    atoms2.calc = calc2

    e1 = atoms1.get_potential_energy()
    e2 = atoms2.get_potential_energy()
    calc2.set(compute_stress=False)
    assert "stress" in calc1.implemented_properties
    assert "stress" not in calc2.implemented_properties
    assert calc1.parameters["method"] == "PBE"
    assert calc2.parameters["method"] == "B3LYP"
    torch.testing.assert_close(
        atoms1.get_potential_energy(), e1, atol=1e-15, rtol=1e-15
    )
    torch.testing.assert_close(
        atoms2.get_potential_energy(), e2, atol=1e-15, rtol=1e-15
    )

    # Atoms.copy() creates an independent Atoms object with calc=None
    atoms1_copy = atoms1.copy()
    assert atoms1_copy.calc is None
    atoms1_copy.positions[0, 0] += 0.5
    torch.testing.assert_close(
        atoms1.get_potential_energy(), e1, atol=1e-15, rtol=1e-15
    )

    # 30 successive geometry updates do not retain tensors or autograd graphs
    traj_atoms = molecule("H2O")
    traj_calc = DFTD(method="PBE", model="d4")
    traj_atoms.calc = traj_calc

    energies: list[float] = []
    for step in range(30):
        traj_atoms.positions[1, 0] += 0.005
        e_step = traj_atoms.get_potential_energy()
        f_step = traj_atoms.get_forces()
        energies.append(e_step)
        assert isinstance(e_step, float)
        assert isinstance(f_step, np.ndarray)
        for val in traj_calc.results.values():
            assert not isinstance(val, torch.Tensor)
            assert not hasattr(val, "grad_fn")

    assert len(set(round(val, 10) for val in energies)) == 30


def test_ase_workflows_sum_calculator_and_optimization() -> None:
    """
    Verify SumCalculator([EMT(), DFTD(...)]), DFTD(...).add_calculator(EMT()),
    and BFGS geometry optimization using EMT() + DFTD(method="PBE", model="d4").
    """
    from ase.calculators.emt import EMT  # type: ignore[import-untyped]
    from ase.calculators.mixing import (  # type: ignore[import-untyped]
        SumCalculator,
    )
    from ase.optimize import BFGS  # type: ignore[import-untyped]

    atoms_base = molecule("H2O")
    atoms_base.positions[1, 0] += 0.12

    atoms_emt = atoms_base.copy()
    atoms_emt.calc = EMT()
    e_emt = atoms_emt.get_potential_energy()
    f_emt = atoms_emt.get_forces()

    atoms_d4 = atoms_base.copy()
    atoms_d4.calc = DFTD(method="PBE", model="d4")
    e_d4 = atoms_d4.get_potential_energy()
    f_d4 = atoms_d4.get_forces()

    # 1. SumCalculator([EMT(), DFTD(...)])
    atoms_sum = atoms_base.copy()
    atoms_sum.calc = SumCalculator([EMT(), DFTD(method="PBE", model="d4")])
    e_sum = atoms_sum.get_potential_energy()
    f_sum = atoms_sum.get_forces()
    torch.testing.assert_close(e_sum, e_emt + e_d4, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f_sum, f_emt + f_d4, rtol=1e-13, atol=1e-13)

    # 2. DFTD(...).add_calculator(EMT())
    atoms_add = atoms_base.copy()
    atoms_add.calc = DFTD(method="PBE", model="d4").add_calculator(EMT())
    torch.testing.assert_close(
        atoms_add.get_potential_energy(), e_sum, atol=1e-14, rtol=1e-14
    )
    np.testing.assert_allclose(
        atoms_add.get_forces(), f_sum, rtol=1e-13, atol=1e-13
    )

    # 3. Short BFGS geometry optimization on a distorted H2O molecule
    opt_atoms = atoms_base.copy()
    opt_atoms.calc = SumCalculator([EMT(), DFTD(method="PBE", model="d4")])
    e_initial = opt_atoms.get_potential_energy()
    fmax_initial = float(np.max(np.linalg.norm(opt_atoms.get_forces(), axis=1)))
    assert fmax_initial > 0.2

    opt = BFGS(opt_atoms, logfile=None)
    converged = opt.run(fmax=0.02, steps=40)
    e_final = opt_atoms.get_potential_energy()
    fmax_final = float(np.max(np.linalg.norm(opt_atoms.get_forces(), axis=1)))

    assert converged
    assert e_final < e_initial
    assert fmax_final <= 0.02


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device not available in this environment",
)
def test_ase_cuda_device_parity() -> None:
    """Verify CPU and CUDA dispersion energy, forces, and stress parity when CUDA is available."""
    atoms_cpu = Atoms(
        numbers=[14, 6],
        positions=[[0.0, 0.0, 0.0], [1.9, 1.9, 1.9]],
        cell=[4.5, 4.5, 4.5],
        pbc=[True, True, True],
    )
    atoms_cuda = atoms_cpu.copy()
    cut = {"disp2": 10.0, "disp3": 8.0, "cn": 8.0, "cn_eeq": 8.0}

    atoms_cpu.calc = DFTD(
        method="PBE", model="d4", realspace_cutoff=cut, device="cpu"
    )
    atoms_cuda.calc = DFTD(
        method="PBE", model="d4", realspace_cutoff=cut, device="cuda"
    )

    torch.testing.assert_close(
        atoms_cuda.get_potential_energy(),
        atoms_cpu.get_potential_energy(),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        atoms_cuda.get_forces(), atoms_cpu.get_forces(), rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        atoms_cuda.get_stress(), atoms_cpu.get_stress(), rtol=1e-11, atol=1e-11
    )


def test_transactional_set_and_init_rollback() -> None:
    """
    Verify A1-F.2: failed DFTD.set() and DFTD.__init__() calls are transactional
    and never leave calculator parameters, resolved config, results, or atoms.calc
    in a partially mutated or inconsistent state.
    """
    # 1. Failed constructor with atoms=... must not leave atoms.calc attached
    atoms_init = molecule("H2O")
    assert atoms_init.calc is None
    with pytest.raises((InputError, ValueError)):
        DFTD(atoms=atoms_init, method="nonexistent-functional", model="d4")

    assert atoms_init.calc is None

    # 2. Attached calculator: verify failed set() calls preserve all state
    atoms = molecule("H2O")
    calc = DFTD(method="PBE", model="d4")
    atoms.calc = calc
    old_energy = atoms.get_potential_energy()
    old_forces = atoms.get_forces().copy()
    old_params = dict(calc.parameters)
    old_config = calc._resolved_config
    old_impl_props = list(calc.implemented_properties)

    invalid_updates: list[
        tuple[
            dict[str, Any],
            type[BaseException] | tuple[type[BaseException], ...],
        ]
    ] = [
        ({"method": "nonexistent-functional"}, (InputError, ValueError)),
        ({"realspace_cutoff": {"disp2": -1.0}}, (InputError, ValueError)),
        (
            {"model": "d3", "charges_key": "external_q"},
            (InputError, ValueError),
        ),
        ({"dtype": torch.int64}, (InputError, ValueError)),
        ({"device": "opencl:0"}, (InputError, ValueError)),
        ({"model": "d5"}, NotImplementedError),
        ({"qmodel": "eeqbc"}, NotImplementedError),
        ({"unexpected_kwarg": 123}, (InputError, TypeError, ValueError)),
        (
            {"compute_stress": False, "method": "nonexistent-functional"},
            (InputError, ValueError),
        ),
    ]

    for bad_kwargs, expected_exc in invalid_updates:
        with pytest.raises(expected_exc):
            calc.set(**bad_kwargs)

        assert calc.parameters == old_params
        assert calc._resolved_config is old_config
        assert calc.implemented_properties == old_impl_props
        assert "energy" in calc.results
        assert "forces" in calc.results
        torch.testing.assert_close(
            atoms.get_potential_energy(), old_energy, atol=1e-15, rtol=1e-15
        )
        np.testing.assert_allclose(
            atoms.get_forces(), old_forces, rtol=0.0, atol=0.0
        )

    # 3. Subsequent valid set() succeeds and updates results cleanly
    calc.set(method="B3LYP")
    assert calc.parameters["method"] == "B3LYP"
    assert calc.results == {}
    new_energy = atoms.get_potential_energy()
    assert not math.isclose(new_energy, old_energy, rel_tol=1e-4, abs_tol=1e-12)

    # 4. Standalone calculator (not attached to Atoms)
    standalone = DFTD(method="PBE", model="d3")
    standalone_params = dict(standalone.parameters)
    standalone_config = standalone._resolved_config
    with pytest.raises((InputError, ValueError)):
        standalone.set(method="invalid-method", damping_hint={"2b": "zero"})

    assert standalone.parameters == standalone_params
    assert standalone._resolved_config is standalone_config


def test_failure_path_cache_consistency_scenarios(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify A1-F.3: cache consistency across Scenarios A, B, C, D, and E.
    """
    # Scenario A — Valid energy, then invalid stress on a 0D molecular system
    atoms_a = molecule("H2O")
    calc_a = DFTD(method="PBE", model="d4")
    atoms_a.calc = calc_a
    e0 = atoms_a.get_potential_energy()
    assert "energy" in calc_a.results
    with pytest.raises(
        (PropertyNotImplementedError, ValueError), match="3D periodic"
    ):
        atoms_a.get_stress()

    assert "stress" not in calc_a.results
    torch.testing.assert_close(
        atoms_a.get_potential_energy(), e0, atol=1e-15, rtol=1e-15
    )
    f0 = atoms_a.get_forces()
    assert f0.shape == (3, 3)
    assert "stress" not in calc_a.results

    # Scenario B — Valid energy with external charges, then invalid external charge array
    atoms_b = molecule("H2O")
    q_valid = np.array([-0.8, 0.4, 0.4], dtype=np.float64)
    atoms_b.set_array("q", q_valid.copy())
    calc_b = DFTD(method="PBE", model="d4", charges_key="q")
    atoms_b.calc = calc_b
    e_valid = atoms_b.get_potential_energy()
    assert "energy" in calc_b.results

    # Replace with NaN charge array -> must raise ValueError and clear stale results
    atoms_b.set_array("q", np.array([0.0, np.nan, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="non-finite"):
        atoms_b.get_potential_energy()

    assert calc_b.results == {}

    # Replace with wrong-shape charge array -> must raise ValueError and keep results empty
    atoms_b.arrays["q"] = np.zeros((3, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="1D shape"):
        atoms_b.get_potential_energy()

    assert calc_b.results == {}

    # Restore valid charge array -> calculation succeeds and matches original energy
    atoms_b.arrays["q"] = q_valid.copy()
    torch.testing.assert_close(
        atoms_b.get_potential_energy(), e_valid, atol=1e-15, rtol=1e-15
    )

    # Scenario C — Missing charge array followed by recovery
    atoms_c = molecule("H2O")
    calc_c = DFTD(method="PBE", model="d4", charges_key="missing")
    atoms_c.calc = calc_c
    with pytest.raises(ValueError, match="not found in 'atoms.arrays'"):
        atoms_c.get_potential_energy()

    assert calc_c.results == {}

    atoms_c.set_array("missing", q_valid.copy())
    torch.testing.assert_close(
        atoms_c.get_potential_energy(), e_valid, atol=1e-15, rtol=1e-15
    )

    # Scenario D — Failed configuration update after valid calculation
    atoms_d = molecule("H2O")
    calc_d = DFTD(method="PBE", model="d4")
    atoms_d.calc = calc_d
    e_d = atoms_d.get_potential_energy()
    with pytest.raises((InputError, ValueError)):
        calc_d.set(method="invalid")

    torch.testing.assert_close(
        atoms_d.get_potential_energy(), e_d, atol=1e-15, rtol=1e-15
    )

    # Scenario E — Incremental property requests on a 3D periodic cell
    import tad_dftd.ase as ase_mod

    eval_calls = 0
    orig_fn = ase_mod._calculate_energy_and_derivatives

    def spy_eval(
        atoms_arg: Atoms, cfg_arg: Any, props_arg: set[str]
    ) -> dict[str, Any]:
        nonlocal eval_calls
        eval_calls += 1
        return orig_fn(atoms_arg, cfg_arg, props_arg)

    monkeypatch.setattr(ase_mod, "_calculate_energy_and_derivatives", spy_eval)

    atoms_e = Atoms(
        numbers=[14, 6],
        positions=[[0.0, 0.0, 0.0], [1.9, 1.9, 1.9]],
        cell=[4.5, 4.5, 4.5],
        pbc=[True, True, True],
    )
    calc_e = DFTD(
        method="PBE",
        model="d4",
        realspace_cutoff={
            "disp2": 10.0,
            "disp3": 8.0,
            "cn": 8.0,
            "cn_eeq": 8.0,
        },
    )
    atoms_e.calc = calc_e

    e_step1 = atoms_e.get_potential_energy()
    assert eval_calls == 1
    assert set(calc_e.results) == {"energy", "energies", "free_energy"}

    f_step2 = atoms_e.get_forces()
    assert eval_calls == 2
    assert set(calc_e.results) == {
        "energy",
        "energies",
        "free_energy",
        "forces",
    }

    s_step3 = atoms_e.get_stress()
    assert eval_calls == 3
    assert set(calc_e.results) == {
        "energy",
        "energies",
        "free_energy",
        "forces",
        "stress",
    }

    # Cached hits when geometry is unchanged
    torch.testing.assert_close(
        atoms_e.get_potential_energy(), e_step1, atol=1e-15, rtol=1e-15
    )
    np.testing.assert_allclose(
        atoms_e.get_forces(), f_step2, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        atoms_e.get_stress(), s_step3, rtol=0.0, atol=0.0
    )
    assert eval_calls == 3

    # Full invalidation when cell or positions change
    atoms_e.set_cell([4.6, 4.6, 4.6], scale_atoms=True)
    e_new = atoms_e.get_potential_energy()
    assert eval_calls == 4
    assert not math.isclose(e_new, e_step1, rel_tol=1e-4, abs_tol=1e-12)
    assert "forces" not in calc_e.results
    assert "stress" not in calc_e.results


def test_ase_integer_model_id_dispatch_and_validation() -> None:
    """
    Verify A1-F.5: integer model IDs (10, 20, 30, 31, 40, 41, 42) work through
    DFTD, 50 raises NotImplementedError, and invalid integer/boolean IDs fail.
    """
    atoms = molecule("H2O")
    tweaks_d4srev = {
        "s6": 1.0,
        "s8": 0.9589,
        "a1": 0.3857,
        "a2": 4.8069,
        "s9": 1.0,
    }
    cases: list[tuple[int, str, str | None, dict[str, float] | None]] = [
        (10, "d1", "BLYP", None),
        (20, "d2", "PBE", None),
        (30, "d3", "PBE", None),
        (31, "d3s", "BLYP", None),
        (40, "d4", "PBE", None),
        (41, "d4s", "PBE", None),
        (42, "d4srev", None, tweaks_d4srev),
    ]
    for int_id, str_name, method_name, tweaks in cases:
        atoms_int = atoms.copy()
        atoms_str = atoms.copy()
        atoms_int.calc = DFTD(
            method=method_name, model=int_id, params_tweaks=tweaks
        )
        atoms_str.calc = DFTD(
            method=method_name, model=str_name, params_tweaks=tweaks
        )
        torch.testing.assert_close(
            atoms_int.get_potential_energy(),
            atoms_str.get_potential_energy(),
            atol=1e-15,
            rtol=1e-15,
        )
        np.testing.assert_allclose(
            atoms_int.get_forces(), atoms_str.get_forces(), rtol=0.0, atol=0.0
        )

    # Excluded D5 (50) raises NotImplementedError
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        DFTD(method="PBE", model=50)

    # Invalid integer IDs (1..7, 0, -1, 99) raise ValueError
    for bad_int in (1, 2, 3, 4, 5, 6, 7, 0, -1, 99):
        with pytest.raises(ValueError, match="Unknown dispersion model"):
            DFTD(method="PBE", model=bad_int)

    # Booleans must be rejected even though bool subclasses int
    for bad_bool in (True, False):
        with pytest.raises(
            TypeError, match="Boolean value|Invalid dispersion model type"
        ):
            DFTD(method="PBE", model=bad_bool)


def test_no_silent_configuration_substitutions_audit() -> None:
    """
    Verify A1-F.6: zero-valued parameter tweaks are never treated as falsy/missing,
    and invalid method/qmodel/cutoff/parameter values fail loudly.
    """
    atoms = molecule("bicyclobutane")

    # 1. s9=0.0 explicitly disables 3B and differs from full 2B+3B D4 evaluation
    calc_s9_zero = DFTD(
        method="PBE",
        model="d4",
        params_tweaks={"s9": 0.0},
    )
    assert calc_s9_zero._resolved_config is not None
    assert calc_s9_zero._resolved_config.damping.three is None
    assert float(calc_s9_zero._resolved_config.param.s9) == 0.0  # type: ignore[arg-type]
    atoms.calc = calc_s9_zero
    e_s9_zero = atoms.get_potential_energy()

    calc_full = DFTD(method="PBE", model="d4")
    atoms.calc = calc_full
    e_full = atoms.get_potential_energy()
    assert abs(e_s9_zero - e_full) > 1e-5

    # 2. s6=0.0, s8=0.0, s9=0.0 yields identically zero dispersion energy and forces
    calc_all_zero = DFTD(
        method="PBE",
        model="d4",
        params_tweaks={"s6": 0.0, "s8": 0.0, "s9": 0.0},
    )
    atoms.calc = calc_all_zero
    torch.testing.assert_close(
        atoms.get_potential_energy(), 0.0, atol=1e-15, rtol=0.0
    )
    np.testing.assert_allclose(
        atoms.get_forces(), np.zeros((len(atoms), 3)), atol=1e-15
    )

    # 3. qmodel="gfn2" or "gxtb" without external charges_key must raise an error, not silently run EEQ
    for ext_qmodel in ("gfn2", 2):
        with pytest.raises((InputError, ValueError), match="charges_key"):
            DFTD(method="PBE", model="d4", qmodel=ext_qmodel)

    for ext_qmodel in ("gxtb", 4):
        with pytest.raises((InputError, ValueError), match="charges_key"):
            DFTD(
                model="d4srev",
                params_tweaks={
                    "s6": 1.0,
                    "s8": 0.9,
                    "a1": 0.4,
                    "a2": 4.5,
                    "s9": 1.0,
                },
                qmodel=ext_qmodel,
            )

    # Integer ID 3 is EEQBC -> raises NotImplementedError
    with pytest.raises(
        NotImplementedError, match="not supported in this release"
    ):
        DFTD(method="PBE", model="d4", qmodel=3)

    # 4. Empty or whitespace-only method must raise an error
    for empty_method in ("", "   "):
        with pytest.raises((InputError, ValueError), match="non-empty"):
            DFTD(method=empty_method, model="d4")

    # 5. None values inside params_tweaks or realspace_cutoff must raise an error
    with pytest.raises(
        (InputError, TypeError, ValueError), match="real number|numeric"
    ):
        DFTD(method="PBE", model="d4", params_tweaks={"s8": None})

    with pytest.raises(
        (InputError, TypeError, ValueError), match="real number|numeric"
    ):
        DFTD(method="PBE", model="d4", realspace_cutoff={"disp2": None})


def test_stateful_damping_and_mutable_param_cache_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify A1-G.1: built-in stateless damping retains normal ASE caching while
    stateful/custom damping subclasses and in-place mutated DampingParam tensors
    never return stale cached energies or forces.
    """
    import tad_dftd.ase as ase_mod

    call_count = 0
    orig_calc_fn = ase_mod._calculate_energy_and_derivatives

    def counting_calc(
        atoms_arg: Atoms, cfg_arg: Any, props_arg: set[str]
    ) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return orig_calc_fn(atoms_arg, cfg_arg, props_arg)

    monkeypatch.setattr(
        ase_mod, "_calculate_energy_and_derivatives", counting_calc
    )

    atoms = molecule("H2O")
    pos_bohr = (
        torch.tensor(atoms.get_positions(), dtype=torch.float64) / Bohr
    ).detach()
    numbers = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)

    def eval_direct(
        calc_obj: DFTD, target_atoms: Atoms = atoms
    ) -> tuple[float, np.ndarray]:
        cfg = calc_obj._resolved_config
        assert cfg is not None
        pos_g = (
            torch.tensor(target_atoms.get_positions(), dtype=torch.float64)
            / Bohr
        ).requires_grad_(True)
        numbers = torch.tensor(
            target_atoms.get_atomic_numbers(), dtype=torch.long
        )
        struct = Structure(
            numbers=numbers,
            positions=pos_g,
            charge=torch.tensor(0.0, dtype=torch.float64),
        )
        extra_kw: dict[str, Any] = {}
        if cfg.qmodel is not None:
            extra_kw["qmodel"] = cfg.qmodel

        e_t = dftd(
            struct,
            cfg.param,
            model=cfg.model_id,
            damping=cfg.damping,
            cutoff=cfg.cutoff,
            **extra_kw,
        ).sum()
        (g_t,) = torch.autograd.grad(e_t, pos_g)
        return (
            float(e_t.item()) * Hartree,
            (-g_t.detach().numpy()) * (Hartree / Bohr),
        )

    # 1. Built-in stateless damping (string-named and explicit instances) retains normal ASE caching
    for hint_builtin in (
        {"2b": "rational", "3b": "none"},
        {"2b": RationalTwoBody(), "3b": "none"},
        Damping(two=RationalTwoBody(), three=ZeroThreeBodyD3()),
    ):
        call_count = 0
        calc_bi = DFTD(method="PBE", model="d3", damping_hint=hint_builtin)
        assert calc_bi._resolved_config is not None
        assert calc_bi._resolved_config.cacheable_damping is True
        atoms.calc = calc_bi
        e_bi = atoms.get_potential_energy()
        assert call_count == 1
        assert atoms.get_potential_energy() == e_bi
        assert calc_bi.get_potential_energy() == e_bi
        assert call_count == 1
        f_bi = atoms.get_forces()
        assert call_count == 2
        np.testing.assert_allclose(atoms.get_forces(), f_bi, rtol=0.0, atol=0.0)
        assert call_count == 2

    # 1b. Built-in damping object that dynamically acquires state after construction transitions to non-cacheable
    builtin_dyn = RationalTwoBody()
    calc_dyn = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": builtin_dyn, "3b": "none"},
    )
    assert calc_dyn._resolved_config is not None
    assert calc_dyn._resolved_config.cacheable_damping is True
    atoms.calc = calc_dyn
    call_count = 0
    e_dyn = atoms.get_potential_energy()
    assert call_count == 1
    assert atoms.get_potential_energy() == e_dyn
    assert call_count == 1
    builtin_dyn.dynamic_state = 2.0  # type: ignore[attr-defined]
    assert calc_dyn._resolved_config.cacheable_damping is False
    assert "damping_state" in calc_dyn.check_state(atoms)
    assert atoms.get_potential_energy() == e_dyn
    assert call_count == 2

    # 2, 3, 4, 5. Stateful 2B damping subclass: preserves identity, matches direct dftd(),
    # never returns stale energy/forces on in-place state change, and set(damping_hint=same_instance) resets
    class _ScaledRationalTwoBody(RationalTwoBody):
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.scale * super().__call__(*args, **kwargs)

    damping_2b = _ScaledRationalTwoBody(scale=1.0)
    calc_2b = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": damping_2b, "3b": "none"},
    )
    assert calc_2b._resolved_config is not None
    assert calc_2b._resolved_config.damping.two is damping_2b
    assert calc_2b._resolved_config.cacheable_damping is False
    atoms.calc = calc_2b

    e1 = atoms.get_potential_energy()
    f1 = atoms.get_forces()
    e1_ref, f1_ref = eval_direct(calc_2b)
    torch.testing.assert_close(e1, e1_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f1, f1_ref, rtol=1e-13, atol=1e-13)

    # Mutate damping_2b.scale in place without calling calc.set()
    damping_2b.scale = 2.0
    e2 = atoms.get_potential_energy()
    f2 = atoms.get_forces()
    e2_ref, f2_ref = eval_direct(calc_2b)
    assert abs(e2 - e1) > 5.0e-3
    torch.testing.assert_close(e2, 2.0 * e1, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(e2, e2_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f2, 2.0 * f1, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f2, f2_ref, rtol=1e-13, atol=1e-13)

    # Also verify calc.get_potential_energy() (without explicit atoms argument) does not return stale energy
    damping_2b.scale = 0.5
    e_half = calc_2b.get_potential_energy()
    torch.testing.assert_close(e_half, 0.5 * e1, atol=1e-14, rtol=1e-14)

    # 5. Explicit calc.set(damping_hint=same_instance) invalidates results
    damping_2b.scale = 1.75
    changed = calc_2b.set(damping_hint={"2b": damping_2b, "3b": "none"})
    assert "damping_hint" in changed
    assert calc_2b.results == {}
    torch.testing.assert_close(
        atoms.get_potential_energy(), 1.75 * e1, atol=1e-14, rtol=1e-14
    )

    # 6. Stateful 3B damping subclass and full Damping container containing custom instances
    class _ScaledZeroThreeBodyD3(ZeroThreeBodyD3):
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.scale * super().__call__(*args, **kwargs)

    atoms_3b = molecule("bicyclobutane")
    damping_3b = _ScaledZeroThreeBodyD3(scale=1.0)
    calc_3b = DFTD(
        method="PBE",
        model="d3",
        damping_hint={"2b": "rational", "3b": damping_3b},
    )
    assert calc_3b._resolved_config is not None
    assert calc_3b._resolved_config.damping.three is damping_3b
    assert calc_3b._resolved_config.cacheable_damping is False
    atoms_3b.calc = calc_3b

    e3_1 = atoms_3b.get_potential_energy()
    f3_1 = atoms_3b.get_forces()
    e3_1_ref, f3_1_ref = eval_direct(calc_3b, atoms_3b)
    torch.testing.assert_close(e3_1, e3_1_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f3_1, f3_1_ref, rtol=1e-13, atol=1e-13)

    # Mutate 3B scale so 3B contribution changes energy and forces significantly
    damping_3b.scale = 50.0
    e3_2 = atoms_3b.get_potential_energy()
    f3_2 = atoms_3b.get_forces()
    e3_2_ref, f3_2_ref = eval_direct(calc_3b, atoms_3b)
    assert abs(e3_2 - e3_1) > 1.0e-3
    torch.testing.assert_close(e3_2, e3_2_ref, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f3_2, f3_2_ref, rtol=1e-13, atol=1e-13)

    # Full Damping container with custom instances
    damping_2b.scale = 1.0
    damping_3b.scale = 1.0
    damp_container = Damping(two=damping_2b, three=damping_3b)
    calc_cont = DFTD(method="PBE", model="d3", damping_hint=damp_container)
    assert calc_cont._resolved_config is not None
    assert calc_cont._resolved_config.damping is damp_container
    assert calc_cont._resolved_config.cacheable_damping is False
    atoms.calc = calc_cont
    ec_1 = atoms.get_potential_energy()
    damping_2b.scale = 2.5
    ec_2 = atoms.get_potential_energy()
    ec_2_ref, _ = eval_direct(calc_cont)
    assert abs(ec_2 - ec_1) > 5.0e-3
    torch.testing.assert_close(ec_2, ec_2_ref, atol=1e-14, rtol=1e-14)
    assert "damping_hint" in calc_cont.set(damping_hint=damp_container)
    assert calc_cont.results == {}

    # Direct DampingParam input with in-place tensor modification
    s8_tensor = torch.tensor(0.7875, dtype=torch.float64)
    dparam_in = DampingParam(
        s6=torch.tensor(1.0, dtype=torch.float64),
        s8=s8_tensor,
        a1=torch.tensor(0.4289, dtype=torch.float64),
        a2=torch.tensor(4.4407, dtype=torch.float64),
    )
    calc_dp = DFTD(model="d3", params_tweaks=dparam_in)
    atoms.calc = calc_dp
    call_count = 0
    edp_1 = atoms.get_potential_energy()
    assert call_count == 1

    # Unchanged DampingParam hits cache
    assert atoms.get_potential_energy() == edp_1
    assert call_count == 1

    # In-place tensor modification on dparam_in.s8 invalidates cache and updates energy
    s8_tensor.fill_(2.5)
    edp_2 = atoms.get_potential_energy()
    edp_2_ref, _ = eval_direct(calc_dp)
    assert call_count == 2
    assert abs(edp_2 - edp_1) > 1.0e-3
    torch.testing.assert_close(edp_2, edp_2_ref, atol=1e-14, rtol=1e-14)

    # In-place mutation to NaN fails loudly and clears stale results
    s8_tensor.fill_(float("nan"))
    with pytest.raises((InputError, ValueError), match="finite"):
        atoms.get_potential_energy()

    assert calc_dp.results == {}

    # 7. Native PyTorch autograd behavior is completely unaffected
    damping_2b.scale = 1.3
    pos_grad = pos_bohr.clone().requires_grad_(True)
    p_native = param.get_params("PBE", model="d3", dtype=torch.float64)

    def native_energy_fn(p_pos: torch.Tensor) -> torch.Tensor:
        mol_t = Structure(numbers=numbers, positions=p_pos)
        return dftd(
            mol_t,
            p_native,
            model="d3",
            damping=Damping(two=damping_2b, three=None),
        ).sum()

    e_val = native_energy_fn(pos_grad)
    (g1,) = torch.autograd.grad(e_val, pos_grad, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), pos_grad)
    assert torch.isfinite(e_val)
    assert g1.shape == (3, 3) and torch.isfinite(g1).all()
    assert g2.shape == (3, 3) and torch.isfinite(g2).all()
