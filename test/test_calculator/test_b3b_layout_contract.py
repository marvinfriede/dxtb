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
"""Layout ownership, PyTree conversion, and transform contracts for 1D System(Node)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tad_mctc.exceptions import DeviceError, DtypeError
from tad_mctc.tree import Node, child, stack
from torch.func import jacfwd, jacrev, jvp, vmap
from torch.utils import _pytree
from torch.utils._python_dispatch import TorchDispatchMode

from dxtb import GFN0_XTB, GFN1_XTB, GFN2_XTB, Calculator, labels
from dxtb._src.basis.indexhelper import IndexHelper
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.singlepoint import _interaction_cache, singlepoint
from dxtb._src.components.classicals import (
    IES,
    Classical,
    DispersionD3,
    DispersionD4,
    Halogen,
    Repulsion,
    ShortRangeBond,
)
from dxtb._src.components.classicals.dispersion import new_dispersion
from dxtb._src.components.classicals.dispersion.d3 import dispersion_d3_energy
from dxtb._src.components.classicals.dispersion.d4 import dispersion_d4_energy
from dxtb._src.components.classicals.halogen import halogen_energy
from dxtb._src.components.classicals.ies import ies_energy
from dxtb._src.components.classicals.repulsion import repulsion_energy
from dxtb._src.components.classicals.shortrangebond import (
    short_range_bond_energy,
)
from dxtb._src.components.interactions.coulomb import ES2, ES3
from dxtb._src.integral.driver.pytorch import build_overlap
from dxtb._src.param import ParamModule
from dxtb._src.scf import iterator as scf_iterator
from dxtb._src.scf.data import InteractionEntry
from dxtb.config import Config, ConfigSCF

from ..molecules import mols
from ..utils import scf_options


class _MapCloneCounter(TorchDispatchMode):
    def __init__(self, maps: tuple[torch.Tensor, ...]) -> None:
        self.maps = maps
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func == torch.ops.aten.clone.default
            and args
            and any(args[0] is value for value in self.maps)
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


def _model(dtype: torch.dtype = torch.float64) -> Model:
    config = Config.create(
        int_driver=labels.INTDRIVER_PYTORCH,
        differentiation="unrolled",
        maxiter=6,
        fermi_etemp=0.0,
    )
    return Model(par=ParamModule(GFN1_XTB, dtype=dtype), config=config)


def test_single_system_node_ownership_and_packed_mode_rejection() -> None:
    """System is a single-molecule 1D Node; packed modes are rejected by Model.setup."""
    numbers = torch.tensor([1, 1])
    model = _model()

    single = model.setup(numbers, batch_mode=0)
    assert isinstance(single, System)
    assert isinstance(single, Node)
    assert single.batch_mode == 0
    assert not hasattr(single, "exact_core")
    assert single.dtype is torch.float64
    assert single.term(Repulsion) is not None
    assert type(single.term(Repulsion).setup).__name__ == "RepulsionSetup"
    assert single.classical_cache is not single.classical_cache
    assert single.classical_cache["Repulsion"] is single.term(Repulsion).setup
    assert single.integral_setup is not None
    assert not hasattr(single.integral_setup, "index")
    assert not hasattr(single.integral_setup.backend, "index")
    assert "ihelp" in single._child_names
    assert [term.label for term in single.classical_terms] == [
        component.label for component in single.classicals.components
    ]
    assert [term.label for term in single.interaction_terms] == [
        component.label for component in single.interactions.components
    ]
    assert single.term(ES2).setup is not None
    assert single.term(ES3).setup is not None

    packed_numbers = torch.tensor([[1, 1], [1, 1]])
    for mode in (1, 2):
        with pytest.raises(ValueError, match="1D"):
            model.setup(packed_numbers, batch_mode=mode)


@pytest.mark.parametrize(
    ("method", "method_label"),
    [
        (GFN0_XTB, labels.GFN0_XTB),
        (GFN1_XTB, labels.GFN1_XTB),
        (GFN2_XTB, labels.GFN2_XTB),
    ],
    ids=["gfn0", "gfn1", "gfn2"],
)
def test_classical_terms_evaluate_through_their_components(
    method: object,
    method_label: int,
) -> None:
    """Classical terms keep their order and match the energy functions."""
    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    model = Model(
        par=ParamModule(method, dtype=torch.float64),
        config=Config.create(
            method=method_label,
            int_driver=labels.INTDRIVER_PYTORCH,
            exclude="scf",
        ),
    )
    system = model.setup(numbers)
    assert [term.label for term in system.classical_terms] == [
        component.label for component in system.classicals.components
    ]
    charge = torch.zeros(1, dtype=positions.dtype, device=positions.device)
    functions = {
        DispersionD3: lambda s: dispersion_d3_energy(s, positions),
        DispersionD4: lambda s: dispersion_d4_energy(s, positions, charge),
        Halogen: lambda s: halogen_energy(s, positions),
        IES: lambda s: ies_energy(s, positions, charge),
        Repulsion: lambda s: repulsion_energy(s, positions),
        ShortRangeBond: lambda s: short_range_bond_energy(s, positions),
    }
    actual = system.singlepoint(positions, chrg=charge)
    assert [label for label, _ in actual.classical] == [
        term.label for term in system.classical_terms
    ]
    for term, (_, energy) in zip(system.classical_terms, actual.classical):
        expected = functions[type(term.component)](term.setup)
        torch.testing.assert_close(energy, expected)


@pytest.mark.parametrize(
    ("method", "method_label"),
    [(GFN1_XTB, labels.GFN1_XTB), (GFN2_XTB, labels.GFN2_XTB)],
    ids=["gfn1", "gfn2"],
)
def test_interaction_descriptors_feed_functional_preparation(
    method: object, method_label: int
) -> None:
    """Interaction descriptors supply functional SCF entry tuples directly."""
    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    system = Model(
        par=ParamModule(method, dtype=torch.float64),
        config=Config.create(
            method=method_label,
            int_driver=labels.INTDRIVER_PYTORCH,
        ),
    ).setup(numbers)
    data = _interaction_cache(system, positions)
    entries = tuple(
        InteractionEntry(component=comp, cache=data[comp.label])
        for comp in system.interactions.components
    )
    assert tuple(e.component.label for e in entries) == tuple(
        term.label for term in system.interaction_terms
    )


def test_additional_and_custom_classicals_keep_global_result_order() -> None:
    """Descriptor-built terms and custom Classical subclasses retain list ordering."""

    class ClassicalExtension(Classical):
        scale: torch.Tensor = child(
            default_factory=lambda: torch.tensor(0.125, dtype=torch.float64)
        )

        def get_cache(self, numbers, ihelp=None, **kwargs):
            _ = (numbers, ihelp, kwargs)
            return self.scale

        def get_energy(self, positions, cache, **kwargs):
            _ = kwargs
            return (
                torch.ones(positions.shape[-2], dtype=positions.dtype) * cache
            )

    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    par = ParamModule(GFN1_XTB, dtype=torch.float64)
    extra = new_dispersion(numbers, par, dtype=torch.float64)
    assert type(extra) is DispersionD3
    extra = extra.replace(label="D3:extra")
    extension = ClassicalExtension()
    system = Model(
        par=par,
        config=Config.create(
            method=labels.GFN1_XTB,
            int_driver=labels.INTDRIVER_PYTORCH,
            exclude="scf",
        ),
        classical=(extra, extension),
    ).setup(numbers)
    actual = system.singlepoint(positions)
    assert [label for label, _ in actual.classical] == [
        component.label for component in system.classicals.components
    ]


@pytest.mark.parametrize(
    "method,method_label",
    [
        (GFN0_XTB, labels.GFN0_XTB),
        (GFN1_XTB, labels.GFN1_XTB),
        (GFN2_XTB, labels.GFN2_XTB),
    ],
    ids=["gfn0", "gfn1", "gfn2"],
)
def test_dtype_and_calculator_type_on_empty_setup(
    method: object, method_label: int
) -> None:
    """No-integral setups preserve explicit setup dtype and Calculator.type."""
    config = Config.create(method=method_label, exclude=("all",), int_level=0)
    system = Model(
        par=ParamModule(method, dtype=torch.float64),
        config=config,
        auto_int_level=False,
    ).setup(
        torch.tensor([1, 1]),
        dd={"device": torch.device("cpu"), "dtype": torch.float32},
    )
    assert system.h0_setup is None
    assert system.integral_setup is None
    assert system.dtype is torch.float32
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float32
    )
    assert system.singlepoint(positions).energy.dtype == torch.float32
    with pytest.raises(DtypeError, match="Dtype mismatch"):
        system.singlepoint(positions.to(torch.float64))
    with pytest.raises(DeviceError, match="Device mismatch"):
        system.singlepoint(positions.to(device="meta"))

    calc = Calculator(
        torch.tensor([1, 1]),
        GFN1_XTB,
        opts={"exclude": "all", "int_level": 0, "verbosity": 0},
        dtype=torch.float64,
        auto_int_level=False,
    )
    assert calc.system.dtype is torch.float64
    calc.type(torch.float32)
    assert calc.system.dtype is torch.float32
    assert calc.system.singlepoint(positions).energy.dtype is torch.float32


@pytest.mark.parametrize(
    "method,method_label,molecule",
    [
        (GFN0_XTB, labels.GFN0_XTB, "SiH4"),
        (GFN1_XTB, labels.GFN1_XTB, "H2"),
        (GFN2_XTB, labels.GFN2_XTB, "H2O"),
    ],
    ids=["gfn0-SiH4", "gfn1-H2", "gfn2-H2O"],
)
def test_captured_index_maps_and_zero_clones_during_singlepoint(
    monkeypatch: pytest.MonkeyPatch,
    method: object,
    method_label: int,
    molecule: str,
) -> None:
    """System reuses its captured IndexHelper in SCF without cloning or rebuilding."""
    numbers = mols[molecule]["numbers"].to(device="cpu")
    positions = mols[molecule]["positions"].to(
        device="cpu", dtype=torch.float64
    )
    config = Config.create(
        method=method_label, int_driver=labels.INTDRIVER_PYTORCH
    )
    system = Model(
        par=ParamModule(method, dtype=torch.float64), config=config
    ).setup(numbers)
    assert system.integral_setup is not None
    assert system.integral_setup.pytorch is not None
    assert system.h0_setup is not None
    assert system.h0_setup.ihelp is system.ihelp
    assert not hasattr(system.integral_setup, "index")
    assert not hasattr(system.integral_setup.pytorch, "index")

    expected_index = system.ihelp
    original = scf_iterator.setup_scf_inputs_core
    constructions = 0
    prepared = []
    original_init = IndexHelper.__init__

    def count_init(self, *args, **kwargs):
        nonlocal constructions
        constructions += 1
        original_init(self, *args, **kwargs)

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        prepared.append(result)
        return result

    monkeypatch.setattr(scf_iterator, "setup_scf_inputs_core", record)
    monkeypatch.setattr(IndexHelper, "__init__", count_init)
    clone_counter = _MapCloneCounter(
        (system.ihelp.shells_to_atom, system.ihelp.orbitals_to_shell)
    )
    with clone_counter:
        system.singlepoint(positions)
    assert len(prepared) == 1
    assert prepared[0].index is expected_index
    assert constructions == 0
    assert clone_counter.count == 0


def test_implicit_singlepoint_reuses_captured_scf_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implicit SCF singlepoint reuses the captured IndexHelper."""
    system = _model().setup(torch.tensor([1, 1]))
    scf_cfg = ConfigSCF.create(
        method=system.config.scf.method,
        differentiation="implicit",
        **scf_options("linear"),
        maxiter=100,
        x_atol=1.0e-12,
        x_atol_max=1.0e-12,
    )
    system = system.replace(config=replace(system.config, scf=scf_cfg))
    original = scf_iterator.setup_scf_inputs_core
    prepared = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        prepared.append(result)
        return result

    monkeypatch.setattr(scf_iterator, "setup_scf_inputs_core", record)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    result = singlepoint(system, positions)
    assert result.converged is not None and bool(result.converged)
    assert len(prepared) == 1
    assert prepared[0].index is system.ihelp


def test_singlepoint_does_not_regather_param_module_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Captured System evaluation does not query ParamModule tables."""
    system = _model().setup(torch.tensor([1, 1]))
    positions_a = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64
    )
    positions_b = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]], dtype=torch.float64
    )
    calls = []
    original_get = ParamModule.get
    original_get_elem_param = ParamModule.get_elem_param

    def record_get(self, *args, **kwargs):
        calls.append(("get", args))
        return original_get(self, *args, **kwargs)

    def record_get_elem_param(self, *args, **kwargs):
        calls.append(("get_elem_param", args))
        return original_get_elem_param(self, *args, **kwargs)

    monkeypatch.setattr(ParamModule, "get", record_get)
    monkeypatch.setattr(ParamModule, "get_elem_param", record_get_elem_param)
    system.singlepoint(positions_a)
    system.singlepoint(positions_b)
    assert calls == []


def test_overlap_and_singlepoint_history_independence() -> None:
    """Captured setup supports A/B/A reuse and pure torch.func transforms."""
    par = ParamModule(GFN1_XTB, dtype=torch.float64)
    par.set_differentiable("element.H.slater")
    system = Model(
        par=par,
        config=Config.create(
            int_driver=labels.INTDRIVER_PYTORCH,
            differentiation="unrolled",
            maxiter=6,
            fermi_etemp=0.0,
        ),
    ).setup(torch.tensor([1, 1]))
    assert system.integral_setup is not None
    setup = system.integral_setup.pytorch
    assert setup is not None
    parameter = par.get("element.H.slater")

    a = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=torch.float64)
    b = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]], dtype=torch.float64)

    def evaluate(geometry: torch.Tensor) -> torch.Tensor:
        return build_overlap(setup, geometry)

    overlap_a = evaluate(a)
    evaluate(b)
    torch.testing.assert_close(evaluate(a), overlap_a)

    direction = torch.ones_like(a) * 0.1
    tangent = jvp(evaluate, (a,), (direction,))[1]
    forward = jacfwd(evaluate)(a)
    reverse = jacrev(evaluate)(a)
    torch.testing.assert_close(forward, reverse)
    torch.testing.assert_close(
        tangent, torch.einsum("ijab,ab->ij", forward, direction)
    )
    torch.testing.assert_close(
        vmap(evaluate)(torch.stack((a, b))),
        torch.stack((evaluate(a), evaluate(b))),
    )
    (parameter_gradient,) = torch.autograd.grad(
        evaluate(a).square().sum(), parameter
    )
    assert torch.isfinite(parameter_gradient).all()
    assert torch.count_nonzero(parameter_gradient) > 0

    first = system.singlepoint(a)
    system.singlepoint(b)
    last = system.singlepoint(a)
    torch.testing.assert_close(first.energy, last.energy)


def test_system_node_stacking_and_descriptor_conversion() -> None:
    """System(Node) supports PyTree unflatten, homogeneous stacking, and Node.to."""
    model = _model()
    no_int = Model(
        par=model.par,
        config=Config.create(
            method=labels.GFN1_XTB, exclude=("all",), int_level=0
        ),
        auto_int_level=False,
    ).setup(torch.tensor([1, 1]))
    leaves, spec = _pytree.tree_flatten(no_int)
    rebuilt = _pytree.tree_unflatten(leaves, spec)
    assert rebuilt.integral_setup is None
    assert rebuilt.h0_setup is None

    c2 = model.setup(torch.tensor([6, 6]))
    n2 = model.setup(torch.tensor([7, 7]))
    h2 = model.setup(torch.tensor([1, 1]))
    stacked = stack((c2, n2))
    assert stacked.numbers.shape == (2, 2)
    with pytest.raises(ValueError, match="different structure"):
        stack((h2, c2))

    water = Model(
        par=ParamModule(GFN2_XTB, dtype=torch.float64),
        config=Config.create(
            method=labels.GFN2_XTB,
            int_driver=labels.INTDRIVER_PYTORCH,
        ),
    ).setup(torch.tensor([8, 1, 1]))
    converted = water.to(dtype=torch.float32)
    assert converted.dtype == torch.float32
    assert converted.numbers.dtype == water.numbers.dtype
    assert (
        converted.ihelp.atom_to_unique.dtype == water.ihelp.atom_to_unique.dtype
    )
