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
"""``H0Setup(Node)`` schema, PyTree, and transform parity tests."""

from __future__ import annotations

import pytest
import torch
from tad_mctc.ncoord import cn_d3, cn_gfn2
from tad_mctc.tree import Node, stack
from torch.func import jacfwd, jacrev, jvp, vmap
from torch.utils._pytree import tree_flatten, tree_unflatten

from dxtb import (
    GFN0_XTB,
    GFN1_XTB,
    GFN2_XTB,
    Calculator,
    IndexHelper,
    ParamModule,
    labels,
)
from dxtb._src import xtb as xtb_module
from dxtb._src.xtb import GFN0H0Setup, H0Setup, build_hcore, setup_h0

from .samples import samples

_METHODS = {
    "gfn0": GFN0_XTB,
    "gfn1": GFN1_XTB,
    "gfn2": GFN2_XTB,
}


def _setup_fixture(method: str, sample: str = "H2O"):
    numbers = samples[sample]["numbers"].to(device="cpu")
    positions = samples[sample]["positions"].to(
        device="cpu", dtype=torch.float64
    )
    par = ParamModule(
        _METHODS[method].model_copy(deep=True),
        device=positions.device,
        dtype=positions.dtype,
    )
    ihelp = IndexHelper.from_numbers(numbers, par)
    return numbers, positions, par, ihelp, setup_h0(numbers, par, ihelp)


def _eye(size: int, positions: torch.Tensor) -> torch.Tensor:
    return torch.eye(size, device=positions.device, dtype=positions.dtype)


def _assert_close(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("method", ["gfn0", "gfn1", "gfn2"])
def test_h0_setup_node_schema_roundtrip_dtype_device_and_stack(
    method: str,
) -> None:
    """H0Setup(Node) exposes all setup tensors and preserves structural dtypes."""
    _, _, _, _, core = _setup_fixture(method)
    setup_type = GFN0H0Setup if method == "gfn0" else H0Setup
    assert type(core) is setup_type
    assert isinstance(core, Node)
    expected_cn = {"gfn0": None, "gfn1": cn_d3, "gfn2": cn_gfn2}[method]
    if expected_cn is None:
        assert core.cn is None
    else:
        assert type(core.cn) is type(expected_cn)

    leaves, spec = tree_flatten(core)
    rebuilt = tree_unflatten(leaves, spec)
    assert type(rebuilt) is setup_type
    if isinstance(core, GFN0H0Setup):
        assert isinstance(core.cn_cutoff, float)
        assert rebuilt.cn_cutoff == core.cn_cutoff

    names = [
        "numbers",
        "unique",
        "hscale",
        "kcn",
        "kpair",
        "refocc",
        "selfenergy",
        "shpoly",
        "valence",
        "en",
        "enscale",
        "rad",
    ]
    if isinstance(core, GFN0H0Setup):
        names += [
            "kq",
            "kqat",
            "h0rad",
            "kdiff",
            "enshell",
            "enscale4",
            "cn_radii",
            "cn_max",
            "cn_kcn",
        ]
    for name in names:
        tensor = getattr(core, name)
        assert any(leaf is tensor for leaf in leaves), name

    converted = core.to(dtype=torch.float32)
    assert converted.numbers.dtype == core.numbers.dtype
    assert converted.unique.dtype == core.unique.dtype
    assert converted.valence.dtype == core.valence.dtype
    assert converted.hscale.dtype == torch.float32
    assert converted.refocc.dtype == torch.float32
    assert core.hscale.dtype == torch.float64
    if isinstance(core, GFN0H0Setup):
        assert converted.eeq_model is not core.eeq_model
        assert converted.eeq_model.chi.dtype == torch.float32

    meta = core.to(device="meta")
    assert meta.numbers.device.type == "meta"
    assert meta.hscale.device.type == "meta"
    stacked = stack((core, core))
    assert type(stacked) is setup_type
    assert stacked.numbers.shape[0] == 2
    assert stacked.hscale.shape[0] == 2


@pytest.mark.parametrize("method", ["gfn0", "gfn1", "gfn2"])
def test_h0_geometry_parameter_and_transform_parity(method: str) -> None:
    """H0Setup(Node) retains parameter graphs and composes with jvp/jacfwd/jacrev/vmap."""
    numbers, positions, par, ihelp, _ = _setup_fixture(method, "H2")
    for parameter in par.parameters():
        if parameter.is_floating_point():
            parameter.requires_grad_(True)
    core = setup_h0(numbers, par, ihelp)
    overlap = _eye(ihelp.nao, positions) + 0.03 * (
        torch.ones((ihelp.nao, ihelp.nao), dtype=positions.dtype)
        - _eye(ihelp.nao, positions)
    )
    charge = torch.tensor(0.2, dtype=positions.dtype, requires_grad=True)
    charge_arg = charge if method == "gfn0" else None

    def objective(geometry: torch.Tensor) -> torch.Tensor:
        hcore, refocc = build_hcore(core, geometry, overlap, charge=charge_arg)
        return hcore.square().sum() + refocc.square().sum()

    x0 = positions.clone().requires_grad_(True)
    val = objective(x0)
    params = tuple(p for p in par.parameters() if p.requires_grad)
    grads = torch.autograd.grad(
        val, params, retain_graph=True, allow_unused=True
    )
    assert any(g is not None and torch.isfinite(g).all() for g in grads)

    g0 = torch.autograd.grad(val, x0, create_graph=True)[0]
    levels = dict(par.named_parameters())[
        "parameter_tree.element.H.levels.param"
    ]
    mixed = torch.autograd.grad(g0.sum(), levels, retain_graph=True)[0]
    assert torch.isfinite(mixed).all()

    def flat_h0(x: torch.Tensor) -> torch.Tensor:
        return build_hcore(core, x, overlap, charge_arg)[0].reshape(-1)

    _assert_close(jacfwd(flat_h0)(positions), jacrev(flat_h0)(positions))
    direction = torch.ones_like(positions)
    _, tangent = jvp(flat_h0, (positions,), (direction,))
    assert torch.isfinite(tangent).all()

    geometries = torch.stack((positions, positions + 0.02))

    def build_geom(x: torch.Tensor) -> torch.Tensor:
        return build_hcore(core, x, overlap, charge_arg)[0]

    mapped = vmap(build_geom)(geometries)
    explicit = torch.stack([build_geom(x) for x in geometries])
    _assert_close(mapped, explicit)
    if method == "gfn0":
        charge_grad = torch.autograd.grad(val, charge, allow_unused=True)[0]
        assert charge_grad is not None and torch.isfinite(charge_grad).all()


def test_calculator_type_and_model_setup_single_h0_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model.setup builds one H0Setup(Node) and Calculator.type converts it in place."""
    numbers = samples["H2"]["numbers"]
    calc = Calculator(
        numbers,
        GFN1_XTB,
        dtype=torch.float64,
        opts={"verbosity": 0, "int_driver": labels.INTDRIVER_PYTORCH},
    )
    assert type(calc.system.h0_setup) is H0Setup
    calc.type(torch.float32)
    core = calc.system.h0_setup
    assert isinstance(core, H0Setup)
    assert core.hscale.dtype == torch.float32
    assert core.numbers.dtype == torch.int64
    assert core.valence.dtype == torch.bool

    calc.type(torch.float64)
    original = xtb_module.setup_h0
    calls: list[None] = []

    def counted(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(xtb_module, "setup_h0", counted)
    single = calc.model.setup(numbers, dd=calc.dd)
    assert len(calls) == 1
    assert type(single.h0_setup) is H0Setup
    single.singlepoint(samples["H2"]["positions"].to(dtype=torch.float64))
    assert len(calls) == 1


def test_h0_custom_cn_and_missing_gfn0_charge() -> None:
    """Custom CN callables work on H0Setup(Node) and GFN0 requires total charge."""
    _, positions, _, ihelp, core = _setup_fixture("gfn1", "H2")
    overlap = _eye(ihelp.nao, positions)
    captured = torch.tensor(0.25, dtype=positions.dtype, requires_grad=True)

    def closure(numbers: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(numbers, dtype=geometry.dtype) + captured

    custom = core.replace(cn=closure)
    value, _ = build_hcore(custom, positions, overlap)
    assert torch.isfinite(value).all()
    (closure_grad,) = torch.autograd.grad(value.sum(), captured)
    assert torch.isfinite(closure_grad).all()

    _, pos0, _, ihelp0, gfn0_core = _setup_fixture("gfn0", "H2")
    with pytest.raises(ValueError, match="charge is required"):
        build_hcore(gfn0_core, pos0, _eye(ihelp0.nao, pos0))
