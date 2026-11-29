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
"""Slice 3 acceptance tests: VPT2 1st-4th derivatives, degenerate MOs, and vmap."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch.func import grad, hessian, jacfwd, jacrev, jvp, vmap

import dxtb
from dxtb import GFN1_XTB, GFN2_XTB, labels
from dxtb._src.calculators.batch import (
    LaneGroup,
    can_vmap_system,
    evaluate_lane_group,
    evaluate_packed_systems,
)
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.singlepoint import (
    _singlepoint_core,
    system_singlepoint,
)
from dxtb._src.scf.spectral import symmetric_inverse_sqrt
from dxtb.config import Config


def _newton_schulz_reference(overlap: torch.Tensor) -> torch.Tensor:
    s_sym = 0.5 * (overlap + overlap.mT)
    eye = torch.eye(
        s_sym.shape[-1], dtype=s_sym.dtype, device=s_sym.device
    ).expand_as(s_sym)
    fro = torch.linalg.matrix_norm(s_sym, ord="fro", dim=(-2, -1), keepdim=True)
    y = s_sym / fro
    z = eye.clone()
    for _ in range(28):
        step = 0.5 * (3.0 * eye - z @ y)
        y = y @ step
        z = step @ z
    inv_sqrt = z / torch.sqrt(fro)
    return 0.5 * (inv_sqrt + inv_sqrt.mT)


def _symmetric_molecule(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if name == "CH4":
        # Exact tetrahedral symmetry (3-fold degenerate t2 HOMO & overlap)
        d = 2.05 / (3.0**0.5)
        numbers = torch.tensor([6, 1, 1, 1, 1], dtype=torch.int64)
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [d, d, d],
                [d, -d, -d],
                [-d, d, -d],
                [-d, -d, d],
            ],
            dtype=torch.float64,
        )
        return numbers, positions
    if name == "NH3":
        # Exact C3v symmetry (2-fold degenerate e MOs)
        r = 1.80
        z = 0.72
        s3 = 3.0**0.5
        numbers = torch.tensor([7, 1, 1, 1], dtype=torch.int64)
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [r, 0.0, z],
                [-0.5 * r, 0.5 * s3 * r, z],
                [-0.5 * r, -0.5 * s3 * r, z],
            ],
            dtype=torch.float64,
        )
        return numbers, positions
    if name == "H2O":
        numbers = torch.tensor([8, 1, 1], dtype=torch.int64)
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.43, 1.11],
                [0.0, -1.43, 1.11],
            ],
            dtype=torch.float64,
        )
        return numbers, positions
    raise ValueError(f"Unknown molecule {name!r}.")


def _setup_system(
    numbers: torch.Tensor,
    *,
    method: str = labels.GFN2_XTB,
    mixer: str = "broyden",
    variable: str | None = None,
    differentiation: str = "implicit",
    etemp: float = 0.0,
    partition: str = "equal",
) -> System:
    par_src = GFN2_XTB if method == labels.GFN2_XTB else GFN1_XTB
    par = dxtb.ParamModule(par_src, dtype=torch.float64)
    cfg = Config.create(
        method=method,
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=(
            labels.INTLEVEL_QUADRUPOLE
            if method == labels.GFN2_XTB
            else labels.INTLEVEL_HCORE
        ),
        mixer=mixer,
        variable=variable,
        differentiation=differentiation,
        convergence="higher_order",
        maxiter=80,
        fermi_etemp=etemp,
        fermi_partition=partition,
    )
    return Model(par=par, config=cfg).setup(numbers)


def _energy_along_mode(
    system: System, pos0: torch.Tensor, mode_vec: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    return system.singlepoint(pos0 + s * mode_vec).energy.sum()


def _jvp_step(fn: object, s: torch.Tensor) -> torch.Tensor:
    return jvp(fn, (s,), (torch.ones_like(s),))[1]  # type: ignore[arg-type]


def _directional_1st_to_4th(
    system: System, pos0: torch.Tensor, mode_vec: torch.Tensor
) -> torch.Tensor:
    """Return [E, dE/ds, d2E/ds2, d3E/ds3, d4E/ds4] along ``mode_vec``."""
    f0 = partial(_energy_along_mode, system, pos0, mode_vec)
    f1 = partial(_jvp_step, f0)
    f2 = partial(_jvp_step, f1)
    f3 = partial(_jvp_step, f2)
    s0 = torch.zeros((), dtype=torch.float64)
    e0, d1 = jvp(f0, (s0,), (torch.ones_like(s0),))
    d2 = f2(s0)
    d3, d4 = jvp(f3, (s0,), (torch.ones_like(s0),))
    return torch.stack((e0, d1, d2, d3, d4))


def _single_energy(system: System, positions: torch.Tensor) -> torch.Tensor:
    return system_singlepoint(system, positions).energy.sum()


def _probe_inverse_sqrt(
    s0: torch.Tensor,
    dirs: torch.Tensor,
    weight: torch.Tensor,
    use_reference: bool,
    theta: torch.Tensor,
) -> torch.Tensor:
    s = s0 + torch.einsum("k,kij->ij", theta, dirs)
    x = (
        _newton_schulz_reference(s)
        if use_reference
        else symmetric_inverse_sqrt(s)
    )
    return torch.sum(weight * (x @ weight @ x))


def test_symmetric_inverse_sqrt_vpt2_degenerate_overlap() -> None:
    """eigh(S) + Sylvester JVP/VJP matches Newton-Schulz to 4th order on 3-fold degeneracy."""
    gen = torch.Generator().manual_seed(17)
    q, _ = torch.linalg.qr(
        torch.randn((5, 5), generator=gen, dtype=torch.float64)
    )
    evals = torch.tensor([0.42, 0.85, 0.85, 0.85, 1.65], dtype=torch.float64)
    s0 = 0.5 * (
        q @ torch.diag(evals) @ q.mT + (q @ torch.diag(evals) @ q.mT).mT
    )
    weight = torch.randn((5, 5), generator=gen, dtype=torch.float64)
    weight = 0.5 * (weight + weight.mT)
    dirs = torch.randn((2, 5, 5), generator=gen, dtype=torch.float64)
    dirs = 0.5 * (dirs + dirs.mT)

    probe_exact = partial(_probe_inverse_sqrt, s0, dirs, weight, False)
    probe_ns = partial(_probe_inverse_sqrt, s0, dirs, weight, True)

    t0 = torch.zeros(2, dtype=torch.float64)
    fn_fwd = probe_exact
    fn_rev = probe_exact
    fn_ref = probe_ns
    for order in range(1, 5):
        fn_fwd = jacfwd(fn_fwd, argnums=0)
        fn_rev = jacrev(fn_rev, argnums=0)
        fn_ref = jacfwd(fn_ref, argnums=0)
        d_fwd = fn_fwd(t0)
        d_rev = fn_rev(t0)
        d_ref = fn_ref(t0)
        assert torch.isfinite(d_fwd).all(), f"NaN in jacfwd^{order}"
        assert torch.isfinite(d_rev).all(), f"NaN in jacrev^{order}"
        torch.testing.assert_close(d_fwd, d_ref, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(d_fwd, d_rev, atol=1e-10, rtol=1e-10)

    batch_t = torch.stack((t0, t0 + 0.02, t0 - 0.015))
    cubic_fn = jacfwd(
        jacfwd(jacfwd(probe_exact, argnums=0), argnums=0), argnums=0
    )
    mapped = vmap(cubic_fn, in_dims=(0,))(batch_t)
    serial = torch.stack([cubic_fn(item) for item in batch_t])
    torch.testing.assert_close(mapped, serial, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mol_name", ["H2O", "NH3", "CH4"])
@pytest.mark.parametrize("etemp", [0.0, 300.0])
def test_vpt2_nuclear_derivatives_1st_to_4th_order(
    mol_name: str, etemp: float
) -> None:
    """1st-4th nuclear derivatives agree between Broyden (POTENTIAL) and CDIIS (FOCK) without NaNs."""
    numbers, pos0 = _symmetric_molecule(mol_name)
    mode_vec = torch.zeros_like(pos0)
    mode_vec[0, 2] = 0.5
    mode_vec[1, 0] = -0.8
    mode_vec[2, 1] = 0.6

    method = labels.GFN2_XTB if mol_name == "CH4" else labels.GFN1_XTB
    sys_broyden = _setup_system(
        numbers,
        method=method,
        mixer="broyden",
        variable="potential",
        etemp=etemp,
    )
    sys_cdiis = _setup_system(
        numbers, method=method, mixer="cdiis", variable="fock", etemp=etemp
    )

    jet_broyden = _directional_1st_to_4th(sys_broyden, pos0, mode_vec)
    jet_cdiis = _directional_1st_to_4th(sys_cdiis, pos0, mode_vec)

    assert torch.isfinite(jet_broyden).all()
    assert torch.isfinite(jet_cdiis).all()

    tols = (1e-10, 1e-8, 1e-7, 1e-5, 2e-4)
    for idx, tol in enumerate(tols):
        torch.testing.assert_close(
            jet_broyden[idx], jet_cdiis[idx], atol=tol, rtol=tol
        )

    if mol_name == "CH4" and etemp == 0.0:
        e_fn = partial(_single_energy, sys_broyden)
        g_fwd = jacfwd(e_fn, argnums=0)(pos0)
        g_rev = grad(e_fn, argnums=0)(pos0)
        h_fr = jacfwd(jacrev(e_fn, argnums=0), argnums=0)(pos0)
        h_rf = jacrev(jacfwd(e_fn, argnums=0), argnums=0)(pos0)
        assert torch.isfinite(g_fwd).all() and torch.isfinite(h_fr).all()
        torch.testing.assert_close(g_fwd, g_rev, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(h_fr, h_rf, atol=1e-8, rtol=1e-8)


def test_vpt2_implicit_matches_unrolled_to_4th_order_on_degenerate_ch4() -> (
    None
):
    """Implicit and unrolled SCF agree through 4th nuclear derivative on Td CH4."""
    numbers, pos0 = _symmetric_molecule("CH4")
    mode_vec = torch.zeros_like(pos0)
    mode_vec[0, 2] = 0.4
    mode_vec[1, 0] = -0.7
    mode_vec[2, 1] = 0.5

    sys_imp = _setup_system(
        numbers,
        method=labels.GFN1_XTB,
        differentiation="implicit",
        etemp=0.0,
    )
    sys_unr = _setup_system(
        numbers,
        method=labels.GFN1_XTB,
        differentiation="unrolled",
        etemp=0.0,
    )
    jet_imp = _directional_1st_to_4th(sys_imp, pos0, mode_vec)
    jet_unr = _directional_1st_to_4th(sys_unr, pos0, mode_vec)
    assert torch.isfinite(jet_imp).all() and torch.isfinite(jet_unr).all()
    for idx, tol in enumerate((1e-10, 1e-8, 1e-7, 1e-5, 2e-4)):
        torch.testing.assert_close(
            jet_imp[idx], jet_unr[idx], atol=tol, rtol=tol
        )


@pytest.mark.parametrize(
    ("mixer", "variable"),
    [("broyden", "potential"), ("cdiis", "fock")],
)
def test_implicit_vmap_conformer_batching(mixer: str, variable: str) -> None:
    """Implicit SCF executes under LaneGroup vmap and matches serial grad/jacfwd/hessian."""
    numbers, pos0 = _symmetric_molecule("H2O")
    sys_imp = _setup_system(
        numbers,
        method=labels.GFN1_XTB,
        mixer=mixer,
        variable=variable,
        differentiation="implicit",
        etemp=300.0,
    )
    assert can_vmap_system(sys_imp)

    pos1 = pos0.clone()
    pos1[1, 2] += 0.09
    pos2 = pos0.clone()
    pos2[2, 1] -= 0.07
    conformers = (pos0, pos1, pos2)
    batch_pos = torch.stack(conformers)

    zero_c = torch.zeros((3, 1), dtype=torch.float64)
    group = LaneGroup(
        system=sys_imp,
        lane_indices=(0, 1, 2),
        index_tensor=torch.tensor([0, 1, 2], dtype=torch.int64),
        nat=int(sys_imp.numbers.shape[0]),
        use_vmap=True,
    )

    def sp_kernel(sys, p, c, s, f, fg):
        return _singlepoint_core(sys, p, c, s, f, fg, eager=False)

    group_res = evaluate_lane_group(
        group, sp_kernel, batch_pos, zero_c, None, None, None
    )

    packed = evaluate_packed_systems((sys_imp,) * 3, conformers)
    for idx, p in enumerate(conformers):
        ref = sys_imp.singlepoint(p)
        torch.testing.assert_close(
            group_res.energy[idx], ref.energy, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            packed.energy[idx], ref.energy, atol=1e-11, rtol=1e-11
        )

    e_fn = partial(_single_energy, sys_imp)
    grad_fn = grad(e_fn, argnums=0)
    jfwd_fn = jacfwd(e_fn, argnums=0)

    g_vmap = vmap(grad_fn, in_dims=(0,))(batch_pos)
    jf_vmap = vmap(jfwd_fn, in_dims=(0,))(batch_pos)
    g_serial = torch.stack([grad_fn(p) for p in conformers])

    torch.testing.assert_close(g_vmap, g_serial, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(jf_vmap, g_serial, atol=1e-10, rtol=1e-10)
    if mixer == "broyden":
        hess_fn = hessian(e_fn, argnums=0)
        h_vmap = vmap(hess_fn, in_dims=(0,))(batch_pos[:2])
        h_serial = torch.stack([hess_fn(p) for p in conformers[:2]])
        torch.testing.assert_close(h_vmap, h_serial, atol=1e-8, rtol=1e-8)


def test_atomic_fermi_partition_first_order_and_higher_order_guard() -> None:
    """fermi_partition='atomic' supports 0th/1st-order AD on CH4 and rejects order >= 2."""
    numbers, pos0 = _symmetric_molecule("CH4")
    sys_at = _setup_system(
        numbers,
        method=labels.GFN1_XTB,
        etemp=1000.0,
        partition="atomic",
    )
    sys_eq = _setup_system(
        numbers,
        method=labels.GFN1_XTB,
        etemp=1000.0,
        partition="equal",
    )

    e_at_fn = partial(_single_energy, sys_at)
    e_eq_fn = partial(_single_energy, sys_eq)

    torch.testing.assert_close(
        e_at_fn(pos0), e_eq_fn(pos0), atol=1e-11, rtol=1e-11
    )
    g_at_rev = grad(e_at_fn, argnums=0)(pos0)
    g_at_fwd = jacfwd(e_at_fn, argnums=0)(pos0)
    g_eq_rev = grad(e_eq_fn, argnums=0)(pos0)
    assert torch.isfinite(g_at_rev).all() and torch.isfinite(g_at_fwd).all()
    torch.testing.assert_close(g_at_rev, g_eq_rev, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(g_at_rev, g_at_fwd, atol=1e-9, rtol=1e-9)

    batch_pos = torch.stack((pos0, pos0 + 0.03))
    g_vmap = vmap(grad(e_at_fn, argnums=0), in_dims=(0,))(batch_pos)
    assert torch.isfinite(g_vmap).all()

    with pytest.raises(NotImplementedError, match="fermi_partition='atomic'"):
        hessian(e_at_fn, argnums=0)(pos0)
    with pytest.raises(NotImplementedError, match="fermi_partition='atomic'"):
        jacfwd(jacfwd(e_at_fn, argnums=0), argnums=0)(pos0)
    with pytest.raises(NotImplementedError, match="fermi_partition='atomic'"):
        jacrev(jacrev(e_at_fn, argnums=0), argnums=0)(pos0)


@pytest.mark.parametrize("etemp", [0.0, 300.0])
def test_non_differentiated_singlepoints_skip_smooth_spectral_and_ift(
    etemp: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure singlepoints (single, vmap batch, and GFN0) skip smooth spectral solves and IFT."""
    import dxtb._src.scf.implicit as implicit_mod
    import dxtb._src.scf.spectral as spectral_mod

    numbers, pos0 = _symmetric_molecule("H2O")
    sys_gfn2 = _setup_system(numbers, method=labels.GFN2_XTB, etemp=etemp)
    par0 = dxtb.ParamModule(dxtb.GFN0_XTB, dtype=torch.float64)
    cfg0 = Config.create(
        method=labels.GFN0_XTB,
        int_driver=labels.INTDRIVER_PYTORCH,
        fermi_etemp=etemp,
    )
    sys_gfn0 = Model(par=par0, config=cfg0).setup(numbers)

    pos_grad = pos0.clone().requires_grad_(True)
    ref_gfn2 = sys_gfn2.singlepoint(pos_grad)
    ref_gfn0 = sys_gfn0.singlepoint(pos_grad)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "Smooth spectral or IFT called on pure singlepoint!"
        )

    monkeypatch.setattr(spectral_mod, "_matrix_fermi", forbidden)
    monkeypatch.setattr(spectral_mod, "_projector", forbidden)
    monkeypatch.setattr(implicit_mod, "implicit_fixed_point", forbidden)

    sp_gfn2 = sys_gfn2.singlepoint(pos0)
    sp_gfn0 = sys_gfn0.singlepoint(pos0)
    batch_gfn2 = evaluate_packed_systems((sys_gfn2, sys_gfn2), (pos0, pos0))

    torch.testing.assert_close(
        sp_gfn2.energy, ref_gfn2.energy, atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        sp_gfn2.fenergy, ref_gfn2.fenergy, atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        sp_gfn0.energy, ref_gfn0.energy, atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        sp_gfn0.fenergy, ref_gfn0.fenergy, atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        batch_gfn2.energy[0], ref_gfn2.energy, atol=1e-13, rtol=1e-13
    )


def test_differentiated_finite_t_runs_single_fermi_free_energy_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Differentiated finite-T evaluation runs _fermi_free_energy_setup once per step."""
    import dxtb._src.scf.spectral as spectral_mod

    numbers, pos0 = _symmetric_molecule("H2O")
    sys_ft = _setup_system(numbers, method=labels.GFN1_XTB, etemp=300.0)
    calls = 0
    orig = spectral_mod._fermi_free_energy_setup

    def counted(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(spectral_mod, "_fermi_free_energy_setup", counted)
    pos_grad = pos0.clone().requires_grad_(True)
    res = sys_ft.singlepoint(pos_grad)
    assert calls == 1
    g = torch.autograd.grad(res.energy.sum(), pos_grad)[0]
    assert torch.isfinite(g).all()
