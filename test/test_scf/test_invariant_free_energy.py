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
"""Focused acceptance tests for invariant SCF free energy."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from torch.func import jacfwd, jacrev, jvp, vmap
from torch.utils import _pytree

import dxtb._src.scf.map as functional_map
from dxtb import GFN1_XTB, GFN2_XTB, labels
from dxtb._src.scf.map import (
    _aufbau_free_energy_trace,
    evaluate_hamiltonian,
    free_energy_from_spectral,
)
from dxtb._src.scf.spectral import (
    _prepare_matrix,
    fermi_density_and_free_energy,
    fermi_density_matrix,
)
from dxtb._src.wavefunction import filling, mulliken

from .test_map import _prepare_case


def _free_energy_trace(*args: Any, **kwargs: Any) -> torch.Tensor:
    """Free-energy trace of :func:`fermi_density_and_free_energy`."""
    return fermi_density_and_free_energy(*args, **kwargs)[1]


def _fermi_state(
    hamiltonian: torch.Tensor,
    electrons: torch.Tensor,
    kt: torch.Tensor,
    mask: torch.Tensor | None = None,
):
    energies = torch.linalg.eigvalsh(hamiltonian)
    channel_energies = energies.expand(*electrons.shape, energies.shape[-1])
    channel_mask = None if mask is None else mask.expand_as(channel_energies)
    return filling._get_fermi_occupation_core_state(
        electrons,
        channel_energies,
        kt,
        mask=channel_mask,
        thr=1.0e-13,
        maxiter=300,
        diff_order=3,
    )


def _fermi_trace(
    hamiltonian: torch.Tensor,
    electrons: torch.Tensor,
    kt: torch.Tensor,
    l_inv: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    eye = torch.eye(
        hamiltonian.shape[-1],
        dtype=hamiltonian.dtype,
        device=hamiltonian.device,
    )
    li = eye if l_inv is None else l_inv
    state = _fermi_state(li @ hamiltonian @ li.mT, electrons, kt, mask)
    return _free_energy_trace(
        hamiltonian,
        electrons,
        kt,
        state,
        l_inv=li,
        mask=mask,
        diff_steps=filling._diff_steps(3),
    )


def test_fermi_free_energy_exact_degeneracy_transforms_and_rotation() -> None:
    """Exact degenerate entropy has invariant reverse and forward responses."""
    dtype = torch.float64
    h0 = torch.diag(torch.tensor([-0.2, 0.0, 0.0, 0.4], dtype=dtype))
    electrons = torch.tensor([1.5, 1.5], dtype=dtype)
    kt = torch.tensor(0.02, dtype=dtype)
    direction = torch.tensor(
        [
            [0.0, 0.1, 0.2, 0.0],
            [0.1, 0.1, 0.3, 0.0],
            [0.2, 0.3, -0.1, 0.0],
            [0.0, 0.0, 0.0, 0.2],
        ],
        dtype=dtype,
    )
    angle = torch.tensor(0.73, dtype=dtype)
    rotation = torch.eye(4, dtype=dtype)
    rotation[1:3, 1:3] = torch.stack(
        (
            torch.stack((torch.cos(angle), -torch.sin(angle))),
            torch.stack((torch.sin(angle), torch.cos(angle))),
        )
    )

    def response(base: torch.Tensor, tangent: torch.Tensor):
        def scalar(parameter: torch.Tensor) -> torch.Tensor:
            return _fermi_trace(base + parameter * tangent, electrons, kt)

        parameter = torch.zeros((), dtype=dtype, requires_grad=True)
        value = scalar(parameter)
        first = torch.autograd.grad(value, parameter, create_graph=True)[0]
        second = torch.autograd.grad(first, parameter, create_graph=True)[0]
        third = torch.autograd.grad(second, parameter)[0]
        _, tangent_value = jvp(
            scalar, (parameter.detach(),), (torch.ones_like(parameter),)
        )
        forward = jacfwd(scalar)(parameter.detach())
        return (
            value.detach(),
            first.detach(),
            second.detach(),
            third,
            tangent_value,
            forward,
        )

    ordinary = response(h0, direction)
    rotated = response(
        rotation @ h0 @ rotation.mT, rotation @ direction @ rotation.mT
    )
    for left, right in zip(ordinary, rotated, strict=True):
        torch.testing.assert_close(left, right, atol=2.0e-8, rtol=2.0e-8)

    torch.testing.assert_close(
        ordinary[1], ordinary[4], atol=2.0e-8, rtol=2.0e-8
    )
    torch.testing.assert_close(
        ordinary[1], ordinary[5], atol=2.0e-8, rtol=2.0e-8
    )

    steps = (2.0e-4, 1.0e-4, 5.0e-5)
    physical_fd = torch.stack(
        [
            (
                _fermi_trace(h0 + h * direction, electrons, kt)
                - _fermi_trace(h0 - h * direction, electrons, kt)
            )
            / (2.0 * h)
            for h in steps
        ]
    )
    torch.testing.assert_close(
        ordinary[1], physical_fd.mean(), atol=2.0e-6, rtol=2.0e-6
    )


@pytest.mark.parametrize(
    "partition",
    [labels.FERMI_PARTITION_EQUAL, labels.FERMI_PARTITION_ATOMIC],
)
def test_exact_degenerate_public_partitions_ignore_reporting_rotation(
    partition: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal and atomic free energy ignore rotations of reporting columns."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            "fermi_etemp": 300.0,
            "fermi_diff_order": 3,
            "fermi_partition": partition,
        },
    )
    inputs = replace(
        case.inputs,
        nel=torch.tensor([2.5, 2.5], dtype=torch.float64),
    )
    energies = torch.tensor(
        [-0.4, -0.2, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8],
        dtype=torch.float64,
    )
    orthogonal = torch.diag(energies)
    inverse = torch.linalg.inv(inputs.inverse_cholesky)
    h0 = inverse @ orthogonal @ inverse.mT
    direction = torch.zeros_like(h0)
    direction[2, 3] = direction[3, 2] = 0.03
    angle = torch.tensor(0.41, dtype=torch.float64)
    rotation = torch.eye(energies.numel(), dtype=torch.float64)
    rotation[2:4, 2:4] = torch.stack(
        (
            torch.stack((torch.cos(angle), -torch.sin(angle))),
            torch.stack((torch.sin(angle), torch.cos(angle))),
        )
    )
    original = functional_map._transitional_diagonalize

    def evaluate(parameter: torch.Tensor, rotate: bool) -> torch.Tensor:
        def diagonalize(hamiltonian: torch.Tensor, scf_inputs: object):
            orbital_energies, coefficients = original(hamiltonian, scf_inputs)
            if rotate:
                coefficients = coefficients @ rotation

            return orbital_energies, coefficients

        monkeypatch.setattr(
            functional_map, "_transitional_diagonalize", diagonalize
        )
        spectral = evaluate_hamiltonian(h0 + parameter * direction, inputs)
        return free_energy_from_spectral(spectral, inputs)

    if partition == labels.FERMI_PARTITION_EQUAL:
        derivatives = []
        for rotate in (False, True):

            def eval_rot(p: torch.Tensor) -> torch.Tensor:
                return evaluate(p, rotate).sum()

            parameter = torch.zeros((), dtype=torch.float64, requires_grad=True)
            value = eval_rot(parameter)
            first = torch.autograd.grad(value, parameter, create_graph=True)[0]
            _, tangent = jvp(
                eval_rot,
                (parameter.detach(),),
                (torch.ones_like(parameter),),
            )
            forward = jacfwd(eval_rot)(parameter.detach())
            second = torch.autograd.grad(first, parameter, create_graph=True)[0]
            third = torch.autograd.grad(second, parameter)[0]
            derivatives.append(
                torch.stack(
                    (
                        value.detach(),
                        first.detach(),
                        second.detach(),
                        third,
                        tangent,
                        forward,
                    )
                )
            )

        torch.testing.assert_close(
            derivatives[0], derivatives[1], atol=2.0e-8, rtol=2.0e-8
        )
    else:
        p0 = torch.zeros((), dtype=torch.float64)
        torch.testing.assert_close(
            evaluate(p0, False), evaluate(p0, True), atol=2.0e-12, rtol=2.0e-12
        )

        def eval_atomic(p: torch.Tensor) -> torch.Tensor:
            return evaluate(p, False).sum()

        parameter = torch.zeros((), dtype=torch.float64, requires_grad=True)
        value = eval_atomic(parameter)
        first = torch.autograd.grad(value, parameter, create_graph=True)[0]
        _, tangent = jvp(eval_atomic, (p0,), (torch.ones_like(p0),))
        forward = jacfwd(eval_atomic)(p0)
        torch.testing.assert_close(first, tangent, atol=2.0e-12, rtol=2.0e-12)
        torch.testing.assert_close(first, forward, atol=2.0e-12, rtol=2.0e-12)
        with pytest.raises(
            NotImplementedError, match="fermi_partition='atomic'"
        ):
            torch.autograd.grad(first, parameter)

    parameters = torch.tensor([-1.0e-5, 0.0, 1.0e-5], dtype=torch.float64)
    for rotate in (False, True):

        def eval_rot_v(p: torch.Tensor) -> torch.Tensor:
            return evaluate(p, rotate).sum()

        vmapped = vmap(eval_rot_v)(parameters)
        looped = torch.stack([eval_rot_v(p) for p in parameters])
        torch.testing.assert_close(vmapped, looped, atol=2.0e-10, rtol=2.0e-10)


@pytest.mark.parametrize("temperature", [9.5e-4, 5.0e-2])
def test_fermi_free_energy_small_gap_is_continuous(temperature: float) -> None:
    """Finite-temperature trace entropy approaches its degenerate limit."""
    dtype = torch.float64
    electrons = torch.tensor([1.5, 1.5], dtype=dtype)
    kt = torch.tensor(temperature, dtype=dtype)
    values = [
        _fermi_trace(
            torch.diag(
                torch.tensor([-0.2, -gap / 2, gap / 2, 0.4], dtype=dtype)
            ),
            electrons,
            kt,
        )
        for gap in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 0.0)
    ]
    assert torch.isfinite(torch.stack(values)).all()
    assert abs(values[-2] - values[-1]) < abs(values[0] - values[-1])
    assert abs(values[-1]) < 4.0 * kt * torch.log(
        torch.tensor(2.0, dtype=dtype)
    )


def test_fermi_free_energy_generalized_overlap_response_matches_fd() -> None:
    """Free-energy trace responds to H and inverse-Cholesky perturbations."""
    dtype = torch.float64
    h0 = torch.tensor(
        [[-0.08, 0.012, 0.0], [0.012, 0.01, 0.006], [0.0, 0.006, 0.09]],
        dtype=dtype,
    )
    li0 = torch.tensor(
        [[1.02, 0.0, 0.0], [0.04, 0.96, 0.0], [-0.02, 0.03, 1.04]],
        dtype=dtype,
    )
    dh = torch.tensor(
        [[0.2, -0.03, 0.01], [-0.03, -0.1, 0.02], [0.01, 0.02, 0.07]],
        dtype=dtype,
    )
    dli = torch.tensor(
        [[0.03, 0.0, 0.0], [-0.02, -0.01, 0.0], [0.01, 0.04, -0.03]],
        dtype=dtype,
    )
    electrons = torch.tensor([1.25, 0.0], dtype=dtype)
    kt = torch.tensor(2.0e-2, dtype=dtype)

    for mode in ("hamiltonian", "overlap", "combined"):
        local_h = torch.zeros_like(dh) if mode == "overlap" else dh
        local_li = torch.zeros_like(dli) if mode == "hamiltonian" else dli

        def observable(h: torch.Tensor, li: torch.Tensor) -> torch.Tensor:
            state = _fermi_state(li @ h @ li.mT, electrons, kt)
            return _free_energy_trace(
                h, electrons, kt, state, l_inv=li, diff_steps=2
            )

        def along(parameter: torch.Tensor) -> torch.Tensor:
            return observable(
                h0 + parameter * local_h, li0 + parameter * local_li
            )

        parameter = torch.zeros((), dtype=dtype)
        _, tangent = jvp(observable, (h0, li0), (local_h, local_li))
        forward = jacfwd(along)(parameter)
        torch.testing.assert_close(tangent, forward, atol=2.0e-7, rtol=2.0e-7)
        steps = (2.0e-4, 1.0e-4, 5.0e-5)
        fd = torch.stack([(along(h) - along(-h)) / (2.0 * h) for h in steps])
        torch.testing.assert_close(tangent, fd.mean(), atol=3.0e-5, rtol=3.0e-5)


def test_fermi_partitions_share_trace_and_authoritative_state() -> None:
    """Equal and atomic partitions conserve total free energy."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            "fermi_etemp": 300.0,
            "fermi_diff_order": 3,
            "fermi_partition": labels.FERMI_PARTITION_EQUAL,
        },
    )
    spectral = evaluate_hamiltonian(case.inputs.integrals.hcore, case.inputs)
    state = spectral.fermi_state
    assert state is not None
    assert spectral.fermi_status is state.result.status
    equal = free_energy_from_spectral(spectral, case.inputs)
    atomic_inputs = replace(
        case.inputs,
        fermi_settings=replace(
            case.inputs.fermi_settings,
            partition=labels.FERMI_PARTITION_ATOMIC,
        ),
    )
    atomic = free_energy_from_spectral(spectral, atomic_inputs)

    entropy = filling.get_fermi_entropy_finite(
        spectral.occupation,
        spectral.emo,
        case.inputs.fermi_settings.kt,
        case.inputs.orbital_mask,
    )
    old_equal = entropy.sum()
    old_matrix = torch.einsum(
        "ik,k,jk->ij",
        spectral.coefficients,
        entropy,
        spectral.coefficients,
    )
    old_atomic = mulliken.get_atomic_populations(
        case.inputs.integrals.overlap, old_matrix, case.inputs.index
    ).sum()

    assert state.result.status.converged.all()
    torch.testing.assert_close(
        equal.sum(), atomic.sum(), atol=2.0e-12, rtol=2.0e-12
    )
    torch.testing.assert_close(
        equal.sum(), old_equal, atol=2.0e-12, rtol=2.0e-9
    )
    torch.testing.assert_close(
        atomic.sum(), old_atomic, atol=2.0e-12, rtol=2.0e-9
    )
    assert torch.isfinite(atomic).all()


def test_invalid_fermi_channels_do_not_produce_valid_entropy_trace() -> None:
    """Invalid filling states retain the authoritative zero diagnostic."""
    dtype = torch.float64
    hamiltonian = torch.diag(torch.tensor([-0.2, 0.1], dtype=dtype))
    eye = torch.eye(2, dtype=dtype)
    kt = torch.tensor(2.0e-2, dtype=dtype)
    mask = torch.ones(2, dtype=torch.bool)
    too_many_nel = torch.tensor([3.0], dtype=dtype)
    too_many = _fermi_state(hamiltonian, too_many_nel, kt, mask)
    assert too_many.result.status.too_many_electrons.any()
    too_many_tr = _free_energy_trace(
        hamiltonian, too_many_nel, kt, too_many, l_inv=eye, mask=mask
    )
    assert torch.equal(too_many_tr, torch.zeros_like(too_many_tr))

    energies = hamiltonian.diagonal().expand(1, -1)
    unconverged = filling._get_fermi_occupation_core_state(
        torch.tensor([0.5], dtype=dtype),
        energies,
        kt,
        mask=mask.expand_as(energies),
        thr=1.0e-13,
        maxiter=0,
        diff_order=3,
    )
    assert not unconverged.result.status.converged.all()
    invalid_tr = _free_energy_trace(
        hamiltonian,
        torch.tensor([0.5], dtype=dtype),
        kt,
        unconverged,
        l_inv=eye,
        mask=mask,
    )
    assert torch.equal(invalid_tr, torch.zeros_like(invalid_tr))


@pytest.mark.parametrize("electrons", [0.0, 2.0])
def test_fermi_saturated_channels_preserve_entropy_floor(
    electrons: float,
) -> None:
    """Valid saturated channels retain the finite-temperature floor."""
    dtype = torch.float64
    hamiltonian = torch.diag(torch.tensor([2.0, 3.0], dtype=dtype))
    eye = torch.eye(2, dtype=dtype)
    nel = torch.tensor([electrons], dtype=dtype)
    kt = torch.tensor(2.0e-2, dtype=dtype)
    state = _fermi_state(hamiltonian, nel, kt)
    assert state.result.status.converged.all()
    tr = _free_energy_trace(hamiltonian, nel, kt, state, l_inv=eye)
    legacy = filling.get_fermi_entropy_finite(
        state.result.occupation, torch.linalg.eigvalsh(hamiltonian), kt
    ).sum()
    torch.testing.assert_close(tr, legacy, atol=1.0e-16, rtol=1.0e-12)

    parameter = torch.zeros((), dtype=dtype, requires_grad=True)
    direction = torch.eye(2, dtype=dtype)

    def response(p: torch.Tensor) -> torch.Tensor:
        return _free_energy_trace(
            hamiltonian + p * direction, nel, kt, state, l_inv=eye
        )

    derivative = torch.autograd.grad(
        response(parameter), parameter, create_graph=True
    )[0]
    _, tangent = jvp(
        response, (parameter.detach(),), (torch.ones_like(parameter),)
    )
    forward = jacfwd(response)(parameter.detach())
    torch.testing.assert_close(derivative, torch.zeros_like(derivative))
    torch.testing.assert_close(tangent, torch.zeros_like(tangent))
    torch.testing.assert_close(forward, torch.zeros_like(forward))

    thermal = torch.tensor(2.0e-2, dtype=dtype, requires_grad=True)
    thermal_value = _free_energy_trace(
        hamiltonian, nel, thermal, state, l_inv=eye
    )
    thermal_derivative = torch.autograd.grad(thermal_value, thermal)[0]
    floor_slope = (
        2
        * torch.finfo(dtype).eps
        * torch.log(torch.tensor(torch.finfo(dtype).eps, dtype=dtype))
    )
    torch.testing.assert_close(thermal_derivative, floor_slope)


@pytest.mark.parametrize(
    "partition",
    [labels.FERMI_PARTITION_EQUAL, labels.FERMI_PARTITION_ATOMIC],
)
def test_no2_open_shell_free_energy_uses_channelwise_root(
    partition: int,
) -> None:
    """GFN2/NO2 free energy preserves both Fermi channels and transforms."""
    case = _prepare_case(
        GFN2_XTB,
        sample_name="NO2",
        spin=1.0,
        scf_options={
            "fermi_etemp": 300.0,
            "fermi_diff_order": 3,
            "fermi_partition": partition,
        },
    )
    inputs = case.inputs
    h0 = inputs.integrals.hcore
    direction = torch.zeros_like(h0)
    direction[0, 1] = direction[1, 0] = 0.1

    def response(parameter: torch.Tensor) -> torch.Tensor:
        local = replace(
            inputs,
            integrals=replace(
                inputs.integrals, hcore=h0 + parameter * direction
            ),
        )
        spectral = evaluate_hamiltonian(local.integrals.hcore, local)
        return free_energy_from_spectral(spectral, local).sum()

    spectral = evaluate_hamiltonian(h0, inputs)
    state = spectral.fermi_state
    assert state is not None
    assert spectral.fermi_status is state.result.status
    torch.testing.assert_close(
        spectral.occupation.sum(-1), inputs.nel, atol=2.0e-9, rtol=0.0
    )
    old_entropy = filling.get_fermi_entropy_finite(
        spectral.occupation,
        spectral.emo,
        inputs.fermi_settings.kt,
        inputs.orbital_mask,
    )
    if partition == labels.FERMI_PARTITION_EQUAL:
        old_value = old_entropy.sum()
    else:
        old_matrix = torch.einsum(
            "ik,k,jk->ij",
            spectral.coefficients,
            old_entropy,
            spectral.coefficients,
        )
        old_value = mulliken.get_atomic_populations(
            inputs.integrals.overlap, old_matrix, inputs.index
        ).sum()

    new_value = free_energy_from_spectral(spectral, inputs).sum()
    torch.testing.assert_close(new_value, old_value, atol=2.0e-12, rtol=2.0e-9)
    value = response(torch.zeros((), dtype=h0.dtype))
    parameter = torch.zeros((), dtype=h0.dtype, requires_grad=True)
    reverse = torch.autograd.grad(response(parameter), parameter)[0]
    _, tangent = jvp(
        response, (parameter.detach(),), (torch.ones_like(parameter),)
    )
    forward = jacfwd(response)(parameter.detach())
    assert torch.isfinite(value)
    assert torch.isfinite(torch.stack((reverse, tangent, forward))).all()
    torch.testing.assert_close(reverse, tangent, atol=3.0e-7, rtol=3.0e-7)
    torch.testing.assert_close(reverse, forward, atol=3.0e-7, rtol=3.0e-7)


@pytest.mark.parametrize(
    "partition",
    [labels.FERMI_PARTITION_EQUAL, labels.FERMI_PARTITION_ATOMIC],
)
def test_low_temperature_partition_matches_legacy_forward_value(
    partition: int,
) -> None:
    """Below-cutoff Aufbau entropy keeps both old partition forward values."""
    case = _prepare_case(
        GFN1_XTB,
        scf_options={
            "fermi_etemp": 1.0e-7,
            "fermi_partition": partition,
        },
    )
    spectral = evaluate_hamiltonian(case.inputs.integrals.hcore, case.inputs)
    entropy = filling.get_fermi_entropy_low_temperature(
        spectral.occupation, case.inputs.fermi_settings.kt
    )
    if partition == labels.FERMI_PARTITION_EQUAL:
        expected = entropy.sum() / case.inputs.numbers.numel()
        expected = expected.expand_as(case.inputs.numbers)
    else:
        legacy = torch.einsum(
            "ik,k,jk->ij",
            spectral.coefficients,
            entropy,
            spectral.coefficients,
        )
        expected = mulliken.get_atomic_populations(
            case.inputs.integrals.overlap, legacy, case.inputs.index
        )

    new_value = free_energy_from_spectral(spectral, case.inputs)
    torch.testing.assert_close(new_value, expected, atol=2.0e-14, rtol=2.0e-9)


def test_fermi_free_energy_vmap_preserves_lane_specific_masks() -> None:
    """Finite-temperature free-energy trace vmaps distinct masks safely."""
    hamiltonians = torch.stack(
        (
            torch.diag(torch.tensor([-0.2, 0.1, 20.0], dtype=torch.float64)),
            torch.diag(torch.tensor([-0.1, 0.2, 0.3], dtype=torch.float64)),
        )
    )
    electrons = torch.tensor([[1.0, 0.0], [1.5, 0.0]], dtype=torch.float64)
    masks = torch.tensor([[True, True, False], [True, True, True]])
    inverse_cholesky = torch.eye(3, dtype=torch.float64).expand(2, 3, 3).clone()
    kt = torch.tensor(2.0e-2, dtype=torch.float64)
    states = [
        _fermi_state(
            inverse_cholesky[i] @ hamiltonians[i] @ inverse_cholesky[i].mT,
            electrons[i],
            kt,
            masks[i],
        )
        for i in range(2)
    ]

    def stack_leaves(*values: torch.Tensor) -> torch.Tensor:
        return torch.stack(values)

    batched_state = _pytree.tree_map(stack_leaves, *states)

    def evaluate(h, li, nel, state, mask):
        return _free_energy_trace(
            h, nel, kt, state, l_inv=li, mask=mask, diff_steps=2
        )

    vmapped = vmap(evaluate)(
        hamiltonians, inverse_cholesky, electrons, batched_state, masks
    )
    looped = torch.stack(
        [
            evaluate(
                hamiltonians[i],
                inverse_cholesky[i],
                electrons[i],
                states[i],
                masks[i],
            )
            for i in range(2)
        ]
    )
    torch.testing.assert_close(vmapped, looped, atol=2.0e-10, rtol=2.0e-10)

    h_direction = torch.zeros_like(hamiltonians[0])
    h_direction[0, 2] = h_direction[2, 0] = 1.0
    li_direction = torch.zeros_like(inverse_cholesky[0])
    li_direction[1, 2] = li_direction[2, 1] = 1.0

    def eval_lane0(h: torch.Tensor, li: torch.Tensor) -> torch.Tensor:
        return evaluate(h, li, electrons[0], states[0], masks[0])

    _, tangent = jvp(
        eval_lane0,
        (hamiltonians[0], inverse_cholesky[0]),
        (h_direction, li_direction),
    )
    assert torch.equal(tangent, torch.zeros_like(tangent))


def test_gap_chemical_potential_mixed_derivatives_match_finite_differences() -> (
    None
):
    """Mixed (H, nel) derivatives of gap free energy match FD in both orders."""
    dtype = torch.float64
    evals = torch.tensor([-0.6, -0.251, -0.250, 0.25], dtype=dtype)
    gen = torch.Generator().manual_seed(11)
    q_orth, _ = torch.linalg.qr(torch.randn((4, 4), dtype=dtype, generator=gen))
    h0 = q_orth @ torch.diag(evals) @ q_orth.mT
    h0 = 0.5 * (h0 + h0.mT)
    dh = torch.randn((4, 4), dtype=dtype, generator=gen)
    dh = 0.5 * (dh + dh.mT)
    l_inv = torch.eye(4, dtype=dtype)
    nel0 = torch.tensor([3.0, 2.0], dtype=dtype)
    dnel = torch.tensor([0.7, -0.3], dtype=dtype)
    kt = torch.tensor(9.5e-4, dtype=dtype)

    st0 = _fermi_state(h0, nel0, kt)
    assert torch.equal(st0.gap, torch.tensor([True, False]))

    def omega_trace(
        alpha_h: torch.Tensor, alpha_n: torch.Tensor
    ) -> torch.Tensor:
        h = h0 + alpha_h * dh
        nel = nel0 + alpha_n * dnel
        st = _fermi_state(h.detach(), nel.detach(), kt)
        d = fermi_density_matrix(h, nel, kt, st, l_inv=l_inv, diff_steps=2)
        f = _free_energy_trace(h, nel, kt, st, l_inv=l_inv, diff_steps=2)
        return (h * d).sum() + f

    zero = torch.zeros((), dtype=dtype)
    step = torch.tensor(1.0e-5, dtype=dtype)

    d_n = jacrev(omega_trace, argnums=1)
    d_h = jacrev(omega_trace, argnums=0)
    d2_hn_rr = jacrev(d_n, argnums=0)(zero, zero)
    d2_nh_rr = jacrev(d_h, argnums=1)(zero, zero)
    d2_hn_fr = jacfwd(d_n, argnums=0)(zero, zero)
    d2_nh_ff = jacfwd(jacfwd(omega_trace, argnums=0), argnums=1)(zero, zero)

    fd_hn = (d_n(step, zero) - d_n(-step, zero)) / (2.0 * step)
    fd_nh = (d_h(zero, step) - d_h(zero, -step)) / (2.0 * step)

    torch.testing.assert_close(d2_hn_rr, d2_nh_rr, atol=1.0e-11, rtol=1.0e-11)
    torch.testing.assert_close(d2_hn_rr, d2_hn_fr, atol=1.0e-11, rtol=1.0e-11)
    torch.testing.assert_close(d2_hn_rr, d2_nh_ff, atol=1.0e-11, rtol=1.0e-11)
    torch.testing.assert_close(d2_hn_rr, fd_hn, atol=5.0e-5, rtol=1.0e-4)
    torch.testing.assert_close(d2_nh_rr, fd_nh, atol=5.0e-6, rtol=1.0e-5)
