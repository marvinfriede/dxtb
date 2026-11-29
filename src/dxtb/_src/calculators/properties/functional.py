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
"""Pure functional 1st, 2nd, and 3rd order ``torch.func`` property evaluators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from dxtb import labels
from dxtb._src.calculators.config.scf import SCFDifferentiation
from dxtb._src.calculators.model import Model, ModelParameterNode, System
from dxtb._src.calculators.properties.response import (
    response_dipole,
    response_dipole_deriv,
    response_forces,
    response_hessian,
    response_pol_deriv,
    response_polarizability,
    response_quadrupole,
)
from dxtb._src.calculators.properties.vibration import (
    IRResult,
    RamanResult,
    VibResult,
    ir_ints,
    raman_ints_depol,
    vib_analysis,
)
from dxtb._src.constants import defaults
from dxtb._src.scf.spectral import inputs_track_derivatives
from dxtb._src.typing import Tensor
from dxtb._src.utils.tensors import (
    disable_functorch,
    has_functorch_ad,
    unwrap_functorch_tensor,
)
from dxtb._src.wavefunction.wiberg import get_bond_order

if TYPE_CHECKING:
    from dxtb._src.calculators.batch import BatchPlan

__all__ = [
    "batch_ir_from_tensors",
    "batch_raman_from_tensors",
    "batch_vibration_from_hessian",
    "system_bond_orders",
    "system_dipole",
    "system_dipole_deriv",
    "system_energy",
    "system_forces",
    "system_hessian",
    "system_hyperpolarizability",
    "system_ir",
    "system_parameter_force_jacobian",
    "system_pol_deriv",
    "system_polarizability",
    "system_quadrupole",
    "system_raman",
    "system_third_order_directional",
    "system_vibration",
]

Scalar = Tensor | float | int


def _f0(pos: Tensor, field: Tensor | None) -> Tensor:
    return (
        pos.new_zeros((3,))
        if field is None
        else field.to(pos.device, pos.dtype)
    )


def _g0(pos: Tensor, fg: Tensor | None) -> Tensor:
    return pos.new_zeros((3, 3)) if fg is None else fg.to(pos.device, pos.dtype)


def system_energy(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    include_free_energy: bool = True,
) -> Tensor:
    """Return the scalar total energy of ``system`` at ``positions``."""
    res = system.singlepoint(positions, chrg, spin, field, field_grad)
    if not include_free_energy and res.fenergy is not None:
        return (res.energy - res.fenergy).sum(-1)
    return res.energy.sum(-1)


_GRAD_E_POS = torch.func.grad(system_energy, argnums=1)
_HESS_E_POS = torch.func.jacrev(_GRAD_E_POS, argnums=1)
_JAC_E_FIELD = torch.func.jacrev(system_energy, argnums=4)
_JAC_E_FGRAD = torch.func.jacrev(system_energy, argnums=5)


def _can_use_fast_response(
    system: System,
    positions: Tensor,
    chrg: Scalar,
    spin: Scalar | None,
    field: Tensor | None,
    field_grad: Tensor | None,
) -> bool:
    """Return whether variational response can replace generic ``torch.func`` AD.

    Why nested outer AD and ``requires_grad`` leaves bypass fast response:
    ``properties.response`` detaches the primal SCF fixed point and evaluates
    closed-form 1st/2nd-order stationary expressions (Hellmann-Feynman and
    Wigner ``2n+1``). When an outer ``torch.func`` ``Grad``/``Jvp`` transform is
    active (``has_functorch_ad()`` — e.g. ``-jacrev(calc.forces)``,
    ``system_third_order_directional``, VPT2 ``jacfwd^3``/``jacfwd^4``,
    ``system_hyperpolarizability``, or ``system_parameter_force_jacobian``) or
    when ``torch.is_grad_enabled()`` with ``requires_grad=True`` leaves (e.g.
    ``create_graph=True`` or ``torch.autograd.grad``), routing through
    ``implicit_fixed_point`` + ``_matrix_fermi`` preserves exact arbitrary-order
    differentiability. ``vmap`` alone uses ``TransformType.Vmap``, so
    ``has_functorch_ad()`` is ``False`` and conformer ``vmap`` groups still hit
    the fast variational response path.
    """
    if not isinstance(system, System) or system.numbers.ndim != 1:
        return False
    cfg = system.config.scf
    if (
        cfg.differentiation is not SCFDifferentiation.IMPLICIT
        or not cfg.requires_iterations
        or cfg.maxiter <= 0
        or cfg.fermi.partition != labels.FERMI_PARTITION_EQUAL
        or bool({"all", "scf"} & set(system.config.exclude))
        or system.h0_setup is None
        or system.integral_setup is None
        or system.config.ints.level < labels.INTLEVEL_HCORE
    ):
        return False
    if (
        system.ihelp._fast_idx_1d("orb_to_at") is None
        or system.ihelp._fast_idx_1d("orb_to_sh") is None
    ):
        return False
    raw_ops = unwrap_functorch_tensor(
        system.ihelp.orbitals_per_shell, allow_vmap=False
    )
    if raw_ops is None:
        return False
    with disable_functorch():
        if not bool((raw_ops > 0).all()):
            return False
    return not (
        has_functorch_ad()
        or inputs_track_derivatives(
            (system, positions, chrg, spin, field, field_grad)
        )
    )


def system_forces(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return nuclear forces ``-dE/dR`` of shape ``(nat, 3)`` via ``torch.func``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_forces(system, positions, chrg, spin, field, field_grad)
    return (
        -_GRAD_E_POS(system, positions, chrg, spin, field, field_grad)
    ).contiguous()


def system_hessian(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    matrix: bool = False,
) -> Tensor:
    """Return nuclear Hessian ``d^2E/dR^2`` via ``jacrev(grad(E))``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_hessian(
            system, positions, chrg, spin, field, field_grad, matrix=matrix
        )
    hess = _HESS_E_POS(
        system, positions, chrg, spin, field, field_grad
    ).contiguous()
    if matrix:
        dof = int(positions.shape[-2]) * 3
        return hess.reshape(*positions.shape[:-2], dof, dof)
    return hess


def system_dipole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return electric dipole moment ``-dE/dF`` of shape ``(3,)``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_dipole(system, positions, chrg, spin, field, field_grad)
    f = _f0(positions, field)
    return (
        -_JAC_E_FIELD(system, positions, chrg, spin, f, field_grad)
    ).contiguous()


def system_quadrupole(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return packed electric quadrupole ``-3 dE/dG`` of shape ``(6,)``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_quadrupole(
            system, positions, chrg, spin, field, field_grad
        )
    g = _g0(positions, field_grad)
    deriv = _JAC_E_FGRAD(system, positions, chrg, spin, field, g)
    rows, cols = torch.tril_indices(3, 3, device=deriv.device).unbind()
    return (-3.0 * deriv[..., rows, cols]).contiguous()


_JAC_DIP_FIELD = torch.func.jacrev(system_dipole, argnums=4)
_JAC_DIP_POS = torch.func.jacrev(system_dipole, argnums=1)


def system_polarizability(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return static polarizability ``-d^2E/dF^2`` of shape ``(3, 3)``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_polarizability(
            system, positions, chrg, spin, field, field_grad
        )
    f = _f0(positions, field)
    return _JAC_DIP_FIELD(
        system, positions, chrg, spin, f, field_grad
    ).contiguous()


def system_dipole_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return Cartesian dipole derivative ``d(mu)/dR`` of shape ``(3, nat, 3)``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_dipole_deriv(
            system, positions, chrg, spin, field, field_grad
        )
    return _JAC_DIP_POS(
        system, positions, chrg, spin, field, field_grad
    ).contiguous()


_JAC_POL_POS = torch.func.jacrev(system_polarizability, argnums=1)
_JAC_POL_FIELD = torch.func.jacrev(system_polarizability, argnums=4)


def system_pol_deriv(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return Cartesian polarizability derivative ``d(alpha)/dR`` of shape ``(3, 3, nat, 3)``."""
    if _can_use_fast_response(system, positions, chrg, spin, field, field_grad):
        return response_pol_deriv(
            system, positions, chrg, spin, field, field_grad
        )
    return _JAC_POL_POS(
        system, positions, chrg, spin, field, field_grad
    ).contiguous()


def system_hyperpolarizability(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return static first hyperpolarizability ``-d^3E/dF^3`` of shape ``(3, 3, 3)``."""
    f = _f0(positions, field)
    return _JAC_POL_FIELD(
        system, positions, chrg, spin, f, field_grad
    ).contiguous()


def _grad_energy_pos(
    pos: Tensor,
    *,
    system: System,
    chrg: Scalar,
    spin: Scalar | None,
    field: Tensor | None,
    field_grad: Tensor | None,
) -> Tensor:
    """Evaluate nuclear energy gradient ``dE/dR`` at ``pos``."""
    return _GRAD_E_POS(system, pos, chrg, spin, field, field_grad)


def _hvp_contraction(
    pos: Tensor,
    *,
    grad_fn: Callable[[Tensor], Tensor],
    d2: Tensor,
    d3: Tensor,
) -> Tensor:
    """Contract Hessian-vector product along ``d2`` with ``d3``."""
    _, hvp = torch.func.jvp(grad_fn, (pos,), (d2,))
    return (hvp * d3).sum()


def system_third_order_directional(
    system: System,
    positions: Tensor,
    v1: Tensor,
    v2: Tensor | None = None,
    v3: Tensor | None = None,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return the third directional energy derivative along ``(v1, v2, v3)``."""
    d2, d3 = (v1 if v2 is None else v2), (v1 if v3 is None else v3)
    grad_fn = partial(
        _grad_energy_pos,
        system=system,
        chrg=chrg,
        spin=spin,
        field=field,
        field_grad=field_grad,
    )
    hvp_fn = partial(_hvp_contraction, grad_fn=grad_fn, d2=d2, d3=d3)
    _, third = torch.func.jvp(hvp_fn, (positions,), (v1,))
    return third


def _forces_for_parameter(
    pval: Tensor,
    *,
    model: Model,
    btree: ModelParameterNode,
    numbers: Tensor,
    positions: Tensor,
    parameter_key: str,
    chrg: Scalar,
    spin: Scalar | None,
    field: Tensor | None,
    field_grad: Tensor | None,
) -> Tensor:
    """Evaluate nuclear forces as an explicit function of parameter ``pval``."""
    upd = {**btree.parameters.params, parameter_key: pval}
    pnode = replace(btree.parameters, params=upd)
    tree = ModelParameterNode(
        parameters=pnode,
        config=btree.config,
        auto_int_level=btree.auto_int_level,
    )
    return system_forces(
        model.setup_functional(numbers, tree),
        positions,
        chrg,
        spin,
        field,
        field_grad,
    )


def system_parameter_force_jacobian(
    model: Model,
    numbers: Tensor,
    positions: Tensor,
    parameter_key: str,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return mixed parameter-force Jacobian ``dF(R, theta)/d(theta)``."""
    btree = model.parameter_tree
    if parameter_key not in btree.parameters.params:
        raise KeyError(
            f"Parameter key '{parameter_key}' not found in Model.parameter_tree."
        )
    bparam = btree.parameters.params[parameter_key]
    forces_fn = partial(
        _forces_for_parameter,
        model=model,
        btree=btree,
        numbers=numbers,
        positions=positions,
        parameter_key=parameter_key,
        chrg=chrg,
        spin=spin,
        field=field,
        field_grad=field_grad,
    )
    return torch.func.jacfwd(forces_fn)(bparam).contiguous()


def system_bond_orders(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
) -> Tensor:
    """Return the Wiberg bond order matrix ``(nat, nat)``."""
    res = system.singlepoint(positions, chrg, spin, field, field_grad)
    if res.overlap is None or res.density is None:
        raise RuntimeError("Bond orders require overlap and density matrices.")
    return get_bond_order(res.overlap, res.density, system.ihelp)


def system_vibration(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """Perform vibrational analysis purely via ``System`` transforms."""
    hess = system_hessian(system, positions, chrg, spin, field, field_grad)
    return vib_analysis(
        system.numbers,
        positions,
        hess,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )


def system_ir(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> IRResult:
    """Calculate IR frequencies and intensities purely via ``System`` transforms."""
    vr = system_vibration(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )
    dmu = system_dipole_deriv(system, positions, chrg, spin, field, field_grad)
    return IRResult(vr.freqs, ir_ints(dmu, vr.modes))


def system_raman(
    system: System,
    positions: Tensor,
    chrg: Scalar = defaults.CHRG,
    spin: Scalar | None = defaults.SPIN,
    field: Tensor | None = None,
    field_grad: Tensor | None = None,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> RamanResult:
    """Calculate Raman frequencies, intensities, and depolarization ratios."""
    vr = system_vibration(
        system,
        positions,
        chrg,
        spin,
        field,
        field_grad,
        project_translational=project_translational,
        project_rotational=project_rotational,
    )
    da = system_pol_deriv(system, positions, chrg, spin, field, field_grad)
    ints, depol = raman_ints_depol(da, vr.modes)
    return RamanResult(vr.freqs, ints, depol)


def _pad_1d(items: list[Tensor], width: int) -> Tensor:
    return torch.stack(
        [
            F.pad(t, (0, width - t.shape[-1])) if t.shape[-1] < width else t
            for t in items
        ]
    )


def batch_vibration_from_hessian(
    plan: BatchPlan,
    positions: Tensor,
    hessian: Tensor,
    *,
    project_translational: bool = True,
    project_rotational: bool = True,
) -> VibResult:
    """Run ``vib_analysis`` for 1D or right-padded 2D structures."""
    kw = {
        "project_translational": project_translational,
        "project_rotational": project_rotational,
    }
    if not plan.is_batched:
        return vib_analysis(plan.numbers, positions, hessian, **kw)
    vrs = [
        vib_analysis(
            plan.lane_systems[b].numbers,
            positions[b, : plan.nats[b]],
            hessian[b, : plan.nats[b], :, : plan.nats[b], :],
            **kw,
        )
        for b in range(plan.batch_size)
    ]
    mm, md = max(int(v.freqs.shape[-1]) for v in vrs), 3 * plan.max_nat
    modes = torch.stack(
        [
            F.pad(
                v.modes, (0, mm - v.modes.shape[-1], 0, md - v.modes.shape[-2])
            )
            for v in vrs
        ]
    )
    return VibResult(_pad_1d([v.freqs for v in vrs], mm), modes)


def batch_ir_from_tensors(
    plan: BatchPlan, vr: VibResult, dmu: Tensor
) -> IRResult:
    """Compute IR intensities from 1D or batched ``VibResult`` and ``dmu_dr``."""
    if not plan.is_batched:
        return IRResult(vr.freqs, ir_ints(dmu, vr.modes))
    mm = int(vr.freqs.shape[-1])
    ints = [
        ir_ints(
            dmu[b, :, : plan.nats[b], :], vr.modes[b, : 3 * plan.nats[b], :]
        )
        for b in range(plan.batch_size)
    ]
    return IRResult(vr.freqs, _pad_1d(ints, mm))


def batch_raman_from_tensors(
    plan: BatchPlan, vr: VibResult, da: Tensor
) -> RamanResult:
    """Compute Raman intensities and depolarization ratios for 1D or 2D batches."""
    if not plan.is_batched:
        ints, depol = raman_ints_depol(da, vr.modes)
        return RamanResult(vr.freqs, ints, depol)
    mm = int(vr.freqs.shape[-1])
    ps = [
        raman_ints_depol(
            da[b, :, :, : plan.nats[b], :], vr.modes[b, : 3 * plan.nats[b], :]
        )
        for b in range(plan.batch_size)
    ]
    return RamanResult(
        vr.freqs,
        _pad_1d([p[0] for p in ps], mm),
        _pad_1d([p[1] for p in ps], mm),
    )
