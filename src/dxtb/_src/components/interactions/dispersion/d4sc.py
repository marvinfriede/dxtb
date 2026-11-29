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
Interactions: Self-consistent D4 Dispersion
===========================================

Self-consistent D4 dispersion correction.

The two-body D4 dispersion energy depends on the atomic charges through the
charge scaling of the reference C6 coefficients. In the SCF, the damped
two-body interactions of all reference pairs are precomputed for the
geometry (the dispersion matrix, :func:`build_d4sc_cache`); every iteration
then only contracts it with the charge-dependent reference weights.

The numbers-dependent data (reference C6 coefficients of all atom pairs,
element tables, and the D4 model of :mod:`tad_dftd`) is gathered once into a
:class:`D4SCSetup` (:func:`setup_d4sc`).
"""

from __future__ import annotations

from typing import Any

import torch
from tad_mctc import Structure
from tad_mctc.exceptions import DeviceError
from tad_mctc.tree import Node, child
from tad_mctc.typing import DD, Tensor, get_default_dtype, override

from dxtb import IndexHelper
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb._src.utils.tensors import disable_functorch, normalize_device
from tad_dftd import D4Model, Environment
from tad_dftd import defaults as d4_defaults
from tad_dftd.damping import DampingParam, RationalTwoBody
from tad_dftd.data import GAM, ZEFF
from tad_dftd.data.table import element_table
from tad_dftd.model.d4 import (
    _eval_dispersion2,
    _validate_d4_numbers,
    d4sc_atom_energy,
    d4sc_atom_potential,
    d4sc_dispersion_matrix,
)
from tad_dftd.model.weights import _d4_cngw, dzeta, zeta
from tad_dftd.ncoord import coordination_number
from tad_dftd.reference.d4 import D4Reference, load_d4

from ..base import Interaction, InteractionCache

__all__ = [
    "D4SCSetup",
    "DispersionD4SC",
    "DispersionD4SCCache",
    "LABEL_DISPERSIOND4SC",
    "build_d4sc_cache",
    "build_d4sc_energy_cache",
    "new_d4sc",
    "setup_d4sc",
]


LABEL_DISPERSIOND4SC = "DispersionD4SC"
"""Label for the :class:`.DispersionD4SC` interaction, coinciding with the class name."""

_D4_REF_CACHE: dict[
    tuple[str, float, float, torch.device | None, torch.dtype], D4Reference
] = {}


def _cached_d4_reference(
    ref_charges: str,
    ga: float,
    gc: float,
    device: torch.device,
    dtype: torch.dtype,
) -> D4Reference:
    """Return cached ``D4Reference`` for ``(ref_charges, ga, gc, device, dtype)``."""
    key = (ref_charges, float(ga), float(gc), normalize_device(device), dtype)
    ref = _D4_REF_CACHE.get(key)
    if ref is None:
        with disable_functorch(), torch.inference_mode(False):
            ref = load_d4(
                qmod=ref_charges, ga=ga, gc=gc, device=device, dtype=dtype
            )
        _D4_REF_CACHE[key] = ref
    return ref


def _d4sc_reference_tables(
    numbers: Tensor,
    model: D4Model,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None:
    """
    Gather the reference tables of the charge scaling for ``numbers``, which
    make the SCF iterations cheaper. Only the plain D4 model with scalar
    charge-scaling parameters and default tables is supported; other models
    return ``None`` and use :func:`_reference_weights`.
    """
    if (
        type(model) is not D4Model
        or model.qmodel not in ("eeq", "gfn2")
        or isinstance(model.ga, Tensor)
        or isinstance(model.gc, Tensor)
        or model.ref is not None
        or model.zeff_table is not None
        or model.gam_table is not None
    ):
        return None
    dev = numbers.device
    ref = _cached_d4_reference(
        model.qmodel, float(model.ga), float(model.gc), dev, dtype
    )
    refn = ref.refn[numbers]
    ngw = ref.ngw[numbers]
    refcn = ref.cn[numbers]
    ir_idx = torch.arange(refcn.shape[-1], device=dev)
    valid_ref = (numbers.unsqueeze(-1) > 0) & (ir_idx < refn.unsqueeze(-1))
    zeff_i = ZEFF(device=dev, dtype=dtype)[numbers].unsqueeze(-1)
    gi = (GAM(device=dev, dtype=dtype)[numbers] * model.gc).unsqueeze(-1)
    qref_eff = ref.q[numbers] + zeff_i
    return ngw, refcn, valid_ref, zeff_i, gi, qref_eff


class D4SCSetup(Node):
    """
    Numbers-dependent data of the self-consistent D4 dispersion.

    The dispersion parameters (a1, a2, ...) are given in the constructor of
    the interaction and copied into the setup.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    param: dict[str, Tensor] = child()
    """Dispersion parameters."""

    model: D4Model = child()
    """
    D4 model: reference charges, charge scaling, element tables, cutoffs, and
    counting function of the coordination number.
    """

    rc6: Tensor = child()
    """
    Reference C6 coefficients of all atom pairs (shape:
    ``(..., nat, nat, nref, nref)``).
    """

    rcov: Tensor = child()
    """Covalent radii of all atoms (shape: ``(..., nat)``)."""

    r4r2: Tensor = child()
    """Expectation values r4/r2 of all atoms (shape: ``(..., nat)``)."""

    pair_weight: Tensor = child()
    """
    Electronegativity weights of the pair counts in the coordination number
    (shape: ``(..., nat, nat)``).
    """


def setup_d4sc(component: DispersionD4SC, numbers: Tensor) -> D4SCSetup:
    """
    Gather the numbers-dependent data for the dispersion matrix and the
    charge-dependent reference weights.

    Parameters
    ----------
    component : DispersionD4SC
        Self-consistent D4 dispersion interaction.
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).

    Returns
    -------
    D4SCSetup
        Setup for the self-consistent D4 dispersion.
    """
    model = component.model
    dtype = next(
        (value.dtype for value in component.param.values()),
        get_default_dtype(),
    )
    like = torch.empty(0, device=numbers.device, dtype=dtype)

    # electronegativity weights of the coordination number (as in D4)
    en = element_table(model.en_table, "en_table", like)[numbers]
    endiff = torch.abs(en.unsqueeze(-2) - en.unsqueeze(-1))
    pair_weight = d4_defaults.D4_K4 * torch.exp(
        -((endiff + d4_defaults.D4_K5) ** 2.0) / d4_defaults.D4_K6
    )

    ref = _model_reference(model, like)
    return D4SCSetup(
        numbers=numbers.clone(),
        param={name: value.clone() for name, value in component.param.items()},
        model=model,
        rc6=ref.c6[numbers.unsqueeze(-1), numbers.unsqueeze(-2)],
        rcov=element_table(model.rcov_table, "rcov_table", like)[numbers],
        r4r2=element_table(model.r4r2_table, "r4r2_table", like)[numbers],
        pair_weight=pair_weight,
    )


def _model_reference(model: D4Model, like: Tensor) -> D4Reference:
    """Reference data of ``model`` on the device and dtype of ``like``."""
    if model.ref is not None:
        return model.ref
    if isinstance(model.ga, Tensor) or isinstance(model.gc, Tensor):
        return load_d4(
            qmod=model.qmodel,
            ga=model.ga,
            gc=model.gc,
            device=like.device,
            dtype=like.dtype,
        )
    return _cached_d4_reference(
        model.qmodel, float(model.ga), float(model.gc), like.device, like.dtype
    )


def _reference_weights(
    model: D4Model,
    numbers: Tensor,
    cn: Tensor,
    q: Tensor,
    *,
    with_dgwdq: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Charge-dependent reference weights (and their charge derivatives) from
    the D4 model, so that a subclass of the model can change them.
    """
    # The positions only give the element tables and the reference data
    # their device and dtype.
    structure = Structure(
        numbers=numbers, positions=cn.new_zeros((*cn.shape, 3))
    )
    return model.weights(
        structure, Environment(cn=cn, q=q), with_dgwdq=with_dgwdq
    )


def _d4sc_cn_and_gwk(
    setup: D4SCSetup,
    positions: Tensor,
    ref_tabs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None,
) -> tuple[Tensor, Tensor | None]:
    """Compute D4SC coordination numbers and Gaussian reference weights."""
    cn = coordination_number(
        setup.numbers,
        positions,
        counting_function=setup.model.counting_function,
        rcov=setup.rcov,
        cutoff=setup.model.cutoff.cn,
        pair_weight=setup.pair_weight,
    )
    if ref_tabs is None:
        return cn, None
    ngw, refcn, valid_ref, _, _, _ = ref_tabs
    dcn = cn.to(torch.float64).unsqueeze(-1) - refcn.to(torch.float64)
    wf = setup.model.wf
    wf_arg = (
        wf.unsqueeze(-1)
        if isinstance(wf, Tensor) and wf.ndim == cn.ndim
        else wf
    )
    gwk = _d4_cngw(
        dcn * dcn, wf_arg, ngw, refcn, valid_ref, orig_dtype=cn.dtype
    )
    return cn, gwk


def build_d4sc_cache(
    setup: D4SCSetup, positions: Tensor
) -> DispersionD4SCCache:
    """Build fresh geometry-dependent D4SC data for one evaluation."""
    numbers = setup.numbers
    model = setup.model
    ref_tabs = _d4sc_reference_tables(numbers, model, setup.rcov.dtype)
    cn, gwk = _d4sc_cn_and_gwk(setup, positions, ref_tabs)
    # tblite: disp/d4.f90::get_dispersion_matrix
    # Multiply two-body damping with un-weighted reference C6 coefficients so
    # charge-dependent zeta weights can be updated self-consistently in SCF.
    dispmat = d4sc_dispersion_matrix(
        numbers,
        positions,
        setup.param,
        setup.r4r2,
        setup.rc6,
        cutoff=d4_defaults.D4_DISP2_CUTOFF,
    )
    disp_2d = valid_ref = zeff_i = gi = qref_eff = None
    if ref_tabs is not None:
        _, _, valid_ref, zeff_i, gi, qref_eff = ref_tabs
        nat, nref = dispmat.shape[-3], dispmat.shape[-1]
        disp_2d = (
            dispmat.movedim(-2, -3)
            .contiguous()
            .reshape(*dispmat.shape[:-4], nat * nref, nat * nref)
        )

    return DispersionD4SCCache(
        cn=cn,
        dispmat=dispmat,
        numbers=numbers,
        rc6=setup.rc6,
        model=model,
        gwk=gwk,
        disp_2d=disp_2d,
        valid_ref=valid_ref,
        zeff_i=zeff_i,
        gi=gi,
        qref_eff=qref_eff,
    )


def build_d4sc_energy_cache(
    setup: D4SCSetup, positions: Tensor
) -> DispersionD4SCCache:
    """Build factored ``(nat, nat)`` unit-``C6`` D4SC cache for energy AD.

    Why factoring ``C6`` before two-body damping accelerates ``jacrev(grad)``:
    Contracting the geometry-independent ``(nat, nat, nref, nref)`` ``rc6``
    table with ``(nat, nref)`` weights first yields an ``(nat, nat)`` ``C6``
    matrix (``49x`` smaller than the 4D ``dispmat``), avoiding ``O(3*nat^3*nref^2)``
    cotangent buffers while producing identical atom-resolved energies through
    ``DispersionD4SC.get_energy``.
    """
    ref_tabs = _d4sc_reference_tables(
        setup.numbers, setup.model, setup.rcov.dtype
    )
    if ref_tabs is None:
        return build_d4sc_cache(setup, positions)
    _, _, valid_ref, zeff_i, gi, qref_eff = ref_tabs
    cn, gwk = _d4sc_cn_and_gwk(setup, positions, ref_tabs)
    numbers = _validate_d4_numbers(setup.numbers)
    param = setup.param
    s6_val = (
        0.0
        if ("s6" in param and param["s6"] is None and param.get("rs6") is None)
        else (d4_defaults.D4_S6 if param.get("s6") is None else param["s6"])
    )
    s8_val = (
        0.0
        if (param.get("s8") is None and param.get("rs8") is None)
        else (d4_defaults.D4_S8 if param.get("s8") is None else param["s8"])
    )
    dparam = DampingParam.from_dict(
        {
            "a1": d4_defaults.A1,
            "a2": d4_defaults.A2,
            **param,
            "s6": s6_val,
            "s8": s8_val,
        }
    )
    nat = int(numbers.shape[-1])
    unit_c6 = positions.new_ones((*positions.shape[:-2], nat, nat))
    edisp_unit = _eval_dispersion2(
        Structure(
            numbers=numbers.expand(positions.shape[:-1]), positions=positions
        ),
        dparam,
        unit_c6,
        None,
        RationalTwoBody(),
        r4r2=setup.r4r2,
        cutoff=d4_defaults.D4_DISP2_CUTOFF,
        as_matrix=True,
    )
    return DispersionD4SCCache(
        cn=cn,
        dispmat=edisp_unit,
        numbers=setup.numbers,
        rc6=setup.rc6,
        model=setup.model,
        gwk=gwk,
        edisp_unit=edisp_unit,
        valid_ref=valid_ref,
        zeff_i=zeff_i,
        gi=gi,
        qref_eff=qref_eff,
    )


class DispersionD4SCCache(InteractionCache):
    """
    Restart data for the :class:`.DispersionD4SC` interaction.

    Note
    ----
    The dispersion parameters (a1, a2, ...) are given in the dispersion
    class constructor.
    """

    cn: Tensor = child()
    """Coordination number of every atom."""

    dispmat: Tensor = child()
    """
    Dispersion matrix. This quantity is almost equal to the dispersion energy,
    except for multiplication with C6 and C8.
    """

    numbers: Tensor = child(keep_dtype=True)
    """Atomic numbers for all atoms in the system (shape: ``(..., nat)``)."""

    rc6: Tensor = child()
    """
    Reference C6 coefficients of all atom pairs (shape:
    ``(..., nat, nat, nref, nref)``).
    """

    model: D4Model = child()
    """D4 model of the setup."""

    gwk: Tensor | None = child(default=None)
    disp_2d: Tensor | None = child(default=None)
    edisp_unit: Tensor | None = child(default=None)
    valid_ref: Tensor | None = child(default=None, keep_dtype=True)
    zeff_i: Tensor | None = child(default=None)
    gi: Tensor | None = child(default=None)
    qref_eff: Tensor | None = child(default=None)


class DispersionD4SC(Interaction):
    """
    Self-consistent D4 dispersion correction (:class:`.DispersionD4SC`).
    """

    param: dict[str, Tensor] = child()
    """Dispersion parameters (rational damping)."""

    model: D4Model = child()
    """
    Model for the D4 dispersion correction: reference charges, charge
    scaling, element tables, and cutoff and counting function of the
    coordination number. The two-body interactions always use the D4 default
    cutoff (``tad_dftd.defaults.D4_DISP2_CUTOFF``), as in tblite.
    """

    # pylint: disable=unused-argument
    @override
    def get_cache(
        self,
        *,
        numbers: Tensor | None = None,
        positions: Tensor | None = None,
        ihelp: IndexHelper | None = None,
        **_,
    ) -> DispersionD4SCCache:
        """
        Create restart data for individual interactions.

        Parameters
        ----------
        numbers : Tensor
            Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
        ihelp : IndexHelper
            Index mapping for the basis set.

        Returns
        -------
        DispersionD4SCCache
            Restart data for the interaction.

        Note
        ----
        If the :class:`.DispersionD4SC` interaction is evaluated within the
        :class:`dxtb.components.InteractionList`, ``positions`` will be passed
        as an argument, too. Hence, it is necessary to absorb the ``positions``
        in the signature of the function (also see
        :meth:`dxtb.components.Interaction.get_cache`).
        """
        if numbers is None:
            raise ValueError(
                "Atomic numbers are required for DispersionD4SC data."
            )
        if positions is None:
            raise ValueError("Positions are required for D4SC data.")
        return build_d4sc_cache(setup_d4sc(self, numbers), positions)

    @override
    def get_monopole_atom_energy(
        self, cache: InteractionCache, qat: Tensor, **_: Any
    ) -> Tensor:
        """
        Calculate the D4 dispersion correction energy.

        Parameters
        ----------
        cache : DispersionD4SCCache
            Restart data for the interaction.
        qat : Tensor
            Atomic charges of all atoms.

        Returns
        -------
        Tensor
            Atomwise D4 dispersion correction energies.
        """
        if not isinstance(cache, DispersionD4SCCache):
            raise TypeError(
                f"Cache in {self.label} is not of type 'DispersionD4SCCache'."
            )

        if (
            cache.gwk is not None
            and cache.valid_ref is not None
            and cache.zeff_i is not None
            and cache.gi is not None
            and cache.qref_eff is not None
        ):
            qmod_eff = qat.unsqueeze(-1) + cache.zeff_i
            z = zeta(
                cache.model.ga,
                cache.gi,
                cache.qref_eff,
                qmod_eff,
                mask=cache.valid_ref,
            )
            weights = cache.gwk * z
            if cache.edisp_unit is not None:
                rw = (cache.rc6 @ weights.unsqueeze(-3).unsqueeze(-1)).squeeze(
                    -1
                )
                c6 = (rw * weights.unsqueeze(-2)).sum(dim=-1)
                return 0.5 * (cache.edisp_unit * c6).sum(dim=-1)
            if cache.disp_2d is not None:
                lead = weights.shape[:-2]
                w_flat = weights.reshape(*lead, -1, 1)
                v_ref = (cache.disp_2d.mT @ w_flat).reshape_as(weights)
                return 0.5 * (v_ref * weights).sum(dim=-1)

        weights = _reference_weights(cache.model, cache.numbers, cache.cn, qat)

        return d4sc_atom_energy(cache.dispmat, weights)

    @override
    def get_monopole_atom_potential(
        self, cache: InteractionCache, qat: Tensor
    ) -> Tensor:
        """
        Calculate the D4 dispersion correction potential.

        Parameters
        ----------
        cache : DispersionD4SCCache
            Restart data for the interaction.
        qat : Tensor
            Atomic charges of all atoms.

        Returns
        -------
        Tensor
            Atomwise dispersion correction potential.
        """
        if not isinstance(cache, DispersionD4SCCache):
            raise TypeError(
                f"Cache in {self.label} is not of type 'DispersionD4SCCache'."
            )

        if (
            cache.gwk is not None
            and cache.disp_2d is not None
            and cache.valid_ref is not None
            and cache.zeff_i is not None
            and cache.gi is not None
            and cache.qref_eff is not None
        ):
            qmod_eff = qat.unsqueeze(-1) + cache.zeff_i
            ga = cache.model.ga
            z = zeta(
                ga, cache.gi, cache.qref_eff, qmod_eff, mask=cache.valid_ref
            )
            dz = dzeta(
                ga, cache.gi, cache.qref_eff, qmod_eff, mask=cache.valid_ref
            )
            weights = cache.gwk * z
            dgwdq = cache.gwk * dz
            lead = weights.shape[:-2]
            w_flat = weights.reshape(*lead, -1, 1)
            v_ref = (cache.disp_2d @ w_flat).reshape_as(weights)
            return (v_ref * dgwdq).sum(dim=-1)

        weights, dgwdq = _reference_weights(
            cache.model, cache.numbers, cache.cn, qat, with_dgwdq=True
        )

        return d4sc_atom_potential(cache.dispmat, weights, dgwdq)


def new_d4sc(
    numbers: Tensor,
    par: Param | ParamModule,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> DispersionD4SC | None:
    """
    Create new instance of :class:`.DispersionD4SC`.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the Structure (shape: ``(..., nat)``).
    par : Param | ParamModule
        Parametrization of an extended tight-binding (xTB) Method.

    Returns
    -------
    DispersionD4SC | None
        Instance of the :class:`.DispersionD4SC` class or ``None`` if
        no :class:`.DispersionD4SC` is used.
    """
    target_device = (
        numbers.device if device is None else normalize_device(device)
    )
    par = as_param_module(par, device=target_device, dtype=dtype)
    if (
        "dispersion" not in par
        or par.is_none("dispersion")
        or par.is_none("dispersion.d4")
        or par.is_false("dispersion.d4.sc")
    ):
        return None

    if device is not None and target_device != numbers.device:
        raise DeviceError(
            f"Passed device ({device}) and device of `numbers` tensor "
            f"({numbers.device}) do not match."
        )
    resolved_dtype = dtype or par.dtype or get_default_dtype()
    assert target_device is not None
    dd: DD = {"device": target_device, "dtype": resolved_dtype}

    param = {
        key: (
            val.to(**dd)
            if isinstance(val := par.get(f"dispersion.d4.{key}"), Tensor)
            else torch.tensor(val, **dd)
        )
        for key in ("a1", "a2", "s6", "s8", "s9", "s10")
    }
    _validate_d4_numbers(numbers)

    # GFN2-xTB uses the GFN2 reference charges of D4
    model = D4Model(qmodel="gfn2")
    return DispersionD4SC(param=param, model=model)
