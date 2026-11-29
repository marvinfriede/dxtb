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
xTB Hamiltonians: GFN1-xTB
==========================

GFN1-xTB H0 specification and model builders.

References
----------
- S. Grimme, C. Bannwarth, P. Shushkov, *J. Chem. Theory Comput.*, **2017**,
  13, 1989-2009. DOI: `10.1021/acs.jctc.7b00118
  <https://doi.org/10.1021/acs.jctc.7b00118>`__
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any

import torch
from tad_mctc.ncoord import CNModel, cn_d3
from tad_mctc.typing import DD, Tensor

from dxtb import IndexHelper, labels
from dxtb._src.components import classicals as _cls
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.components.interactions import coulomb as _coul
from dxtb._src.constants import defaults
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb.config import Config, ConfigSCF

from .h0 import (
    _UNSET,
    ANGULAR_LABELS,
    PAD,
    H0Setup,
    _gather_common_h0,
    _resolve_h0_inputs,
)

if TYPE_CHECKING:
    from dxtb._src.calculators.model import Model

__all__ = [
    "gather_gfn1_hscale",
    "gfn1_components",
    "new_gfn1_model",
    "setup_gfn1_h0",
]


def gather_gfn1_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    valence: Tensor,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    r"""
    Obtain the GFN1-xTB shell-pair off-site scaling factor ``hscale``.

    Implements Eqs. 23, 26, and 27 of S. Grimme, C. Bannwarth, P. Shushkov,
    *J. Chem. Theory Comput.* 2017, 13, 1989-2009:

    .. math::

        k_{ll'} =
        \begin{cases}
            k_{ll'}^\text{param}
                \;\text{or}\; \tfrac{1}{2}(k_l + k_{l'}),
                & l, l' \in \text{valence (Eq. 26)} \\
            \tfrac{1}{2}(k_l + k_{l'})\;\text{with}\; k_{2s}^{\mathrm{H}} = k_{\mathrm{pol}},
                & \text{non-valence H } 2s \text{ shell (Eq. 27)}
        \end{cases}

    Parameters
    ----------
    unique : Tensor
        Unique atomic numbers in the system (unused by GFN1 ``hscale``).
    ihelp : IndexHelper
        Index mapping for the basis set.
    valence : Tensor
        Boolean mask indicating valence shells (``False`` only for hydrogen's
        second :math:`s`-function).
    par : ParamModule
        GFN1-xTB parametrization module.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    Tensor
        Symmetric shell-pair off-site scaling matrix of shape
        ``(nushell, nushell)``.
    """
    del unique
    if par.is_none("hamiltonian"):
        raise RuntimeError("Parametrization does not specify Hamiltonian.")

    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    kpol = par.get("hamiltonian.xtb.kpol").to(**dd)

    # -------------------------
    # Eq.27: k_pol (H 2s shell)
    # -------------------------
    # precompute kii values outside loop (slightly faster)
    kii: list[Tensor] = []
    for i, label in enumerate(angular_labels):
        # For non-valence shells, use kpol
        if valence[i] == 0:
            kii.append(kpol)
        elif f"{label}{label}" in shell:
            # Use view(-1)[0] to keep the value as a tensor.
            kii.append(shell[f"{label}{label}"].param.view(-1)[0].to(**dd))
        else:
            kii.append(torch.tensor(1.0, **dd))

    # -----------------------------------
    # Eqs.26-27: k_{ll'} = (k_l + k_l')/2
    # -----------------------------------
    result = torch.empty((len(angular), len(angular)), **dd)
    for i in range(len(angular)):
        for j in range(i + 1):
            # only if both belong to the valence shell,
            # we will read from the parametrization
            if valence[i] == 1 and valence[j] == 1:
                # check both "sp" and "ps"
                key1 = f"{angular_labels[i]}{angular_labels[j]}"
                key2 = f"{angular_labels[j]}{angular_labels[i]}"
                if key1 in shell:
                    value = shell[key1].param.view(-1)[0].to(**dd)
                elif key2 in shell:
                    value = shell[key2].param.view(-1)[0].to(**dd)
                else:
                    value = (kii[i] + kii[j]) / 2.0
            else:
                value = (kii[i] + kii[j]) / 2.0

            # Assign symmetrically.
            result[i, j] = value
            result[j, i] = value
    return result


def setup_gfn1_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """
    Gather composition-dependent GFN1-xTB H0 data.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        GFN1-xTB parametrization module.
    ihelp : IndexHelper
        Helper class for indexing.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.
    cn : CNModel | Callable | None, optional
        Coordination-number model or callable. Defaults to D3 exponential CN.

    Returns
    -------
    H0Setup
        Composition-dependent GFN1-xTB H0 container.
    """
    _, dd = _resolve_h0_inputs(
        numbers,
        par,
        ihelp,
        device=device,
        dtype=dtype,
        expected_method="gfn1",
    )
    # Include valence-shell mask for GFN1's polarizing second H s-function
    common = _gather_common_h0(numbers, par, ihelp, dd=dd, element_pad=PAD)
    hscale = gather_gfn1_hscale(
        common["unique"], ihelp, common["valence"], par, dd
    )

    # coordination number function (D3 exponential counting function)
    cn_fn = cn_d3 if cn is _UNSET else cn
    if isinstance(cn_fn, CNModel):
        cn_fn = cn_fn.to(**dd)
    return H0Setup(
        method="gfn1",
        ihelp=ihelp,
        hscale=hscale,
        cn=cn_fn,
        **common,
    )


def gfn1_components(
    numbers: Tensor,
    par: ParamModule,
    *,
    exclude: Collection[str] = (),
    dd: DD,
) -> tuple[tuple[Classical, ...], tuple[Interaction, ...]]:
    """
    Instantiate built-in classical and interaction components for GFN1-xTB.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        GFN1-xTB parametrization module.
    exclude : Collection[str], optional
        Component names to omit (``"hal"``, ``"disp"``, ``"rep"``, ``"es2"``,
        ``"es3"``). Defaults to ``()``.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    tuple[tuple[Classical, ...], tuple[Interaction, ...]]
        Classical terms (halogen, dispersion, repulsion) and self-consistent
        interactions (ES2, ES3).
    """
    exc = set(exclude)
    uniq = torch.unique(numbers)
    c0 = torch.tensor(defaults.CHRG, **dd)
    raw_cls = (
        None if {"all", "hal"} & exc else _cls.new_halogen(uniq, par, **dd),
        (
            None
            if {"all", "disp"} & exc
            else _cls.new_dispersion(numbers, par, charge=c0, **dd)
        ),
        None if {"all", "rep"} & exc else _cls.new_repulsion(uniq, par, **dd),
    )
    raw_int = (
        None if {"all", "es2"} & exc else _coul.new_es2(uniq, par, **dd),
        None if {"all", "es3"} & exc else _coul.new_es3(uniq, par, **dd),
    )
    return (
        tuple(c for c in raw_cls if c is not None),
        tuple(i for i in raw_int if i is not None),
    )


def new_gfn1_model(
    *,
    par: Param | ParamModule | None = None,
    config: Config | None = None,
    classical: tuple[Classical, ...] = (),
    interaction: tuple[Interaction, ...] = (),
    auto_int_level: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Model:
    """
    Create a GFN1-xTB :class:`~dxtb._src.calculators.model.Model`.

    Parameters
    ----------
    par : Param | ParamModule | None, optional
        GFN1-xTB parametrization. Defaults to built-in :data:`dxtb.GFN1_XTB`.
    config : Config | None, optional
        Model configuration. Defaults to GFN1-xTB defaults.
    classical : tuple[Classical, ...], optional
        Additional classical components. Defaults to ``()``.
    interaction : tuple[Interaction, ...], optional
        Additional self-consistent interactions. Defaults to ``()``.
    auto_int_level : bool, optional
        Automatically promote integral level to satisfy components.
        Defaults to ``True``.
    device : torch.device | None, optional
        Target device for parameter conversion. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Target dtype for parameter conversion. Defaults to ``None``.

    Returns
    -------
    Model
        Configured GFN1-xTB model.
    """
    from dxtb import GFN1_XTB
    from dxtb._src.calculators.model import Model

    pm = as_param_module(
        GFN1_XTB if par is None else par, device=device, dtype=dtype
    )
    cfg = (
        Config(scf=ConfigSCF(method=labels.GFN1_XTB))
        if config is None
        else config
    )
    return Model(
        par=pm,
        config=cfg,
        classical=classical,
        interaction=interaction,
        auto_int_level=auto_int_level,
    )
