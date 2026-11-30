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
xTB Hamiltonians: GFN2-xTB
==========================

GFN2-xTB H0 specification and model builder.

References
----------
- C. Bannwarth, S. Ehlert, S. Grimme, *J. Chem. Theory Comput.*, **2019**,
  15, 1652-1671. DOI: `10.1021/acs.jctc.8b01176
  <https://doi.org/10.1021/acs.jctc.8b01176>`__
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tad_mctc import storch
from tad_mctc.ncoord import CNModel, cn_gfn2
from tad_mctc.typing import DD, Tensor

from dxtb import IndexHelper, labels
from dxtb._src.components.classicals import Classical
from dxtb._src.components.interactions import Interaction
from dxtb._src.param import Param, ParamModule, as_param_module
from dxtb.config import Config, ConfigSCF

from .h0 import (
    _UNSET,
    ANGULAR_LABELS,
    PAD,
    H0Setup,
    _gather_common_h0,
    _shell_pair_param,
    _validate_h0_inputs,
)

if TYPE_CHECKING:
    from dxtb._src.calculators.model import Model

__all__ = [
    "gather_gfn2_hscale",
    "new_gfn2_model",
    "setup_gfn2_h0",
]


def gather_gfn2_hscale(
    unique: Tensor,
    ihelp: IndexHelper,
    par: ParamModule,
    dd: DD,
) -> Tensor:
    r"""
    Obtain the GFN2-xTB shell-pair off-site scaling factor ``hscale`` weighted
    by Slater exponents.

    Implements the Slater-exponent weighting factor :math:`Y(\zeta_l^A, \zeta_m^B)`
    from Eq. 37 of C. Bannwarth, S. Ehlert, S. Grimme, *J. Chem. Theory Comput.*
    2019, 15, 1652-1671:

    .. math::

        Y(\zeta_l^A, \zeta_m^B) =
            \left(\frac{2\sqrt{\zeta_l^A \zeta_m^B}}
            {\zeta_l^A + \zeta_m^B}\right)^{w_{\mathrm{exp}}}

    Parameters
    ----------
    unique : Tensor
        Unique atomic numbers in the system.
    ihelp : IndexHelper
        Index mapping for the basis set.
    par : ParamModule
        GFN2-xTB parametrization module.
    dd : DD
        Target device and floating-point dtype dictionary.

    Returns
    -------
    Tensor
        Shell-pair off-site scaling matrix of shape ``(nushell, nushell)``.
    """
    angular = ihelp.unique_angular
    angular_labels = [ANGULAR_LABELS.get(int(ang), PAD) for ang in angular]
    shell = par.get("hamiltonian.xtb.shell")
    wexp = par.get("hamiltonian.xtb.wexp").to(**dd)

    # ----------------------
    # Eq.37: Y(z^A_l, z^B_m)
    # ----------------------
    zeta = par.get_elem_param(unique, "slater", pad_val=PAD).to(**dd)
    zi, zj = zeta.unsqueeze(-1), zeta.unsqueeze(-2)
    zmat = storch.safe_pow(
        2 * storch.safe_divide(storch.safe_sqrt(zi * zj), zi + zj), wexp
    )

    result = torch.ones((len(angular), len(angular)), **dd)
    for i, label_i in enumerate(angular_labels):
        for j, label_j in enumerate(angular_labels):
            # Since the parametrization only contains "sp" (not "ps"),
            # we need to check both.
            # For some reason, the parametrization does not contain "sp"
            # or "ps", although the value is calculated from "ss" and "pp",
            # and hence, always the same. The paper, however, specifically
            # mentions this.
            # tblite: xtb/gfn2.f90::new_gfn2_h0spec
            value = _shell_pair_param(shell, label_i, label_j, dd)
            if value is None and PAD in (label_i, label_j):
                value = torch.tensor(1.0, **dd)  # dummy for padding
            elif value is None:
                kii = _shell_pair_param(shell, label_i, label_i, dd)
                kjj = _shell_pair_param(shell, label_j, label_j, dd)
                if kii is None or kjj is None:
                    raise KeyError(
                        "GFN2 Core Hamiltonian: missing shell parameters "
                        f"'{label_i}{label_i}'/'{label_j}{label_j}'."
                    )
                value = 0.5 * (kii + kjj)

            result[i, j] = value * zmat[i, j]
    return result


def setup_gfn2_h0(
    numbers: Tensor,
    par: ParamModule,
    ihelp: IndexHelper,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    cn: Any = _UNSET,
) -> H0Setup:
    """
    Gather composition-dependent GFN2-xTB H0 data.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system (shape: ``(..., nat)``).
    par : ParamModule
        GFN2-xTB parametrization module.
    ihelp : IndexHelper
        Helper class for indexing.
    device : torch.device | None, optional
        Target device. Defaults to ``numbers.device``.
    dtype : torch.dtype | None, optional
        Target floating-point dtype. Defaults to ``par.dtype``.
    cn : CNModel | Callable | None, optional
        Coordination-number model or callable. Defaults to GFN2 CN.

    Returns
    -------
    H0Setup
        Composition-dependent GFN2-xTB H0 container.
    """
    dd = _validate_h0_inputs(
        "gfn2", numbers, par, ihelp, device=device, dtype=dtype
    )
    # For GFN2-xTB all shells belong to the valence shell (no second H
    # s-shell), so the valence mask of the parametrization is all True.
    common = _gather_common_h0(numbers, par, dd=dd)
    hscale = gather_gfn2_hscale(common["unique"], ihelp, par, dd)

    # coordination number function (GFN2 double-exponential counting function)
    cn_fn = cn_gfn2 if cn is _UNSET else cn
    if isinstance(cn_fn, CNModel):
        cn_fn = cn_fn.to(**dd)
    return H0Setup(
        ihelp=ihelp,
        hscale=hscale,
        cn=cn_fn,
        **common,
    )


def new_gfn2_model(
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
    Create a GFN2-xTB :class:`~dxtb._src.calculators.model.Model`.

    Parameters
    ----------
    par : Param | ParamModule | None, optional
        GFN2-xTB parametrization. Defaults to built-in :data:`dxtb.GFN2_XTB`.
    config : Config | None, optional
        Model configuration. Defaults to GFN2-xTB defaults.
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
        Configured GFN2-xTB model.
    """
    from dxtb import GFN2_XTB
    from dxtb._src.calculators.model import Model

    pm = as_param_module(
        GFN2_XTB if par is None else par, device=device, dtype=dtype
    )
    cfg = (
        Config(scf=ConfigSCF(method=labels.GFN2_XTB))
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
