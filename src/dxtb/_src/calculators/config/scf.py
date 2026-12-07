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
"""Immutable SCF and Fermi smearing configurations."""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from enum import Enum
from math import isfinite
from numbers import Real
from operator import index
from typing import TYPE_CHECKING, Any, TypeVar

import torch
from tad_mctc.typing import Tensor

from dxtb._src.constants import defaults, labels
from dxtb._src.scf.problem import SCFDifferentiation

if TYPE_CHECKING:
    from dxtb._src.scf.converger import SCFConverger
    from dxtb._src.scf.problem import SCFVariable

__all__ = [
    "ConfigFermi",
    "ConfigSCF",
    "SCFConvergenceProfile",
    "SCFDifferentiation",
]

_E = TypeVar("_E", bound=Enum)
_MIXERS = ("broyden", "cdiis", "anderson", "simple", "linear")
_GUESS = {
    labels.GUESS_EEQ: labels.GUESS_EEQ_STRS,
    labels.GUESS_SAD: labels.GUESS_SAD_STRS,
}
_PART = {
    labels.FERMI_PARTITION_EQUAL: labels.FERMI_PARTITION_EQUAL_STRS,
    labels.FERMI_PARTITION_ATOMIC: labels.FERMI_PARTITION_ATOMIC_STRS,
}
_PART_ERR = "Unknown partitioning scheme for the free energy in Fermi smearing"


class SCFConvergenceProfile(str, Enum):
    """Named SCF convergence tolerance presets."""

    STANDARD = "standard"
    TIGHT = "tight"
    HIGHER_ORDER = "higher_order"


def _label(
    val: str | int, name: str, table: dict[int, tuple[str, ...]], unk: str
) -> int:
    if isinstance(val, str):
        for code, strs in table.items():
            if val.casefold() in strs:
                return code
    elif isinstance(val, int) and not isinstance(val, bool):
        if val in table:
            return val
    else:
        raise TypeError(
            f"The {name} must be of type 'int' or 'str', got '{type(val)}'."
        )

    choices = ", ".join(s for strs in table.values() for s in strs)
    raise ValueError(f"{unk} '{val}'. Use one of '{choices}'.")


def _check_label(val: Any, name: str, table: dict[int, Any], unk: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(
            f"The {name} must be an integer label (use `create` for strings), got '{type(val)}'."
        )

    if val not in table:
        raise ValueError(f"{unk} '{val}'.")


def _coerce_enum(val: Any, enum_cls: type[_E], msg: str) -> _E:
    if isinstance(val, enum_cls):
        return val

    try:
        return enum_cls(val)
    except ValueError as exc:
        raise ValueError(msg) from exc


def _check_tol(val: Any, name: str, *, pos: bool) -> None:
    bad = (
        isinstance(val, bool) or not isinstance(val, Real) or not isfinite(val)
    )
    if bad or (val <= 0.0 if pos else val < 0.0):
        raise ValueError(
            f"{name} must be finite and {'positive' if pos else 'non-negative'}."
        )


def _check_int(val: Any, name: str, minimum: int, msg: str) -> int:
    """
    Return the integer ``val`` (also NumPy and other integer types) as
    ``int``. Raise ``TypeError`` for other types (including ``bool``) and
    ``ValueError`` with ``msg`` for values below ``minimum``.
    """
    msg_type = f"{name} must be an integer, got '{type(val).__name__}'."
    if isinstance(val, bool):
        raise TypeError(msg_type)

    try:
        val = index(val)
    except TypeError:
        raise TypeError(msg_type) from None

    if val < minimum:
        raise ValueError(msg)

    return val


def _check_fermi_maxiter(val: Any) -> int:
    return _check_int(
        val, "Fermi maxiter", 0, "Fermi maxiter must be non-negative."
    )


def _check_fermi_diff_order(val: Any) -> int:
    return _check_int(
        val,
        "The derivative order of the Fermi occupations",
        0,
        "The derivative order of the Fermi occupations must not be "
        f"negative ({val}).",
    )


def _check_etemp(val: Any) -> None:
    """
    Check that the electronic temperature is a finite non-negative real
    number (also NumPy scalars) or real scalar tensor.
    """
    if isinstance(val, Tensor):
        bad_type = (
            val.numel() != 1 or val.dtype is torch.bool or val.is_complex()
        )
    else:
        bad_type = isinstance(val, bool) or not isinstance(val, Real)

    if bad_type:
        raise TypeError(
            "The electronic temperature must be a real number or a real "
            f"scalar tensor, got '{type(val).__name__}'."
        )

    v = float(val.detach() if isinstance(val, Tensor) else val)
    if not isfinite(v) or v < 0.0:
        raise ValueError("Electronic Temperature must be non-negative.")


@dataclass(frozen=True, kw_only=True)
class ConfigFermi:
    """Immutable configuration for electronic Fermi smearing."""

    etemp: float | int = defaults.FERMI_ETEMP
    maxiter: int = defaults.FERMI_MAXITER
    thresh: float | int | None = defaults.FERMI_THRESH
    diff_order: int = defaults.FERMI_DIFF_ORDER
    partition: int = defaults.FERMI_PARTITION

    def __post_init__(self) -> None:
        _check_etemp(self.etemp)
        _check_fermi_maxiter(self.maxiter)
        _check_fermi_diff_order(self.diff_order)
        _check_label(self.partition, "partition", _PART, _PART_ERR)

    @classmethod
    def create(
        cls,
        *,
        etemp: float | int = defaults.FERMI_ETEMP,
        maxiter: int = defaults.FERMI_MAXITER,
        thresh: float | int | None = defaults.FERMI_THRESH,
        diff_order: int = defaults.FERMI_DIFF_ORDER,
        partition: str | int = defaults.FERMI_PARTITION,
    ) -> ConfigFermi:
        """
        Create ``ConfigFermi`` from user string or integer input. NumPy and
        other integer types are stored as ``int``.
        """
        p = _label(partition, "partition", _PART, _PART_ERR)
        return cls(
            etemp=etemp,
            maxiter=_check_fermi_maxiter(maxiter),
            thresh=thresh,
            diff_order=_check_fermi_diff_order(diff_order),
            partition=p,
        )

    def info(self) -> dict[str, dict[str, None | float | int | str]]:
        """Return formatted Fermi settings summary."""
        return {
            "Fermi Smearing": {
                "Temperature": self.etemp,
                "Maxiter": self.maxiter,
                "Threshold": self.thresh,
                "Derivative order": self.diff_order,
                "Partioning": labels.FERMI_PARTITION_MAP[self.partition],
            }
        }


@dataclass(frozen=True, kw_only=True)
class _ConfigSCFBase:
    method: int = defaults.METHOD
    guess: int = defaults.GUESS
    maxiter: int = defaults.MAXITER
    mixer: str | SCFConverger = "broyden"
    variable: str | SCFVariable | None = None
    differentiation: SCFDifferentiation = SCFDifferentiation.IMPLICIT
    convergence: SCFConvergenceProfile = SCFConvergenceProfile.STANDARD
    mix_guess: bool = defaults.MIX_GUESS
    damp: float = defaults.DAMP
    damp_dynamic: bool = defaults.DAMP_DYNAMIC
    damp_dynamic_factor: float = defaults.DAMP_DYNAMIC_FACTOR
    x_atol: float | None = None
    x_atol_max: float | None = None
    response_rtol: float = 1.0e-10
    response_atol: float = 1.0e-12
    response_maxiter: int | None = None
    force_convergence: bool = defaults.SCF_FORCE_CONVERGENCE
    fermi: ConfigFermi = field(default_factory=ConfigFermi)


_SCF_DEFAULTS: dict[str, Any] = {
    f.name: (None if f.default is MISSING else f.default)
    for f in fields(_ConfigSCFBase)
}


@dataclass(frozen=True, init=False)
class ConfigSCF(_ConfigSCFBase):
    """Flattened immutable SCF configuration."""

    def __init__(self, **kwargs: Any) -> None:
        from dxtb._src.scf.cdiis import CDIISConverger
        from dxtb._src.scf.converger import SCFConverger
        from dxtb._src.scf.problem import SCFVariable

        unk = sorted(set(kwargs) - set(_SCF_DEFAULTS))
        if unk:
            raise TypeError(
                f"ConfigSCF() got an unexpected keyword argument {unk[0]!r}"
            )

        kw = {**_SCF_DEFAULTS, **kwargs}

        _check_label(kw["guess"], "guess", _GUESS, "Unknown guess method")
        mixer = kw["mixer"]
        if isinstance(mixer, str):
            key = mixer.casefold().strip()
            if key not in _MIXERS:
                choices = ", ".join(repr(m) for m in _MIXERS)
                raise ValueError(
                    f"Unknown SCF mixer {mixer!r}. Choose from {choices}."
                )

            kw["mixer"], is_cdiis = key, key == "cdiis"
        elif isinstance(mixer, SCFConverger):
            is_cdiis = isinstance(mixer, CDIISConverger)
        else:
            raise TypeError(
                "mixer must be a mixer name or an SCFConverger instance."
            )

        variable = kw["variable"]
        if variable is None:
            kw["variable"] = (
                SCFVariable.FOCK if is_cdiis else SCFVariable.POTENTIAL
            )
        elif isinstance(variable, (SCFVariable, str)):
            vin = (
                variable.casefold().strip()
                if isinstance(variable, str)
                else variable
            )
            kw["variable"] = _coerce_enum(
                vin,
                SCFVariable,
                "variable must be 'potential', 'charge', or 'fock'.",
            )
        else:
            raise TypeError("variable must be a string or SCFVariable.")

        if is_cdiis and kw["variable"] is not SCFVariable.FOCK:
            raise ValueError("CDIIS mixer requires variable='fock'.")

        kw["differentiation"] = _coerce_enum(
            kw["differentiation"],
            SCFDifferentiation,
            "differentiation must be 'implicit' or 'unrolled'.",
        )
        conv = _coerce_enum(
            kw["convergence"],
            SCFConvergenceProfile,
            "convergence must be 'standard', 'tight', or 'higher_order'.",
        )
        kw["convergence"] = conv
        tols = {
            SCFConvergenceProfile.STANDARD: (
                defaults.X_ATOL,
                defaults.X_ATOL_MAX,
            ),
            SCFConvergenceProfile.TIGHT: (1.0e-10, 1.0e-10),
            SCFConvergenceProfile.HIGHER_ORDER: (1.0e-12, 1.0e-12),
        }[conv]
        kw["x_atol"] = tols[0] if kw["x_atol"] is None else kw["x_atol"]
        kw["x_atol_max"] = (
            tols[1] if kw["x_atol_max"] is None else kw["x_atol_max"]
        )
        kw["fermi"] = ConfigFermi() if kw["fermi"] is None else kw["fermi"]

        kw["maxiter"] = _check_int(
            kw["maxiter"],
            "maxiter",
            0,
            "The SCF solver requires maxiter >= 0.",
        )

        _check_tol(kw["response_rtol"], "response_rtol", pos=True)
        _check_tol(kw["response_atol"], "response_atol", pos=False)
        if kw["response_maxiter"] is not None:
            kw["response_maxiter"] = _check_int(
                kw["response_maxiter"],
                "response_maxiter",
                1,
                "response_maxiter must be None or a positive integer.",
            )

        super().__init__(**kw)

    @classmethod
    def create(
        cls,
        *,
        guess: str | int = defaults.GUESS,
        differentiation: str | SCFDifferentiation | None = None,
        fermi_etemp: float | int = defaults.FERMI_ETEMP,
        fermi_maxiter: int = defaults.FERMI_MAXITER,
        fermi_thresh: float | int | None = defaults.FERMI_THRESH,
        fermi_diff_order: int = defaults.FERMI_DIFF_ORDER,
        fermi_partition: str | int = defaults.FERMI_PARTITION,
        **kwargs: Any,
    ) -> ConfigSCF:
        """Create ``ConfigSCF`` from user string or enum options."""
        if "fermi" in kwargs:
            raise TypeError("Pass 'fermi_*' options to ConfigSCF.create.")

        diff = (
            SCFDifferentiation.IMPLICIT
            if differentiation is None
            else differentiation
        )
        fermi = ConfigFermi.create(
            etemp=fermi_etemp,
            maxiter=fermi_maxiter,
            thresh=fermi_thresh,
            diff_order=fermi_diff_order,
            partition=fermi_partition,
        )
        return cls(
            guess=_label(guess, "guess", _GUESS, "Unknown guess method"),
            differentiation=diff,
            fermi=fermi,
            **kwargs,
        )

    @property
    def requires_iterations(self) -> bool:
        """Return whether the tight-binding Hamiltonian requires iterative SCF."""
        return self.method != labels.GFN0_XTB

    @property
    def mixer_name(self) -> str:
        """Return the canonical lowercase mixer identifier."""
        return (
            self.mixer
            if isinstance(self.mixer, str)
            else type(self.mixer).__name__.removesuffix("Converger").lower()
        )

    @property
    def converger(self) -> SCFConverger:
        """Return the configured ``SCFConverger`` instance."""
        if not isinstance(self.mixer, str):
            return self.mixer

        from dxtb._src.scf import anderson as _a
        from dxtb._src.scf import broyden as _b
        from dxtb._src.scf import cdiis as _c
        from dxtb._src.scf.converger import LinearConverger

        if self.mixer == "broyden":
            return _b.BroydenConverger(_b.BroydenConvergerSettings(max_rank=8))

        if self.mixer == "cdiis":
            return _c.CDIISConverger(_c.CDIISConvergerSettings(max_history=8))

        if self.mixer == "anderson":
            s = _a.AndersonConvergerSettings(
                damp_init=0.1,
                generations=5,
                soft_start=True,
                diagonal_offset=0.01,
            )
            return _a.AndersonConverger(s)

        if self.mixer in ("simple", "linear"):
            return LinearConverger()

        raise ValueError(f"Unknown SCF mixer {self.mixer!r}.")

    def info(self) -> dict[str, Any]:
        """Return formatted SCF settings summary."""
        assert isinstance(self.variable, Enum)
        settings = getattr(self.converger, "settings", None)
        mlbl = (
            "SCF not required"
            if not self.requires_iterations
            else f"{self.mixer_name} / {self.variable.value}"
        )
        return {
            "SCF Options": {
                "TB Method": labels.GFN_XTB_MAP[self.method],
                "Guess Method": labels.GUESS_MAP[self.guess],
                "Mixer": mlbl,
                "Variable": self.variable.value,
                "Mixer settings": (
                    None if settings is None else asdict(settings)
                ),
                "Differentiation": self.differentiation.value,
                "Convergence profile": self.convergence.value,
                "Max iterations": self.maxiter,
                "Mix guess": self.mix_guess,
                "Damping": self.damp,
                "Dynamic damping": self.damp_dynamic,
                "Dynamic damping factor": self.damp_dynamic_factor,
                "Fixed-point L2 tolerance": self.x_atol,
                "Fixed-point max tolerance": self.x_atol_max,
                "Response rtol": self.response_rtol,
                "Response atol": self.response_atol,
                "Response maxiter": self.response_maxiter,
                "Force convergence": self.force_convergence,
                **self.fermi.info(),
            }
        }
