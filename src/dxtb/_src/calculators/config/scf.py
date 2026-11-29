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

from dataclasses import asdict, dataclass, field
from enum import Enum
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, TypeVar

from dxtb._src.constants import defaults, labels
from dxtb._src.typing import Any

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
_MIXER_CHOICES = ("broyden", "cdiis", "anderson", "simple", "linear")
_GUESS = {
    labels.GUESS_EEQ: labels.GUESS_EEQ_STRS,
    labels.GUESS_SAD: labels.GUESS_SAD_STRS,
}
_PARTITION = {
    labels.FERMI_PARTITION_EQUAL: labels.FERMI_PARTITION_EQUAL_STRS,
    labels.FERMI_PARTITION_ATOMIC: labels.FERMI_PARTITION_ATOMIC_STRS,
}


class SCFConvergenceProfile(str, Enum):
    """Named SCF convergence tolerance presets."""

    STANDARD = "standard"
    TIGHT = "tight"
    HIGHER_ORDER = "higher_order"


class SCFDifferentiation(str, Enum):
    """Derivative policy for SCF calculations."""

    IMPLICIT = "implicit"
    UNROLLED = "unrolled"


def _label(
    value: str | int, name: str, table: dict[int, tuple[str, ...]], unknown: str
) -> int:
    """Convert a string or integer option to its canonical integer label."""
    if isinstance(value, str):
        for code, strs in table.items():
            if value.casefold() in strs:
                return code
    elif isinstance(value, int) and not isinstance(value, bool):
        if value in table:
            return value
    else:
        raise TypeError(
            f"The {name} must be of type 'int' or 'str', but '{type(value)}' was given."
        )
    choices = ", ".join(s for strs in table.values() for s in strs)
    raise ValueError(f"{unknown} '{value}'. Use one of '{choices}'.")


def _check_label(
    value: Any, name: str, table: dict[int, Any], unknown: str
) -> None:
    """Validate that a resolved configuration field holds a known integer label."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"The {name} must be an integer label (use `create` for strings), "
            f"but '{type(value)}' was given."
        )
    if value not in table:
        raise ValueError(f"{unknown} '{value}'.")


def _coerce_enum(value: Any, enum_cls: type[_E], msg: str) -> _E:
    """Coerce ``value`` to ``enum_cls`` or raise ``ValueError(msg)``."""
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as exc:
        raise ValueError(msg) from exc


def _check_tol_float(value: Any, name: str, *, strict_pos: bool) -> None:
    """Validate finite positive or non-negative float tolerance ``value``."""
    bad = (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    )
    if bad or (value <= 0.0 if strict_pos else value < 0.0):
        kind = "positive" if strict_pos else "non-negative"
        raise ValueError(f"{name} must be finite and {kind}.")


@dataclass(frozen=True, kw_only=True)
class ConfigFermi:
    """
    Immutable configuration for electronic Fermi smearing.

    Parameters
    ----------
    etemp : float | int
        Electronic temperature in Kelvin.
    maxiter : int
        Maximum Newton iterations for the Fermi level.
    thresh : float | int | None
        Convergence threshold for the Fermi level.
    diff_order : int
        Maximum exact derivative order of smooth Fermi occupations.
    partition : int
        Free-energy partitioning label (equal or atomic).
    """

    etemp: float | int = defaults.FERMI_ETEMP
    maxiter: int = defaults.FERMI_MAXITER
    thresh: float | int | None = defaults.FERMI_THRESH
    diff_order: int = defaults.FERMI_DIFF_ORDER
    partition: int = defaults.FERMI_PARTITION

    def __post_init__(self) -> None:
        if isinstance(self.diff_order, bool) or not isinstance(
            self.diff_order, int
        ):
            raise TypeError(
                "The derivative order of the Fermi occupations must be of "
                f"type 'int', but '{type(self.diff_order)}' was given."
            )
        if self.diff_order < 0:
            raise ValueError(
                "The derivative order of the Fermi occupations must not be "
                f"negative ({self.diff_order})."
            )
        _check_label(
            self.partition,
            "partition",
            _PARTITION,
            "Unknown partitioning scheme for the free energy in Fermi smearing",
        )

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
        """Create a ``ConfigFermi`` instance from user string or integer input."""
        if not isinstance(diff_order, bool):
            try:
                diff_order = index(diff_order)
            except TypeError:
                pass
        part = _label(
            partition,
            "partition",
            _PARTITION,
            "Unknown partitioning scheme for the free energy in Fermi smearing",
        )
        return cls(
            etemp=etemp,
            maxiter=maxiter,
            thresh=thresh,
            diff_order=diff_order,
            partition=part,
        )

    def info(self) -> dict[str, dict[str, None | float | int | str]]:
        """Return a formatted summary dictionary of Fermi settings."""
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
class ConfigSCF:
    """
    Flattened immutable SCF configuration.

    Parameters
    ----------
    method : int
        Tight-binding method integer label.
    guess : int
        Initial charge guess integer label (EEQ or SAD).
    maxiter : int
        Maximum SCF iterations.
    mixer : str | SCFConverger
        Mixer name (``'broyden'``, ``'cdiis'``, ``'anderson'``, ``'simple'``,
        ``'linear'``) or an ``SCFConverger`` instance.
    variable : str | SCFVariable | None
        Working iterate variable (defaults to ``'fock'`` for CDIIS and
        ``'potential'`` otherwise).
    differentiation : SCFDifferentiation
        Automatic differentiation mode (``'implicit'`` or ``'unrolled'``).
    convergence : SCFConvergenceProfile
        Named residual tolerance preset (``'standard'``, ``'tight'``, or
        ``'higher_order'``).
    """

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

    def __post_init__(self) -> None:
        from dxtb._src.scf.cdiis import CDIISConverger
        from dxtb._src.scf.converger import SCFConverger
        from dxtb._src.scf.problem import SCFVariable

        _check_label(self.guess, "guess", _GUESS, "Unknown guess method")
        if isinstance(self.mixer, str):
            key = self.mixer.casefold().strip()
            if key not in _MIXER_CHOICES:
                choices = ", ".join(repr(item) for item in _MIXER_CHOICES)
                raise ValueError(
                    f"Unknown SCF mixer {self.mixer!r}. Choose from {choices}."
                )
            object.__setattr__(self, "mixer", key)
            is_cdiis = key == "cdiis"
        elif isinstance(self.mixer, SCFConverger):
            is_cdiis = isinstance(self.mixer, CDIISConverger)
        else:
            raise TypeError(
                "mixer must be a mixer name ('broyden', 'cdiis', 'anderson', "
                "'simple', 'linear') or an SCFConverger instance."
            )

        if self.variable is None:
            var = SCFVariable.FOCK if is_cdiis else SCFVariable.POTENTIAL
        elif isinstance(self.variable, (SCFVariable, str)):
            v_in = (
                self.variable.casefold().strip()
                if isinstance(self.variable, str)
                else self.variable
            )
            var = _coerce_enum(
                v_in,
                SCFVariable,
                "variable must be 'potential', 'charge', or 'fock'.",
            )
        else:
            raise TypeError("variable must be a string or SCFVariable.")
        if is_cdiis and var is not SCFVariable.FOCK:
            raise ValueError("CDIIS mixer requires variable='fock'.")
        object.__setattr__(self, "variable", var)

        object.__setattr__(
            self,
            "differentiation",
            _coerce_enum(
                self.differentiation,
                SCFDifferentiation,
                "differentiation must be 'implicit' or 'unrolled'.",
            ),
        )
        conv = _coerce_enum(
            self.convergence,
            SCFConvergenceProfile,
            "convergence must be 'standard', 'tight', or 'higher_order'.",
        )
        object.__setattr__(self, "convergence", conv)

        tols = {
            SCFConvergenceProfile.STANDARD: (
                defaults.X_ATOL,
                defaults.X_ATOL_MAX,
            ),
            SCFConvergenceProfile.TIGHT: (1.0e-10, 1.0e-10),
            SCFConvergenceProfile.HIGHER_ORDER: (1.0e-12, 1.0e-12),
        }[conv]
        if self.x_atol is None:
            object.__setattr__(self, "x_atol", tols[0])
        if self.x_atol_max is None:
            object.__setattr__(self, "x_atol_max", tols[1])

        _check_tol_float(self.response_rtol, "response_rtol", strict_pos=True)
        _check_tol_float(self.response_atol, "response_atol", strict_pos=False)
        if self.response_maxiter is not None and (
            isinstance(self.response_maxiter, bool)
            or not isinstance(self.response_maxiter, int)
            or self.response_maxiter <= 0
        ):
            raise ValueError(
                "response_maxiter must be None or a positive integer."
            )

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
        """Create a ``ConfigSCF`` instance from user string or enum options."""
        if "fermi" in kwargs:
            raise TypeError("Pass 'fermi_*' options to ConfigSCF.create.")
        diff = (
            SCFDifferentiation.IMPLICIT
            if differentiation is None
            else differentiation
        )
        return cls(
            guess=_label(guess, "guess", _GUESS, "Unknown guess method"),
            differentiation=diff,  # type: ignore[arg-type]
            fermi=ConfigFermi.create(
                etemp=fermi_etemp,
                maxiter=fermi_maxiter,
                thresh=fermi_thresh,
                diff_order=fermi_diff_order,
                partition=fermi_partition,
            ),
            **kwargs,
        )

    @property
    def requires_iterations(self) -> bool:
        """Return whether the tight-binding Hamiltonian requires iterative SCF."""
        return self.method != labels.GFN0_XTB

    @property
    def mixer_name(self) -> str:
        """Return the canonical lowercase mixer identifier."""
        if isinstance(self.mixer, str):
            return self.mixer
        return type(self.mixer).__name__.removesuffix("Converger").lower()

    @property
    def converger(self) -> SCFConverger:
        """Return the configured ``SCFConverger`` instance."""
        if not isinstance(self.mixer, str):
            return self.mixer
        from dxtb._src.scf.anderson import (
            AndersonConverger,
            AndersonConvergerSettings,
        )
        from dxtb._src.scf.broyden import (
            BroydenConverger,
            BroydenConvergerSettings,
        )
        from dxtb._src.scf.cdiis import CDIISConverger, CDIISConvergerSettings
        from dxtb._src.scf.converger import LinearConverger

        if self.mixer == "broyden":
            return BroydenConverger(BroydenConvergerSettings(max_rank=8))
        if self.mixer == "cdiis":
            return CDIISConverger(CDIISConvergerSettings(max_history=8))
        if self.mixer == "anderson":
            return AndersonConverger(
                AndersonConvergerSettings(
                    damp_init=0.1,
                    generations=5,
                    soft_start=True,
                    diagonal_offset=0.01,
                )
            )
        if self.mixer in ("simple", "linear"):
            return LinearConverger()
        raise ValueError(f"Unknown SCF mixer {self.mixer!r}.")

    def info(self) -> dict[str, Any]:
        """Return a formatted summary dictionary of SCF settings."""
        assert isinstance(self.variable, Enum)
        settings = getattr(self.converger, "settings", None)
        mixer_label = (
            "SCF not required"
            if not self.requires_iterations
            else f"{self.mixer_name} / {self.variable.value}"
        )
        return {
            "SCF Options": {
                "TB Method": labels.GFN_XTB_MAP[self.method],
                "Guess Method": labels.GUESS_MAP[self.guess],
                "Mixer": mixer_label,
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
