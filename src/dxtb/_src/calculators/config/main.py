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
"""Immutable top-level calculation configuration."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path

import torch

from dxtb._src.constants import defaults, labels
from dxtb._src.typing import Any, PathLike, Self

from .integral import ConfigIntegrals
from .scf import ConfigSCF

__all__ = ["Config"]

_METHODS = (labels.GFN0_XTB, labels.GFN1_XTB, labels.GFN2_XTB)


@dataclass(frozen=True, kw_only=True)
class Config:
    """Immutable calculation configuration."""

    file: PathLike | None = None
    exclude: tuple[str, ...] = ()
    method: int = defaults.METHOD
    grad: bool = False
    max_element: int = defaults.MAX_ELEMENT
    anomaly: bool = False
    ints: ConfigIntegrals = field(default_factory=ConfigIntegrals)
    scf: ConfigSCF = field(default_factory=ConfigSCF)

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"Unknown xtb method '{self.method}'.")
        if not isinstance(self.exclude, tuple):
            raise TypeError(
                "The excluded components must be given as a tuple (use "
                f"`Config.create` for strings and lists), got '{type(self.exclude)}'."
            )

    @classmethod
    def create(
        cls,
        *,
        file: PathLike | None = None,
        exclude: str | list[str] | tuple[str, ...] = defaults.EXCLUDE,
        method: str | int = defaults.METHOD,
        grad: bool = False,
        int_cutoff: float = defaults.INTCUTOFF,
        int_driver: str | int = defaults.INTDRIVER,
        int_level: int = defaults.INTLEVEL,
        int_algorithm: str | None = None,
        anomaly: bool = False,
        max_element: int = defaults.MAX_ELEMENT,
        **scf_kwargs: Any,
    ) -> Self:
        """Create configuration from user input (strings/lists converted)."""
        if isinstance(method, str):
            low = method.casefold()
            if low in labels.GFN0_XTB_STRS:
                method = labels.GFN0_XTB
            elif low in labels.GFN1_XTB_STRS:
                method = labels.GFN1_XTB
            elif low in labels.GFN2_XTB_STRS:
                method = labels.GFN2_XTB
            else:
                raise ValueError(f"Unknown xtb method '{method}'.")
        elif not isinstance(method, int):
            raise TypeError(
                f"The method must be of type 'int' or 'str', got '{type(method)}'."
            )

        if isinstance(file, list):
            file = tuple(file)
        if isinstance(exclude, str):
            exclude = (exclude,)

        ints = ConfigIntegrals.create(
            level=int_level,
            cutoff=int_cutoff,
            driver=int_driver,
            algorithm=int_algorithm,
        )
        return cls(
            file=file,
            exclude=tuple(exclude),
            method=method,
            grad=grad,
            max_element=max_element,
            anomaly=anomaly,
            ints=ints,
            scf=ConfigSCF.create(method=method, **scf_kwargs),
        )

    @classmethod
    def from_args(cls, args: Namespace) -> Self:
        """Create configuration from parsed command-line arguments."""
        return cls.create(
            file=args.file,
            exclude=args.exclude,
            method=args.method,
            grad=args.grad,
            int_cutoff=args.int_cutoff,
            int_driver=args.int_driver,
            int_level=args.int_level,
            int_algorithm=getattr(args, "int_algorithm", None),
            anomaly=args.detect_anomaly,
            maxiter=args.maxiter,
            mixer=getattr(args, "mixer", "broyden"),
            variable=getattr(args, "variable", None),
            differentiation=getattr(args, "differentiation", "implicit"),
            convergence=getattr(args, "convergence", "standard"),
            damp=args.damp,
            guess=args.guess,
            x_atol=args.xtol,
            x_atol_max=args.xtol_max,
            force_convergence=args.force_convergence,
            fermi_etemp=args.fermi_etemp,
            fermi_maxiter=args.fermi_maxiter,
            fermi_thresh=args.fermi_thresh,
            fermi_diff_order=args.fermi_diff_order,
            fermi_partition=args.fermi_partition,
        )

    @classmethod
    def from_json(cls, path: PathLike) -> Self:
        """Create configuration from a JSON file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File '{p}' does not exist.")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Self:
        """Create configuration from a dictionary."""
        return cls.create(**cfg)

    def info(self) -> dict[str, dict[str, Any]]:
        """Return formatted configuration summary."""
        return {
            "Calculation Configuration": {
                "Program Call": " ".join(sys.argv),
                "Input File(s)": self.file,
                "Method": labels.GFN_XTB_MAP[self.method],
                "Excluded": False if len(self.exclude) == 0 else self.exclude,
                "Gradient": self.grad,
                "Integral driver": labels.INTDRIVER_MAP[self.ints.driver],
            },
            **self.scf.info(),
        }

    def to_json(self, path: PathLike | None = None) -> str:
        """Serialize configuration summary to JSON (and optionally write ``path``)."""

        def ser(val: Any) -> Any:
            if isinstance(val, (torch.device, torch.dtype)):
                return str(val)
            if isinstance(val, list):
                return [ser(v) for v in val]
            if isinstance(val, dict):
                return {k: ser(v) for k, v in val.items()}
            return val

        text = json.dumps({k: ser(v) for k, v in self.info().items()}, indent=4)
        if path is not None:
            p = Path(path)
            if p.exists():
                p.unlink()
            p.write_text(text, encoding="utf-8")
        return text

    def __str__(self) -> str:  # pragma: no cover
        items = ", ".join(
            f"{k}={v}" for k, v in self.info()["SCF Options"].items()
        )
        return f"{self.__class__.__name__}({items})"

    def __repr__(self) -> str:  # pragma: no cover
        return str(self)
