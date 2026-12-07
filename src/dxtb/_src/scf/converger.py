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
"""SCF converger protocol and linear mixing implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

from tad_mctc.typing import Tensor

from .data import SCFStep
from .problem import SCFProblem

__all__ = [
    "LinearConverger",
    "SCFConverger",
    "SCFConvergerContext",
    "SCFConvergerProposal",
    "SCFConvergerState",
    "simple_mix",
]


@dataclass(frozen=True, eq=False)
class SCFConvergerContext:
    """Per-iteration metadata passed to an ``SCFConverger``."""

    step: int
    transition_active: Tensor
    damp: Tensor
    proposal_x: Tensor


class SCFConvergerState(Protocol):
    """Marker protocol for immutable, method-specific converger state."""


@dataclass(frozen=True, eq=False)
class SCFConvergerProposal:
    """Next iterate proposal and updated converger state."""

    x: Tensor
    state: SCFConvergerState | None


@runtime_checkable
class SCFConverger(Protocol):
    """Protocol implemented by stateless SCF fixed-point accelerators."""

    def propose(
        self,
        problem: SCFProblem | None,
        x: Tensor,
        step: SCFStep,
        converger_state: SCFConvergerState | None,
        context: SCFConvergerContext,
    ) -> SCFConvergerProposal:
        """Propose the next iterate from ``(x, step)`` and prior history."""
        ...


@dataclass(frozen=True)
class LinearConverger:
    """Simple damped linear fixed-point mixer."""

    _uses_step: ClassVar[bool] = False

    def propose(
        self,
        problem: SCFProblem | None,
        x: Tensor,
        step: SCFStep,
        converger_state: SCFConvergerState | None,
        context: SCFConvergerContext,
    ) -> SCFConvergerProposal:
        """Return a linearly damped iterate without history."""
        del problem, step
        if converger_state is not None:
            raise TypeError("LinearConverger does not retain method history.")

        return SCFConvergerProposal(
            x=simple_mix(x, context.proposal_x, context.damp), state=None
        )


def simple_mix(old: Tensor, mapped: Tensor, damp: Tensor | float) -> Tensor:
    """Interpolate linearly between ``old`` and ``mapped`` with factor ``damp``."""
    return old + (mapped - old) * damp
