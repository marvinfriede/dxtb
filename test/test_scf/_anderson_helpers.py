"""Test helpers for exercising Anderson through the shared controller."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from dxtb._src.calculators.config.scf import ConfigSCF
from dxtb._src.scf.anderson import (
    AndersonConverger,
    AndersonConvergerSettings,
)
from dxtb._src.scf.data import SCFResult
from dxtb._src.scf.problem import SCFProblem, SCFVariable
from dxtb._src.scf.solver import (
    DynamicDampingSettings,
    SCFSolverSettings,
    _solve_map,
    setup_solver_settings,
    solve_scf_problem,
)
from dxtb._src.typing import Tensor


@dataclass(frozen=True)
class AndersonTestSettings:
    """Compact test-only bundle kept convenient for legacy test cases."""

    maxiter: int = 8
    mix_guess: bool = False
    damp: float = 0.4
    damp_init: float = 0.1
    generations: int = 5
    soft_start: bool = True
    diagonal_offset: float | None = 0.01
    x_atol: float = 0.0
    x_atol_max: float = 0.0
    dtype: torch.dtype = torch.float64
    solver_settings: SCFSolverSettings | None = None
    method_settings: AndersonConvergerSettings | None = None
    dynamic_damping: DynamicDampingSettings = DynamicDampingSettings()

    def solver(self) -> SCFSolverSettings:
        return SCFSolverSettings(
            maxiter=self.maxiter,
            mix_guess=self.mix_guess,
            damp=self.damp,
            x_atol=_effective(self.x_atol, self.dtype),
            x_atol_max=_effective(self.x_atol_max, self.dtype),
            dynamic_damping=self.dynamic_damping,
        )

    def method(self) -> AndersonConvergerSettings:
        return AndersonConvergerSettings(
            self.damp_init,
            self.generations,
            self.soft_start,
            self.diagonal_offset,
        )


def _effective(value: float, dtype: torch.dtype) -> float:
    resolution = torch.finfo(dtype).resolution
    return resolution * 50 if resolution > value else value


def from_config(config: ConfigSCF, dtype: torch.dtype) -> AndersonTestSettings:
    solver = setup_solver_settings(config, dtype)
    converger = config.converger
    if not isinstance(converger, AndersonConverger):
        raise NotImplementedError(
            "Anderson test settings require an Anderson converger."
        )
    method = converger.settings
    return AndersonTestSettings(
        maxiter=solver.maxiter,
        mix_guess=solver.mix_guess,
        damp=solver.damp,
        damp_init=method.damp_init,
        generations=method.generations,
        soft_start=method.soft_start,
        diagonal_offset=method.diagonal_offset,
        x_atol=solver.x_atol,
        x_atol_max=solver.x_atol_max,
        dtype=dtype,
        solver_settings=solver,
        method_settings=method,
        dynamic_damping=solver.dynamic_damping,
    )


def solve_common(
    guess: Tensor,
    settings: AndersonTestSettings,
    map_fn,
    *,
    problem: SCFProblem | None = None,
):
    """Exercise a method through the production shared controller."""
    return _solve_map(
        guess,
        settings.solver(),
        map_fn,
        problem=problem,
        method=AndersonConverger(settings.method()),
    )


def solve_physical(
    guess: Tensor,
    inputs,
    settings: AndersonTestSettings,
    *,
    variable=None,
    layout=None,
) -> SCFResult:
    """Run a physical Anderson case through the common variable API."""
    selected = SCFVariable.CHARGE if variable is None else variable
    problem = SCFProblem(inputs, selected, layout)
    return solve_scf_problem(
        guess,
        problem,
        settings.solver(),
        AndersonConverger(settings.method()),
    )


def solve_potential(guess, inputs, layout, settings) -> SCFResult:
    """Run a potential-variable Anderson test case."""
    return solve_scf_problem(
        guess,
        SCFProblem(inputs, SCFVariable.POTENTIAL, layout),
        settings.solver(),
        AndersonConverger(settings.method()),
    )


def solve_fock(guess, inputs, settings) -> SCFResult:
    """Run a Fock-variable Anderson test case."""
    return solve_scf_problem(
        guess,
        SCFProblem(inputs, SCFVariable.FOCK),
        settings.solver(),
        AndersonConverger(settings.method()),
    )
