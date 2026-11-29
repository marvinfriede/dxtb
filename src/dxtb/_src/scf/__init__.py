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
"""Self-consistent field (SCF) subpackage."""

from .anderson import (
    AndersonConverger,
    AndersonConvergerSettings,
    AndersonState,
    anderson_mix,
)
from .broyden import BroydenConverger, BroydenConvergerSettings, BroydenState
from .cdiis import CDIISConverger, CDIISConvergerSettings, CDIISState
from .converger import (
    LinearConverger,
    SCFConverger,
    SCFConvergerContext,
    SCFConvergerProposal,
    SCFConvergerState,
    simple_mix,
)
from .data import (
    ChargeLayout,
    Charges,
    FermiSettings,
    InteractionEntry,
    Potential,
    PotentialLayout,
    SCFInputs,
    SCFResult,
    SCFStep,
    mask_packed_rows,
    pack_charges,
    pack_potential,
    potential_layout,
    restore_layout_padding,
    scf_interactions_eligible,
    setup_scf_inputs,
    setup_scf_inputs_core,
    unpack_charges,
    unpack_potential,
    validate_scf_interactions,
)
from .guess import get_guess
from .iterator import (
    get_refocc,
    reference_electron_count,
    run_system_fixed_trip,
    solve,
    solve_scf_core,
)
from .map import (
    build_scf_result,
    density_to_charges_and_core_energy,
    electronic_energy_from_spectral,
    evaluate_hamiltonian,
    evaluate_potential,
    fock_initial_guess,
    fock_map,
    free_energy_from_spectral,
    interaction_energy_from_charges,
    potential_from_charges,
    potential_initial_guess,
    potential_map,
    potential_to_hamiltonian,
    scf_map,
    validate_fock_state,
)
from .problem import SCFProblem, SCFVariable
from .solver import (
    DampingState,
    DynamicDampingSettings,
    SCFConvergence,
    SCFResidual,
    SCFSolverSettings,
    setup_solver_settings,
    solve_scf_problem,
)
