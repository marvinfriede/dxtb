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
Integral Driver: PyTorch
========================

PyTorch-based integral implementations.
"""

from .multipole import (
    build_dipole,
    build_overlap,
    build_quadrupole,
    contract_pytorch_grad_and_hessian,
    contract_pytorch_gradients,
    contract_pytorch_hessian,
    evaluate_moments,
    evaluate_pytorch_moments_with_derivatives,
)
from .setup import PytorchIntegralSetup, setup_integrals

__all__ = [
    "PytorchIntegralSetup",
    "setup_integrals",
    "build_overlap",
    "build_dipole",
    "build_quadrupole",
    "contract_pytorch_grad_and_hessian",
    "contract_pytorch_gradients",
    "contract_pytorch_hessian",
    "evaluate_moments",
    "evaluate_pytorch_moments_with_derivatives",
]
