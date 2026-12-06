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
Integral Driver: Libcint Availability
=====================================

Whether the optional ``tad-libcint`` package (``pip install dxtb[libcint]``)
is installed. This module is separate from the driver so that importing
``dxtb`` does not import ``tad_libcint``.
"""

try:
    import tad_libcint  # noqa: F401  # pylint: disable=unused-import

    has_libcint = True
except ImportError:
    has_libcint = False

__all__ = ["has_libcint"]
