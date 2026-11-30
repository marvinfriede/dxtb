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
Test the tensor utilities.
"""

from __future__ import annotations

import torch


def test_normalize_device() -> None:
    # pylint: disable=import-outside-toplevel
    from dxtb._src.utils.tensors import normalize_device

    assert normalize_device(None) is None
    assert normalize_device("cpu") == torch.device("cpu")
    assert normalize_device(torch.device("cpu")) == torch.zeros(1).device
    assert normalize_device("cuda:1") == torch.device("cuda", 1)
    assert normalize_device("cuda").index is not None
