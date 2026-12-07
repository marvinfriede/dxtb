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
"""Order and duplicate behavior for shared component lists."""

from __future__ import annotations

import pytest
import torch
from tad_mctc.tree import context

from dxtb._src.components.base import Component
from dxtb._src.components.classicals.base import Classical, ClassicalCache
from dxtb._src.components.classicals.list import ClassicalList
from dxtb._src.components.interactions.field.efield import (
    ElectricField,
    build_electric_field_cache,
)
from dxtb._src.components.interactions.field.efieldgrad import (
    ElectricFieldGrad,
    build_electric_field_grad_cache,
)
from dxtb._src.components.interactions.list import (
    InteractionList,
    InteractionListCache,
)
from dxtb._src.components.list import ComponentList


class _OrderedValue(Component):
    hash_value: int = context(default=0)
    key: str = context(default="")

    def _normalize(self) -> dict:
        updates = super()._normalize()
        if not self.key:
            updates["key"] = self.label

        return updates

    def __hash__(self) -> int:
        return self.hash_value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _OrderedValue) and self.key == other.key

    def type(self, dtype: torch.dtype) -> _OrderedValue:
        del dtype
        return self


class _List(ComponentList):
    def get_energy(self, *_: object, **__: object) -> torch.Tensor:
        return torch.zeros(())

    def get_cache(self, *_: object, **__: object) -> dict:
        return {}


class _Classical(Classical):
    value: float = context(default=0.0)

    def get_cache(self, *_: object, **__: object) -> ClassicalCache:
        return ClassicalCache()

    def get_energy(self, *_: object, **__: object) -> torch.Tensor:
        return torch.tensor(self.value)


def test_component_list_preserves_input_order() -> None:
    """Distinct components retain their supplied order despite controlled hashes."""
    a = _OrderedValue(label="Z", hash_value=3)
    b = _OrderedValue(label="A", hash_value=1)
    c = _OrderedValue(label="M", hash_value=2)

    components = _List(components=(a, b, c)).components

    assert components == (a, b, c)
    assert components[0] is a
    assert components[1] is b
    assert components[2] is c


def test_component_list_deduplicates_first_equal_value() -> None:
    """First equal/hash-equivalent object wins, matching set duplicate semantics."""
    first = _OrderedValue(label="first", hash_value=17, key="same")
    duplicate = _OrderedValue(label="duplicate", hash_value=17, key="same")
    other = _OrderedValue(label="other", hash_value=4)

    components = _List(components=(first, duplicate, other)).components

    assert components == (first, other)
    assert components[0] is first


def test_component_list_keeps_none_and_duplicate_instance_contract() -> None:
    """None is ignored and repeated component instances appear only once."""
    a = _OrderedValue(label="Z", hash_value=3)
    b = _OrderedValue(label="A", hash_value=1)

    assert _List(components=(None, a, None, b, a)).components == (a, b)
    assert _List(components=(b, a, b)).components == (b, a)


def test_component_list_type_preserves_order() -> None:
    """Applying a dtype keeps the existing component sequence."""
    a = _OrderedValue(label="Z", hash_value=3)
    b = _OrderedValue(label="A", hash_value=1)
    c = _OrderedValue(label="M", hash_value=2)
    components = _List(components=(a, b, c))

    converted = components.type(torch.float32)

    assert components.components == (a, b, c)
    assert converted.components == (a, b, c)


def test_component_list_keeps_hashability_requirement() -> None:
    """Unhashable custom values remain unsupported as in the former set path."""

    class Unhashable(_OrderedValue):
        __hash__ = None

    unhashable = Unhashable(label="A", hash_value=1)
    with pytest.raises(TypeError):
        _List(components=(unhashable,))


def test_classical_list_preserves_order_and_duplicate_label_guard() -> None:
    """Classical contributions retain input order and reject migrated label collisions."""
    a = _Classical(label="A", value=1.0)
    b = _Classical(label="B", value=2.0)
    classicals = ClassicalList(components=(a, b))
    assert classicals.components == (a, b)
    assert ClassicalList(components=(a, a, b)).components == (a, b)

    cache = classicals.get_cache(torch.tensor([1]), None)
    energies = classicals.get_energy(torch.zeros((1, 3)), cache)
    assert list(energies) == ["A", "B"]
    assert energies["A"] == 1.0
    assert energies["B"] == 2.0

    first = _Classical(label="Repulsion")
    second = _Classical(label="Repulsion")
    with pytest.raises(ValueError, match="share the label"):
        ClassicalList(components=(first, second))


def test_interaction_and_functional_order_match() -> None:
    """InteractionList preserves the caller's interaction order."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    field = ElectricField(field=torch.tensor([0.0, 0.0, 0.2]))
    field_grad = ElectricFieldGrad(field_grad=torch.eye(3))
    interactions = InteractionList(components=(field_grad, field))
    cache = InteractionListCache(
        caches={
            field_grad.label: build_electric_field_grad_cache(
                positions, field_grad.field_grad
            ),
            field.label: build_electric_field_cache(positions, field.field),
        }
    )

    assert interactions.components == (field_grad, field)
    assert list(cache.caches) == [field_grad.label, field.label]
    assert InteractionList(components=(field, field)).components == (field,)


def test_interaction_list_rejects_distinct_duplicate_label() -> None:
    """Distinct migrated interaction objects with the same label remain invalid."""
    first = ElectricField(field=torch.zeros(3))
    second = ElectricField(field=torch.ones(3))

    with pytest.raises(ValueError, match="share the label"):
        InteractionList(components=(first, second))


def test_component_list_process_order_is_input_order() -> None:
    """Controlled component hashes do not change order across process launches."""
    import os
    import subprocess
    import sys

    program = """
from tad_mctc.tree import context
from dxtb._src.components.base import Component
from dxtb._src.components.list import ComponentList
class C(Component):
    hash_value: int = context(default=0)
    def __hash__(self):
        return self.hash_value
    def __eq__(self, other):
        return self is other
class L(ComponentList):
    component_type = C
items = [
    C(label='Z', hash_value=3),
    C(label='A', hash_value=1),
    C(label='M', hash_value=2),
]
print(','.join(x.label for x in L(components=tuple(items)).components))
"""
    for seed in ("0", "1", "37"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            check=True,
            env=env,
            text=True,
        )
        assert result.stdout.strip() == "Z,A,M"
