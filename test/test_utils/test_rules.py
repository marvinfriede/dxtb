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
Repository rules of the restructuring (``docs/plan/00-overview.md``,
section 10).
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).parents[2] / "src" / "dxtb"


def test_no_object_setattr() -> None:
    """
    Working agreement 5: no ``object.__setattr__`` outside the ``Node`` base
    (which lives in tad-mctc). Frozen objects change through ``replace()``.
    """
    offenders = [
        f"{path.relative_to(SRC.parent)}:{lineno}"
        for path in SRC.rglob("*.py")
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if "object.__setattr__" in line
    ]
    assert not offenders, "object.__setattr__ found in " + ", ".join(offenders)


def test_no_calculator_result_cache_or_identity_keying() -> None:
    """Calculator evaluation cannot retain or key prior result outputs."""
    calculator_source = SRC / "_src" / "calculators"
    text = "\n".join(
        path.read_text() for path in calculator_source.rglob("*.py")
    )
    forbidden = (
        "class CalculatorCache",
        "class ConfigCache",
        "class ConfigCacheStore",
        "@cdec.cache",
        "set_cache_key",
        "get_cache_key",
        "tensor_id(",
        "data_ptr()",
        "hashed_key",
        "cache_key",
        "_last_result",
        "last_result",
        "result_cache",
        "cached_result",
        "self.cache",
    )
    found = [token for token in forbidden if token in text]
    assert not found, "Calculator result retention returned: " + ", ".join(
        found
    )
    identity_patterns = (
        r"\btensor_id\s*\(",
        r"\.data_ptr\s*\(",
        r"(?:untyped_)?storage\s*\(\)\.data_ptr",
        r"\bid\s*\(\s*(?:positions|tensor)\b",
    )
    identity_found = [
        pattern for pattern in identity_patterns if re.search(pattern, text)
    ]
    assert (
        not identity_found
    ), "Calculator result identity keying returned: " + ", ".join(
        identity_found
    )


def test_repulsion_uses_plain_torch_derivatives() -> None:
    """The repulsion package has one ordinary-PyTorch implementation."""
    repulsion_source = SRC / "_src" / "components" / "classicals" / "repulsion"
    text = "\n".join(
        path.read_text() for path in repulsion_source.rglob("*.py")
    )
    forbidden = (
        "RepulsionAG",
        "RepulsionAnalytical",
        "torch.autograd.Function",
        "with_analytical_gradient",
        "repulsion_gradient",
    )
    found = [token for token in forbidden if token in text]
    assert not found, "Removed repulsion path returned: " + ", ".join(found)


def test_repulsion_uses_explicit_setup_without_persistent_cache() -> None:
    """Repulsion setup and energy no longer use persistent component caches."""
    repulsion_source = SRC / "_src" / "components" / "classicals" / "repulsion"
    text = "\n".join(
        path.read_text() for path in repulsion_source.rglob("*.py")
    )
    forbidden = ("BaseRepulsionCache", "cache_is_latest", "self.cache =")
    found = [token for token in forbidden if token in text]
    assert not found, "Persistent repulsion cache path returned: " + ", ".join(
        found
    )
    classical_list = (
        SRC / "_src" / "components" / "classicals" / "list.py"
    ).read_text()
    assert "def update_repulsion(" not in classical_list
    assert "def reset_repulsion(" not in classical_list

    rep = (repulsion_source / "rep.py").read_text()
    energy_method = rep.split("def get_energy(", maxsplit=1)[1].split(
        "def update(", maxsplit=1
    )[0]
    assert "self.cutoff" not in energy_method
    assert "self.arep" not in energy_method
    assert "self.zeff" not in energy_method
    assert "self.kexp" not in energy_method


def test_srb_uses_explicit_setup_without_persistent_cache() -> None:
    """Exact SRB energy uses explicit setup rather than component fields."""
    srb_source = (
        SRC / "_src" / "components" / "classicals" / "shortrangebond" / "srb.py"
    ).read_text()
    forbidden = (
        "class ShortRangeBondCache",
        "cache_is_latest",
        "self.cache =",
        "_cachevars",
        "_cachegrad",
        "def update_srb(",
        "def reset_srb(",
    )
    found = [token for token in forbidden if token in srb_source]
    assert not found, "Persistent SRB cache path returned: " + ", ".join(found)

    energy = srb_source.split("def short_range_bond_energy(", maxsplit=1)[
        1
    ].split("class ShortRangeBond(", maxsplit=1)[0]
    assert "self." not in energy
    assert "setup." in energy


def test_classical_d4_uses_explicit_setup_without_persistent_cache() -> None:
    """Exact classical D4 evaluation reads setup and explicit call inputs."""
    d4 = (
        SRC / "_src" / "components" / "classicals" / "dispersion" / "d4.py"
    ).read_text()
    forbidden = (
        "class DispersionD4Cache",
        "cache_is_latest",
        "self.cache =",
        "_cachevars",
        "_cachegrad",
    )
    found = [token for token in forbidden if token in d4]
    assert (
        not found
    ), "Persistent classical D4 cache path returned: " + ", ".join(found)
    assert "class DispersionD4Setup(Node):" in d4

    energy = d4.split("def dispersion_d4_energy(", maxsplit=1)[1].split(
        "class DispersionD4(", maxsplit=1
    )[0]
    assert "self." not in energy
    assert "setup." in energy
    assert "charge" in energy


def test_halogen_uses_fixed_shape_explicit_setup() -> None:
    """Exact halogen evaluation has no dynamic adjacency or cache state."""
    halogen = (
        SRC / "_src" / "components" / "classicals" / "halogen" / "hal.py"
    ).read_text()
    forbidden = (
        "class HalogenCache",
        "cache_is_latest",
        "self.cache =",
        "_cachevars",
        "_cachegrad",
        "_xbond_list",
        "_xbond_energy",
        ".nonzero()",
        "torch.autograd.Function",
    )
    found = [token for token in forbidden if token in halogen]
    assert not found, "Dynamic halogen path returned: " + ", ".join(found)
    assert "class HalogenSetup(Node):" in halogen

    energy = halogen.split("def halogen_energy(", maxsplit=1)[1].split(
        "class Halogen(", maxsplit=1
    )[0]
    assert "setup." in energy
    assert "self." not in energy
    assert "torch.argmin" in energy
    assert "torch.gather" in energy


def test_d4sc_uses_frozen_setup_and_call_local_model() -> None:
    """Exact D4SC has no persistent cache or model authority in evaluation."""
    d4sc = (
        SRC / "_src" / "components" / "interactions" / "dispersion" / "d4sc.py"
    ).read_text()
    forbidden = (
        "cache_is_latest",
        "self.cache =",
        "_cachevars",
        "_cachegrad",
    )
    found = [token for token in forbidden if token in d4sc]
    assert not found, "Persistent D4SC cache path returned: " + ", ".join(found)
    assert "class DispersionD4SCSetup(Node):" in d4sc
    assert "def build_d4sc_cache(" in d4sc

    for method, next_method in (
        ("get_monopole_atom_energy(", "get_monopole_atom_potential("),
        ("get_monopole_atom_potential(", "def new_d4sc("),
    ):
        body = d4sc.split(method, maxsplit=1)[1].split(next_method, maxsplit=1)[
            0
        ]
        assert "self.model" not in body
        assert "self.param" not in body
        assert "self.rcov" not in body
        assert "self.r4r2" not in body

    # The System setup is built once; each call builds a fresh cache from it.
    assert "return build_d4sc_cache(setup, positions)" in d4sc
    singlepoint = (SRC / "_src" / "calculators" / "singlepoint.py").read_text()
    assert "setup=sys.interaction_setup" in singlepoint

    interaction_list = (
        SRC / "_src" / "components" / "interactions" / "list.py"
    ).read_text()
    assert ".build_cache(setup[label], positions)" in interaction_list
    assert "def update_d4sc(" not in interaction_list
    assert "def reset_d4sc(" not in interaction_list


def test_es2_uses_plain_torch_coulomb_construction() -> None:
    """ES2 Coulomb matrices do not use a custom autograd shortcut."""
    source = (
        SRC
        / "_src"
        / "components"
        / "interactions"
        / "coulomb"
        / "secondorder.py"
    ).read_text()
    forbidden = (
        "CoulombMatrixAG",
        "torch.autograd.Function",
        "coulomb_matrix_atom_gradient",
        "coulomb_matrix_shell_gradient",
    )
    found = [token for token in forbidden if token in source]
    assert not found, "Removed ES2 custom path returned: " + ", ".join(found)


def test_es2_es3_do_not_retain_persistent_call_data() -> None:
    """ES2/ES3 cache methods construct call data without component reuse."""
    coulomb = SRC / "_src" / "components" / "interactions" / "coulomb"
    es2 = (coulomb / "secondorder.py").read_text()
    es3 = (coulomb / "thirdorder.py").read_text()
    migrated_sources = es2 + es3
    forbidden = (
        "cache_is_latest",
        "_cachevars",
        "_cachegrad",
        "self.cache =",
    )
    found = [token for token in forbidden if token in migrated_sources]
    assert not found, "Persistent ES2/ES3 cache path returned: " + ", ".join(
        found
    )

    interaction_list = (
        SRC / "_src" / "components" / "interactions" / "list.py"
    ).read_text()
    removed_apis = (
        "def update_es2(",
        "def reset_es2(",
        "def update_es3(",
        "def reset_es3(",
    )
    found = [token for token in removed_apis if token in interaction_list]
    assert not found, "ES2/ES3 mutation API returned: " + ", ".join(found)


def test_no_legacy_ncoord_subpackage() -> None:
    """The legacy dxtb._src.ncoord compatibility layer is completely removed."""
    ncoord_dir = SRC / "_src" / "ncoord"
    assert not ncoord_dir.exists(), f"{ncoord_dir} must not exist"

    forbidden = (
        "dxtb._src.ncoord",
        "cn_d3_gradient",
        "coordination_number_grad",
        "def get_dcn(",
    )
    offenders = [
        f"{path.relative_to(SRC.parent)}:{token}"
        for path in SRC.rglob("*.py")
        for text in (path.read_text(),)
        for token in forbidden
        if token in text
    ]
    assert not offenders, "Legacy ncoord references returned: " + ", ".join(
        offenders
    )


def test_indexhelper_is_canonical_node_without_duplicate_index_classes() -> (
    None
):
    """IndexHelper(Node) is canonical; duplicate index classes are removed."""
    ihelp_src = (SRC / "_src" / "basis" / "indexhelper.py").read_text()
    assert "class IndexHelper(Node):" in ihelp_src
    assert "TensorLike" not in ihelp_src
    assert "dependent_memoize" not in ihelp_src

    forbidden = (
        "class CoreIndexData",
        "class PaddedCoreIndexData",
        "class H0IndexNode",
        "def core_index_data(",
        "def padded_core_index_data(",
        "solve_with_core_index",
        "core_index_owner",
        "core_index",
    )
    offenders = [
        f"{path.relative_to(SRC.parent)}:{token}"
        for path in SRC.rglob("*.py")
        for text in (path.read_text(),)
        for token in forbidden
        if token in text
    ]
    assert not offenders, "Duplicate index classes returned: " + ", ".join(
        offenders
    )
