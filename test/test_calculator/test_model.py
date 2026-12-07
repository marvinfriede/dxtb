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
Model and system (B3): `Model.setup` builds everything that depends on the
atomic numbers, and gradients flow through it to the parameters.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from tad_mctc.tree import child
from torch import Tensor

from dxtb import GFN1_XTB, GFN2_XTB, Calculator, OutputHandler, ParamModule
from dxtb._src.calculators.model import Model, System
from dxtb._src.components.classicals import DispersionD3, Repulsion
from dxtb._src.components.classicals.base import Classical
from dxtb._src.components.classicals.dispersion.factory import new_dispersion
from dxtb._src.components.classicals.repulsion.factory import new_repulsion
from dxtb._src.components.interactions.base import Interaction
from dxtb._src.components.interactions.coulomb.secondorder import ES2
from dxtb._src.components.interactions.coulomb.thirdorder import ES3, ES3Cache
from dxtb._src.constants import labels
from dxtb._src.integral.driver.libcint.available import has_libcint
from dxtb.components.coulomb import new_es2, new_es3
from dxtb.config import Config

from ..conftest import DEVICE

DD = {"device": DEVICE, "dtype": torch.double}


def test_setup() -> None:
    OutputHandler.verbosity = 0
    numbers = torch.tensor([3, 1], device=DEVICE)
    model = Model(par=ParamModule(GFN2_XTB, **DD))
    system = model.setup(numbers)

    assert isinstance(system, System)
    assert not hasattr(system, "model")
    assert not hasattr(system, "integrals")
    assert not hasattr(system, "batch_mode")

    # the integral level follows the parametrization
    assert system.config.ints.level == labels.INTLEVEL_QUADRUPOLE
    assert model.config.ints.level != labels.INTLEVEL_QUADRUPOLE

    # the data of the classical contributions is part of the system
    assert list(system.classical_cache.caches) == [
        c.label for c in system.classicals.components
    ]

    with pytest.raises(dataclasses.FrozenInstanceError):
        system.ihelp = None  # type: ignore[misc]

    with pytest.raises(ValueError, match="1D"):
        model.setup(torch.tensor([[3, 1], [1, 1]], device=DEVICE))


def test_single_system_setup_builds_exact_family_setups() -> None:
    """The classical cache of the built-ins holds their family setups."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    system = Model(par=ParamModule(GFN1_XTB, **DD)).setup(numbers)

    rep_setup = system.classical_cache["Repulsion"]
    assert type(rep_setup).__name__ == "RepulsionSetup"
    d3 = [c for c in system.classicals if type(c) is DispersionD3]
    assert len(d3) == 1
    d3_setup = system.classical_cache[d3[0].label]
    assert type(d3_setup).__name__ == "DispersionD3Setup"
    assert not hasattr(system, "_packed_classical_cache")


def test_integral_level_without_scf_is_kept() -> None:
    """Without the SCF, the configured integral level is kept."""
    config = Config.create(int_level=0, exclude=("all",))
    system = Model(par=ParamModule(GFN1_XTB, **DD), config=config).setup(
        torch.tensor([1, 1], device=DEVICE)
    )
    assert system.config.ints.level == 0


def test_scf_raises_integral_level_to_core_hamiltonian() -> None:
    """The SCF needs the core Hamiltonian; a lower level is raised."""
    config = Config.create(int_level=labels.INTLEVEL_OVERLAP)
    numbers = torch.tensor([1, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)

    system = Model(par=par, config=config).setup(numbers)
    assert system.config.ints.level == labels.INTLEVEL_HCORE

    explicit = Model(par=par, config=config, auto_int_level=False)
    assert explicit.setup(numbers).config.ints.level == labels.INTLEVEL_OVERLAP


def test_gfn2_without_aes2_needs_no_multipole_integrals() -> None:
    """The quadrupole integrals of GFN2 come from AES2, not from the method."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    par = ParamModule(GFN2_XTB, **DD)

    system = Model(par=par).setup(numbers)
    assert system.config.ints.level == labels.INTLEVEL_QUADRUPOLE

    config = Config.create(exclude=("aes2",))
    system = Model(par=par, config=config).setup(numbers)
    assert system.config.ints.level == labels.INTLEVEL_HCORE


def test_multipole_hook_requires_int_level() -> None:
    """An interaction overriding a multipole hook must declare its level."""

    def hook(
        self: Interaction, cache: object, qat: Tensor, **_: Tensor
    ) -> Tensor:
        return qat

    with pytest.raises(TypeError, match="get_dipole_atom_energy"):
        type("NoLevel", (Interaction,), {"get_dipole_atom_energy": hook})

    with pytest.raises(TypeError, match="get_quadrupole_atom_potential"):
        type(
            "DipoleLevel",
            (Interaction,),
            {
                "int_level": labels.INTLEVEL_DIPOLE,
                "get_quadrupole_atom_potential": hook,
            },
        )

    ok = type(
        "QuadrupoleLevel",
        (Interaction,),
        {
            "int_level": labels.INTLEVEL_QUADRUPOLE,
            "get_dipole_atom_energy": hook,
            "get_quadrupole_atom_potential": hook,
        },
    )
    assert ok.int_level == labels.INTLEVEL_QUADRUPOLE


def test_builtin_multipole_interaction_raises_integral_level() -> None:
    """A GFN1 parametrization with GFN2's AES2 gets quadrupole integrals."""
    hybrid = GFN1_XTB.model_copy(deep=True)
    hybrid.multipole = GFN2_XTB.model_copy(deep=True).multipole
    par = ParamModule(hybrid, **DD)
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8868], [0.0, -1.4309, -0.8868]],
        **DD,
    )
    config = Config.create(int_driver=labels.INTDRIVER_PYTORCH)

    system = Model(par=par, config=config).setup(numbers)
    assert config.ints.level == labels.INTLEVEL_HCORE
    assert system.config.ints.level == labels.INTLEVEL_QUADRUPOLE

    explicit = Model(
        par=par,
        config=Config.create(
            int_driver=labels.INTDRIVER_PYTORCH,
            int_level=labels.INTLEVEL_QUADRUPOLE,
        ),
        auto_int_level=False,
    ).setup(numbers)
    torch.testing.assert_close(
        system.singlepoint(positions).energy,
        explicit.singlepoint(positions).energy,
        rtol=0,
        atol=0,
    )


def test_empty_single_system_has_no_classicals() -> None:
    """A System has no classicals when every classical is excluded."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    positions = torch.zeros((2, 3), **DD)
    system = Model(
        par=ParamModule(GFN1_XTB, **DD),
        config=Config.create(exclude="all"),
    ).setup(numbers)

    assert system.classicals.components == ()
    assert len(system.classicals) == 0
    assert len(system.classical_cache.caches) == 0
    result = system.singlepoint(positions)
    assert result.classical == ()
    torch.testing.assert_close(result.energy, torch.zeros_like(result.energy))


def test_custom_classical_setup_is_part_of_the_system() -> None:
    """A custom Classical keeps its setup-time data next to the built-ins."""

    class ClassicalExtension(Classical):
        scale: Tensor = child()

        def get_cache(self, numbers, ihelp=None, **kwargs):
            _ = (numbers, ihelp, kwargs)
            return self.scale

        def get_energy(self, positions, cache, **kwargs):
            _ = kwargs
            return torch.ones(positions.shape[-2], **DD) * cache

    numbers = torch.tensor([3, 1], device=DEVICE)
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]], **DD)
    extension = ClassicalExtension(
        scale=torch.tensor(0.125, device=DEVICE, dtype=torch.double)
    )
    system = Model(
        par=ParamModule(GFN1_XTB, **DD),
        config=Config.create(exclude="scf"),
        classical=(extension,),
    ).setup(numbers)

    component = system.classicals.components[-1]
    assert component is extension
    torch.testing.assert_close(
        system.classical_cache[component.label], extension.scale
    )

    charge = torch.tensor(0.0, **DD)
    compatibility = system.classicals.get_energy(
        positions,
        system.classicals.get_cache(numbers, system.ihelp),
        charge=charge,
    )
    expected = dict(system.singlepoint(positions, chrg=charge).classical)
    assert compatibility.keys() == expected.keys()
    for label, energy in compatibility.items():
        torch.testing.assert_close(energy, expected[label])


def test_custom_components_succeed_and_non_components_are_rejected() -> None:
    """Model setup accepts custom Classical/Interaction subclasses and rejects non-Components."""

    class CustomClassical(Classical):
        def get_cache(self, numbers, ihelp=None, **kwargs):
            _ = (numbers, ihelp, kwargs)
            return None

        def get_energy(self, positions, cache, **kwargs):
            _ = (cache, kwargs)
            return positions.new_zeros(positions.shape[-2])

    class RepulsionExtension(Repulsion):
        pass

    class ES2Extension(ES2):
        pass

    class ES3Extension(ES3):
        pass

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
        **DD,
    )
    par = ParamModule(GFN1_XTB, **DD)
    unique = torch.unique(numbers)
    repulsion = new_repulsion(unique, par, **DD)
    es2 = new_es2(unique, par, dtype=torch.double)
    es3 = new_es3(unique, par, dtype=torch.double)
    assert repulsion is not None and es2 is not None and es3 is not None

    for classical in (
        CustomClassical(),
        RepulsionExtension(
            arep=repulsion.arep,
            zeff=repulsion.zeff,
            kexp=repulsion.kexp,
            klight=repulsion.klight,
            cutoff=repulsion.cutoff,
            en=repulsion.en,
            enscale=repulsion.enscale,
        ).to(device=DEVICE, dtype=torch.double),
    ):
        sys_c = Model(
            par=par,
            config=Config.create(exclude=("rep", "scf")),
            classical=(classical,),
        ).setup(numbers)
        assert torch.isfinite(sys_c.singlepoint(positions).energy).all()

    for interaction in (
        ES2Extension(
            hubbard=es2.hubbard,
            lhubbard=es2.lhubbard,
            average=es2.average,
            gexp=es2.gexp,
            shell_resolved=es2.shell_resolved,
        ).to(dtype=torch.double),
        ES3Extension(
            hubbard_derivs=es3.hubbard_derivs, shell_scale=es3.shell_scale
        ).to(dtype=torch.double),
    ):
        calc = Calculator(
            numbers,
            par,
            interaction=(interaction,),
            opts={
                "verbosity": 0,
                "int_driver": "pytorch",
                "exclude": ["es2", "es3"],
            },
            dtype=torch.double,
        )
        assert torch.isfinite(calc.energy(positions)).all()

    with pytest.raises(TypeError, match="Classical"):
        Model(par=par, classical=(object(),))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Interaction"):
        Model(par=par, interaction=(object(),))  # type: ignore[arg-type]


def test_single_system_rejects_ambiguous_labels() -> None:
    """Reject labels that would collapse distinct System contributions."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)

    first_d3 = new_dispersion(
        numbers, par, charge=torch.tensor(0.0, **DD), **DD
    )
    second_d3 = new_dispersion(
        numbers, par, charge=torch.tensor(0.0, **DD), **DD
    )
    assert type(first_d3) is DispersionD3
    assert type(second_d3) is DispersionD3
    first_d3 = first_d3.replace(label="D3:shared")
    second_d3 = second_d3.replace(label="D3:shared")

    with pytest.raises(ValueError, match="D3:shared"):
        Model(
            par=par,
            config=Config.create(exclude="disp"),
            classical=(first_d3, second_d3),
        ).setup(numbers)

    class D3Extension(DispersionD3):
        pass

    extension = D3Extension(param=first_d3.param).to(
        dtype=torch.double, device=DEVICE
    )
    first_d3 = first_d3.replace(label="D3:shared-ext")
    extension = extension.replace(label="D3:shared-ext")
    with pytest.raises(ValueError, match="D3:shared-ext"):
        Model(
            par=par,
            config=Config.create(exclude="disp"),
            classical=(first_d3, extension),
        ).setup(numbers)

    repulsion_a = new_repulsion(numbers.unique(), par, **DD)
    repulsion_b = new_repulsion(numbers.unique(), par, **DD)
    assert repulsion_a is not None and repulsion_b is not None
    repulsion_a = repulsion_a.replace(label="Repulsion:extension")
    repulsion_b = repulsion_b.replace(label="Repulsion:extension")
    with pytest.raises(ValueError, match="Repulsion:extension"):
        Model(
            par=par,
            config=Config.create(exclude="rep"),
            classical=(repulsion_a, repulsion_b),
        ).setup(numbers)

    class RepulsionExtension(Repulsion):
        pass

    repulsion_extension_a = RepulsionExtension(
        arep=repulsion_a.arep,
        zeff=repulsion_a.zeff,
        kexp=repulsion_a.kexp,
        klight=repulsion_a.klight,
        cutoff=repulsion_a.cutoff,
        en=repulsion_a.en,
        enscale=repulsion_a.enscale,
    ).to(device=DEVICE, dtype=torch.double)
    repulsion_extension_b = RepulsionExtension(
        arep=repulsion_b.arep,
        zeff=repulsion_b.zeff,
        kexp=repulsion_b.kexp,
        klight=repulsion_b.klight,
        cutoff=repulsion_b.cutoff,
        en=repulsion_b.en,
        enscale=repulsion_b.enscale,
    ).to(device=DEVICE, dtype=torch.double)
    repulsion_extension_a = repulsion_extension_a.replace(
        label="Repulsion:two-subclasses"
    )
    repulsion_extension_b = repulsion_extension_b.replace(
        label="Repulsion:two-subclasses"
    )
    with pytest.raises(ValueError, match="Repulsion:two-subclasses"):
        Model(
            par=par,
            config=Config.create(exclude="rep,disp"),
            classical=(repulsion_extension_a, repulsion_extension_b),
        ).setup(numbers)

    d3_repulsion = new_repulsion(numbers.unique(), par, **DD)
    assert d3_repulsion is not None
    first_d3 = first_d3.replace(label="same-custom-label")
    d3_repulsion = d3_repulsion.replace(label="same-custom-label")
    with pytest.raises(ValueError, match="same-custom-label"):
        Model(
            par=par,
            config=Config.create(exclude="rep,disp"),
            classical=(first_d3, d3_repulsion),
        ).setup(numbers)


def test_single_system_d3_labels_preserve_order_and_identity() -> None:
    """Distinct D3 labels map to their captured Nodes in list order."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)
    first = new_dispersion(numbers, par, charge=torch.tensor(0.0, **DD), **DD)
    second = new_dispersion(numbers, par, charge=torch.tensor(0.0, **DD), **DD)
    assert type(first) is DispersionD3 and type(second) is DispersionD3
    first = first.replace(label="D3:first")
    second = second.replace(label="D3:second")

    system = Model(
        par=par,
        config=Config.create(exclude="disp"),
        classical=(first, second, first),
    ).setup(numbers)

    selected_d3 = [
        component
        for component in system.classicals.components
        if type(component) is DispersionD3
    ]
    assert selected_d3 == [first, second]
    first_d3, second_d3 = selected_d3
    assert first_d3 is first and first_d3.label == "D3:first"
    assert second_d3 is second
    assert second_d3.label == "D3:second"
    assert system.classical_cache.get("D3:first") is not None
    assert system.classical_cache.get("D3:second") is not None


def test_two_terms_of_one_type_need_distinct_labels() -> None:
    """Two Repulsion terms with distinct labels give two terms of that type."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)
    first = new_repulsion(numbers.unique(), par, **DD)
    second = new_repulsion(numbers.unique(), par, **DD)
    assert type(first) is Repulsion and type(second) is Repulsion
    first = first.replace(label="Repulsion:first")
    second = second.replace(label="Repulsion:second")

    system = Model(
        par=par,
        config=Config.create(exclude="all"),
        classical=(first, second),
    ).setup(numbers)
    assert [c.label for c in system.classicals if type(c) is Repulsion] == [
        "Repulsion:first",
        "Repulsion:second",
    ]
    assert "Repulsion:first" in system.classical_cache
    assert "Repulsion:second" in system.classical_cache

    with pytest.raises(ValueError, match="share the label 'Repulsion'"):
        builtin_twin = new_repulsion(numbers.unique(), par, **DD)
        Model(par=par, classical=(builtin_twin,)).setup(numbers)


def test_repeated_component_is_kept_once() -> None:
    """A component passed twice is one term."""
    numbers = torch.tensor([3, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)
    rep = new_repulsion(numbers.unique(), par, **DD)
    assert rep is not None
    system = Model(
        par=par, config=Config.create(exclude="all"), classical=(rep, rep)
    ).setup(numbers)
    reps = [c for c in system.classicals if type(c) is Repulsion]
    assert reps == [rep]


def test_none_component_is_rejected() -> None:
    """``None`` is not an additional component."""
    par = ParamModule(GFN1_XTB, **DD)
    with pytest.raises(TypeError, match="must not be None"):
        Model(par=par, classical=(None,))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must not be None"):
        Model(par=par, interaction=(None,))  # type: ignore[arg-type]


def test_custom_ordinary_es2_replaces_excluded_builtin() -> None:
    """The explicit ES2 setup comes from the active custom ordinary term."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
        **DD,
    )
    par = ParamModule(GFN1_XTB, **DD)
    default = new_es2(torch.unique(numbers), par, dtype=torch.double)
    assert default is not None
    custom = ES2(
        hubbard=default.hubbard,
        lhubbard=default.lhubbard,
        average=default.average,
        gexp=torch.tensor(1.4, **DD),
        shell_resolved=default.shell_resolved,
    ).to(dtype=torch.double)
    model = Model(
        par=par,
        config=Config.create(exclude="es2"),
        interaction=(custom,),
    )
    system = model.setup(numbers)

    assert system.interactions.get_interaction("ES2") is custom
    torch.testing.assert_close(
        system.interaction_setup["ES2"].gexp, custom.gexp
    )
    assert torch.isfinite(system.singlepoint(positions).energy).all()


def test_es3_custom_exact_replaces_excluded_builtin() -> None:
    """An active exact custom ES3 supplies the System setup values."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
        **DD,
    )
    par = ParamModule(GFN1_XTB, **DD)
    reference_system = Model(par=par).setup(numbers)
    reference_result = reference_system.singlepoint(positions)
    custom = new_es3(torch.unique(numbers), par, dtype=torch.double)
    assert custom is not None
    custom = custom.replace(hubbard_derivs=custom.hubbard_derivs * 2.0)
    system = Model(
        par=par,
        config=Config.create(exclude="es3"),
        interaction=(custom,),
    ).setup(numbers)

    assert system.interactions.get_interaction("ES3") is custom
    expected = system.ihelp.spread_uspecies_to_atom(custom.hubbard_derivs)
    torch.testing.assert_close(
        system.interaction_setup["ES3"].hubbard_derivs, expected
    )
    result = system.singlepoint(positions)
    assert torch.isfinite(result.energy).all()
    assert not torch.isclose(result.energy.sum(), reference_result.energy.sum())


def test_es2_subclass_evaluates_via_custom_interaction_path() -> None:
    """A custom ES2 subclass evaluates through SCF without taking the built-in slot."""
    cache_calls = []

    class ES2Extension(ES2):
        def get_cache(self, **kwargs):
            cache_calls.append(self.label)
            return super().get_cache(**kwargs)

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
        **DD,
    )
    par = ParamModule(GFN1_XTB, **DD)
    original = new_es2(torch.unique(numbers), par, dtype=torch.double)
    assert original is not None
    custom = ES2Extension(
        hubbard=original.hubbard,
        lhubbard=original.lhubbard,
        average=original.average,
        gexp=original.gexp,
        shell_resolved=original.shell_resolved,
    ).to(dtype=torch.double)
    custom = custom.replace(label="ES2")
    ref_system = Model(
        par=par, config=Config.create(int_driver="pytorch")
    ).setup(numbers)
    system = Model(
        par=par,
        config=Config.create(exclude="es2", int_driver="pytorch"),
        interaction=(custom,),
    ).setup(numbers)

    assert not [i for i in system.interactions if type(i) is ES2]
    assert "ES2" not in system.interaction_setup
    result = system.singlepoint(positions)
    assert len(cache_calls) == 1
    torch.testing.assert_close(
        result.energy, ref_system.singlepoint(positions).energy
    )


def test_es2_setup_does_not_alias_legacy_gexp() -> None:
    """In-place writes through the exact legacy ES2 object cannot alter setup."""
    from dxtb._src.components.interactions.coulomb.secondorder import (
        build_es2_coulomb,
    )

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]], **DD
    )
    system = Model(par=ParamModule(GFN1_XTB, **DD)).setup(numbers)
    es2_setup = system.interaction_setup.get("ES2")
    assert es2_setup is not None
    setup_gexp = es2_setup.gexp.clone()
    matrix = build_es2_coulomb(es2_setup, positions)

    with torch.no_grad():
        system.interactions.get_interaction("ES2").gexp.add_(0.5)

    torch.testing.assert_close(system.interaction_setup["ES2"].gexp, setup_gexp)
    torch.testing.assert_close(
        build_es2_coulomb(system.interaction_setup["ES2"], positions.clone()),
        matrix,
    )


@pytest.mark.parametrize("label", ["ES2", "ES3"])
def test_duplicate_migrated_interaction_labels_rejected(label: str) -> None:
    """Built-in plus additional ES2/ES3 labels are rejected at setup."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)
    if label == "ES2":
        interaction1 = new_es2(torch.unique(numbers), par, dtype=torch.double)
        interaction2 = new_es2(torch.unique(numbers), par, dtype=torch.double)
    else:
        interaction1 = new_es3(torch.unique(numbers), par, dtype=torch.double)
        interaction2 = new_es3(torch.unique(numbers), par, dtype=torch.double)

    assert interaction1 is not None and interaction2 is not None
    with pytest.raises(ValueError, match=f"share the label '{label}'"):
        Model(par=par, interaction=(interaction1,)).setup(numbers)


def test_calculator_reset_preserves_es2_es3_setup() -> None:
    """Legacy reset leaves migrated interaction setup and its values intact."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
        **DD,
    )
    par = ParamModule(GFN1_XTB, **DD)
    params = dict(par.named_parameters())
    gam = params["parameter_tree.element.O.gam.param"]
    gam3 = params["parameter_tree.element.O.gam3.param"]
    gam.requires_grad_(True)
    gam3.requires_grad_(True)
    calc = Calculator(numbers, par, dtype=torch.double, opts={"verbosity": 0})
    es2_setup = calc.system.interaction_setup.get("ES2")
    es3_setup = calc.system.interaction_setup.get("ES3")
    assert es2_setup is not None and es3_setup is not None

    first = calc.singlepoint(positions)
    es2_parameters = (es2_setup.hubbard, es2_setup.gexp)
    es3_parameters = es3_setup.hubbard_derivs
    second = calc.singlepoint(positions.clone())

    assert calc.system.interaction_setup["ES2"] is es2_setup
    assert calc.system.interaction_setup["ES3"] is es3_setup
    assert es2_setup.hubbard is es2_parameters[0]
    assert es2_setup.gexp is es2_parameters[1]
    assert es3_setup.hubbard_derivs is es3_parameters
    torch.testing.assert_close(first.energy, second.energy)
    setup_scalar = (
        es2_setup.hubbard.sum()
        + es2_setup.gexp
        + es3_setup.hubbard_derivs.sum()
    )
    grad_gam, grad_gam3 = torch.autograd.grad(setup_scalar, (gam, gam3))
    assert torch.isfinite(grad_gam).all()
    assert torch.isfinite(grad_gam3).all()
    assert torch.count_nonzero(grad_gam) > 0
    assert torch.count_nonzero(grad_gam3) > 0


def test_calculator_type_converts_es2_es3_setup() -> None:
    """Node.to converts setup-derived ES2/ES3 data on Calculator.type."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    calc = Calculator(
        numbers, GFN1_XTB, dtype=torch.double, opts={"verbosity": 0}
    )
    setup = calc.system.interaction_setup
    assert setup.get("ES2") is not None
    assert setup.get("ES3") is not None

    calc.type(torch.float32)

    setup = calc.system.interaction_setup
    assert setup["ES2"].gexp.dtype == torch.float32
    assert setup["ES3"].hubbard_derivs.dtype == torch.float32


def test_system_does_not_retain_mutable_integral_layer() -> None:
    """System retains immutable setup nodes, and legacy Hamiltonian classes are gone."""
    import importlib.util

    from dxtb._src.xtb.h0 import H0Setup

    assert importlib.util.find_spec("dxtb._src.xtb.abc") is None
    assert importlib.util.find_spec("dxtb._src.xtb.base") is None

    system = Model(par=ParamModule(GFN2_XTB, **DD)).setup(
        torch.tensor([3, 1], device=DEVICE)
    )
    assert isinstance(system.h0_setup, H0Setup)
    assert not hasattr(system, "integrals")


@pytest.mark.parametrize(
    "driver",
    [
        pytest.param("pytorch", id="pytorch"),
        pytest.param(
            "libcint",
            id="libcint",
            marks=pytest.mark.skipif(
                not has_libcint, reason="libcint not available"
            ),
        ),
    ],
)
def test_system_integral_setup_is_narrow(driver: str) -> None:
    """System's integral setup retains values, not model or adapter objects."""
    from dxtb._src.integral.driver.libcint import LibcintIntegralSetup
    from dxtb._src.integral.evaluation import IntegralSetup
    from dxtb._src.param import ParamModule

    calc = Calculator(
        torch.tensor([1, 1], device=DEVICE),
        GFN2_XTB,
        dtype=torch.double,
        opts={"verbosity": 0, "int_driver": driver},
    )
    system = calc.system
    assert not hasattr(system, "model")
    assert not hasattr(system, "integrals")
    setup = system.integral_setup
    assert isinstance(setup, IntegralSetup)
    assert not isinstance(setup, ParamModule)
    assert not hasattr(setup, "par")
    if setup.libcint is not None:
        assert isinstance(setup.libcint, LibcintIntegralSetup)
        assert not hasattr(setup.libcint, "ihelp")
        assert not hasattr(setup.libcint, "par")
        assert not hasattr(setup.libcint, "basis")
        assert not hasattr(setup.libcint, "driver")

    if setup.pytorch is not None:
        assert not hasattr(setup.pytorch, "par")
        assert not hasattr(setup.pytorch, "driver")


def test_setup_is_differentiable() -> None:
    """The element parameters are gathered in `setup`."""
    OutputHandler.verbosity = 0
    numbers = torch.tensor([3, 1], device=DEVICE)
    par = ParamModule(GFN1_XTB, **DD)
    arep = dict(par.named_parameters())["parameter_tree.element.H.arep.param"]
    arep.requires_grad_(True)

    system = Model(par=par).setup(numbers)
    rep_setup = system.classical_cache["Repulsion"]
    (grad,) = torch.autograd.grad(rep_setup.arep.sum(), arep)
    assert grad.abs().sum() > 0


def test_calculator_holds_the_system() -> None:
    calc = Calculator(
        torch.tensor([3, 1], device=DEVICE), GFN1_XTB, opts={"verbosity": 0}
    )
    assert calc.ihelp is calc.system.ihelp
    assert calc.classicals is calc.system.classicals
    assert calc.opts is calc.system.config


def test_calculator_model_parameter_updates_and_repeated_gradients_single_and_batch() -> (
    None
):
    """Calculator refreshes parameter setups on demand so parameter backward and mutations work."""
    numbers_1d = torch.tensor([8, 1, 1], device=DEVICE)
    pos_1d = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]], **DD
    )
    par = ParamModule(GFN1_XTB, **DD)
    par.set_differentiable("element", "O", "gam")
    gam_param = par.get("element.O.gam")

    calc_1d = Calculator(numbers_1d, par, opts={"verbosity": 0}, **DD)
    sys_initial = calc_1d.system
    assert calc_1d._ncalcs == 0

    pos_g = pos_1d.clone().requires_grad_(True)
    f1 = calc_1d.forces(pos_g)
    assert torch.isfinite(f1).all()
    assert calc_1d._ncalcs == 1
    assert calc_1d.system is sys_initial

    e1 = calc_1d.energy(pos_1d)
    assert calc_1d._ncalcs == 2
    (g_param_1,) = torch.autograd.grad(e1, gam_param)
    assert torch.isfinite(g_param_1).all() and g_param_1.abs().item() > 0.0

    e2 = calc_1d.energy(pos_1d)
    assert calc_1d._ncalcs == 3
    (g_param_2,) = torch.autograd.grad(e2, gam_param)
    torch.testing.assert_close(g_param_1, g_param_2)

    with torch.no_grad():
        gam_param.add_(0.05)

    e3 = calc_1d.energy(pos_1d)
    assert not torch.isclose(e2, e3)

    numbers_2d = torch.tensor([[8, 1, 1], [1, 1, 0]], device=DEVICE)
    pos_2d = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 0.0]],
        ],
        **DD,
    )
    calc_2d = Calculator(
        numbers_2d, par, opts={"verbosity": 0, "batch_mode": 1}, **DD
    )
    assert calc_2d._ncalcs == 0
    res_b1 = calc_2d.singlepoint(pos_2d.detach())
    assert calc_2d._ncalcs == 1
    res_b2 = calc_2d.singlepoint(pos_2d.detach())
    assert calc_2d._ncalcs == 2
    torch.testing.assert_close(res_b1.energy, res_b2.energy)

    numbers_conf = torch.tensor([[8, 1, 1], [8, 1, 1]], device=DEVICE)
    calc_conf = Calculator(
        numbers_conf, par, opts={"verbosity": 0, "batch_mode": 2}, **DD
    )
    assert len(calc_conf.systems) == 1
    assert calc_conf.system is calc_conf.systems[0]

    eb1 = calc_2d.energy(pos_2d).sum()
    (gb_1,) = torch.autograd.grad(eb1, gam_param)
    assert torch.isfinite(gb_1).all() and gb_1.abs().item() > 0.0

    eb2 = calc_2d.energy(pos_2d).sum()
    (gb_2,) = torch.autograd.grad(eb2, gam_param)
    torch.testing.assert_close(gb_1, gb_2)


@pytest.mark.parametrize("batch_mode", [1, 2])
def test_batched_calculator_captures_classical_cache_once_per_composition(
    batch_mode: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calculator captures classical setups once per System in __init__."""
    cache_calls: list[str] = []
    original_get_cache = DispersionD3.get_cache

    def counting_get_cache(self, *args, **kwargs):
        cache_calls.append(self.label)
        return original_get_cache(self, *args, **kwargs)

    monkeypatch.setattr(DispersionD3, "get_cache", counting_get_cache)

    numbers_2d = (
        torch.tensor([[8, 1, 1], [1, 1, 0]], device=DEVICE)
        if batch_mode == 1
        else torch.tensor([[8, 1, 1], [8, 1, 1]], device=DEVICE)
    )
    par = ParamModule(GFN1_XTB, **DD)
    calc = Calculator(
        numbers_2d,
        par,
        opts={"verbosity": 0, "exclude": ["scf"], "batch_mode": batch_mode},
        **DD,
    )
    expected_count = 2 if batch_mode == 1 else 1
    assert len(cache_calls) == expected_count
    sys0 = calc.systems[0]
    assert list(sys0.classical_cache.caches) == [
        component.label for component in sys0.classicals.components
    ]
    assert len(cache_calls) == expected_count


@pytest.mark.parametrize("method", ["gfn0", "gfn1", "gfn2"])
@pytest.mark.parametrize(
    "driver",
    [
        pytest.param("pytorch", id="pytorch"),
        pytest.param(
            "libcint",
            id="libcint",
            marks=pytest.mark.skipif(
                not has_libcint, reason="libcint not available"
            ),
        ),
    ],
)
def test_param_module_ownership_and_zero_eval_constructions(
    method: str, driver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model owns one ParamModule; setup and geometry evaluation construct zero."""
    from dxtb import GFN0_XTB, IndexHelper, labels

    parametrization = {
        "gfn0": GFN0_XTB,
        "gfn1": GFN1_XTB,
        "gfn2": GFN2_XTB,
    }[method]
    driver_id = (
        labels.INTDRIVER_LIBCINT
        if driver == "libcint"
        else labels.INTDRIVER_PYTORCH
    )
    opts = {"verbosity": 0, "int_driver": driver_id}

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    pos1 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.81], [0.0, 1.75, -0.45]], **DD
    )
    pos2 = pos1 + torch.tensor(
        [[0.0, 0.0, 0.03], [0.04, -0.02, 0.05], [-0.03, 0.02, -0.04]], **DD
    )

    pm = ParamModule(parametrization, **DD)

    init_calls = 0
    orig_init = ParamModule.__init__

    def spy_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(ParamModule, "__init__", spy_init)

    # Structural IndexHelper.from_numbers constructs zero ParamModule instances
    # for both Param and ParamModule inputs and yields identical structural maps.
    ihelp_from_param = IndexHelper.from_numbers(numbers, parametrization)
    ihelp_from_module = IndexHelper.from_numbers(numbers, pm)
    assert init_calls == 0
    assert torch.equal(ihelp_from_param.angular, ihelp_from_module.angular)
    assert torch.equal(
        ihelp_from_param.shells_to_ushell, ihelp_from_module.shells_to_ushell
    )
    assert torch.equal(
        ihelp_from_param.orbitals_to_shell, ihelp_from_module.orbitals_to_shell
    )

    OutputHandler.verbosity = 0

    # Direct Model.setup with an owned ParamModule constructs zero extra modules.
    model = Model(par=pm, config=Config.create(int_driver=driver_id))
    _ = model.setup(numbers)
    assert init_calls == 0

    # Calculator with ParamModule constructs zero extra modules across setup and
    # repeated singlepoint / geometry-gradient evaluations.
    calc_pm = Calculator(numbers, pm, opts=opts, **DD)
    assert calc_pm.model.par is pm
    assert init_calls == 0

    res1 = calc_pm.singlepoint(pos1)
    res2 = calc_pm.singlepoint(pos2)
    f1 = calc_pm.forces(pos1.clone().requires_grad_(True))
    f2 = calc_pm.forces(pos2.clone().requires_grad_(True))
    assert (
        torch.isfinite(res1.energy).all() and torch.isfinite(res2.energy).all()
    )
    assert torch.isfinite(f1).all() and torch.isfinite(f2).all()
    assert init_calls == 0

    # Calculator with plain Param converts exactly once at construction and zero
    # times during subsequent geometry evaluations.
    calc_par = Calculator(numbers, parametrization, opts=opts, **DD)
    assert init_calls == 1
    _ = calc_par.singlepoint(pos1)
    _ = calc_par.forces(pos2.clone().requires_grad_(True))
    assert init_calls == 1


def test_internal_numerical_setups_reject_raw_param_and_models_wrap_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Internal setup nodes require ParamModule; Model.setup wraps nothing."""
    from dxtb import GFN0_XTB, IndexHelper, labels
    from dxtb._src.integral.evaluation import setup_integral_evaluation
    from dxtb._src.xtb import (
        setup_gfn0_h0,
        setup_gfn1_h0,
        setup_gfn2_h0,
        setup_h0,
    )

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    ihelp_gfn1 = IndexHelper.from_numbers(numbers, GFN1_XTB)

    with pytest.raises(TypeError, match="ParamModule"):
        setup_integral_evaluation(
            numbers,
            GFN1_XTB,  # type: ignore[arg-type]
            ihelp_gfn1,
            driver_type=labels.INTDRIVER_PYTORCH,
            intlevel=labels.INTLEVEL_OVERLAP,
        )

    for setup_fn in (setup_h0, setup_gfn0_h0, setup_gfn1_h0, setup_gfn2_h0):
        with pytest.raises(TypeError, match="ParamModule"):
            setup_fn(numbers, GFN1_XTB, ihelp_gfn1)  # type: ignore[arg-type]

    init_calls = 0
    orig_init = ParamModule.__init__

    def spy_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(ParamModule, "__init__", spy_init)

    pm = ParamModule(GFN1_XTB, **DD)
    init_calls = 0
    _ = Model(par=pm).setup(numbers)
    assert init_calls == 0

    pos32 = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.81], [0.0, 1.75, -0.45]],
        device=DEVICE,
        dtype=torch.float32,
    )
    for setup_fn, par in (
        (setup_gfn0_h0, GFN0_XTB),
        (setup_gfn1_h0, GFN1_XTB),
        (setup_gfn2_h0, GFN2_XTB),
    ):
        monkeypatch.undo()
        pm64 = ParamModule(par, device=DEVICE, dtype=torch.float64)
        params_before = dict(pm64.named_parameters())
        buffers_before = dict(pm64.named_buffers())
        monkeypatch.setattr(ParamModule, "__init__", spy_init)
        init_calls = 0

        ih = IndexHelper.from_numbers(numbers, pm64)
        h0_32 = setup_fn(numbers, pm64, ih, device=DEVICE, dtype=torch.float32)
        assert h0_32.dtype == torch.float32
        sys32 = (
            Model(
                par=pm64,
                config=Config.create(int_driver=labels.INTDRIVER_PYTORCH),
            )
            .setup(numbers)
            .to(device=DEVICE, dtype=torch.float32)
        )
        res32 = sys32.singlepoint(pos32)
        assert res32.energy.dtype == torch.float32
        assert torch.isfinite(res32.energy).all()
        calc_inherit = Calculator(
            numbers,
            pm64,
            device=DEVICE,
            opts={"verbosity": 0, "int_driver": labels.INTDRIVER_PYTORCH},
        )
        assert calc_inherit.dtype == torch.float64
        assert init_calls == 0
        for k, v in pm64.named_parameters():
            assert v is params_before[k] and (
                not v.is_floating_point() or v.dtype == torch.float64
            )

        for k, v in pm64.named_buffers():
            assert v is buffers_before[k] and (
                not v.is_floating_point() or v.dtype == torch.float64
            )

    meta_setup = setup_h0(numbers, pm, ihelp_gfn1).to(device="meta")
    assert meta_setup.device.type == "meta"
    assert meta_setup.numbers.device.type == "meta"
    with pytest.raises(
        ValueError, match="All input tensors must be on the same device"
    ):
        setup_h0(numbers, pm, ihelp_gfn1.to(device="meta"))
