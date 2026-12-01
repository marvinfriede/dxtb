"""Independent single-System lane evaluation and vmap eligibility."""

from __future__ import annotations

import pytest
import torch
from tad_mctc.tree import child, context

from dxtb import GFN1_XTB, Calculator, ParamModule, labels
from dxtb._src.calculators.batch import _is_vmap_eligible
from dxtb._src.calculators.model import Model, System
from dxtb._src.calculators.singlepoint import singlepoint
from dxtb._src.components.classicals import DispersionD3
from dxtb._src.components.classicals.base import Classical
from dxtb._src.components.classicals.dispersion import new_dispersion
from dxtb._src.components.interactions.base import (
    Interaction,
    InteractionCache,
)
from dxtb._src.components.interactions.container import Charges
from dxtb._src.components.interactions.field.efield import LABEL_EFIELD
from dxtb.config import Config

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def _system(
    numbers: list[int],
    *,
    driver: int = labels.INTDRIVER_PYTORCH,
    classical: tuple[Classical, ...] = (),
    interaction: tuple[Interaction, ...] = (),
) -> System:
    config = Config.create(
        method="GFN1-xTB",
        differentiation="unrolled",
        int_driver=driver,
        int_level=labels.INTLEVEL_QUADRUPOLE,
    )
    model = Model(
        par=ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE),
        config=config,
        classical=classical,
        interaction=interaction,
    )
    return model.setup(torch.tensor(numbers, device=DEVICE))


def _positions(numbers: list[int], shift: float = 0.0) -> torch.Tensor:
    base = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=DTYPE)
    if len(numbers) == 2:
        return base + shift
    return (
        torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.4, 1.0],
                [0.0, -1.4, 1.0],
            ],
            dtype=DTYPE,
        )
        + shift
    )


_CACHE_CALLS: list[str] = []


class _GeometryInteractionCache(InteractionCache):
    geometry_scale: torch.Tensor = child()


class _NonzeroInteraction(Interaction):
    label: str = context(default="E6bCustomNonzeroInteraction")

    def get_cache(self, *, numbers=None, positions=None, ihelp=None):
        _ = (numbers, ihelp)
        assert positions is not None
        return _GeometryInteractionCache(
            geometry_scale=positions.square().sum() * 1.0e-1
        )

    def get_monopole_atom_potential(
        self,
        cache: InteractionCache,
        qat: torch.Tensor,
        qdp: torch.Tensor | None = None,
        qqp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (qdp, qqp)
        assert isinstance(cache, _GeometryInteractionCache)
        atom_shape = qat.shape[-1]
        pattern = torch.arange(atom_shape, dtype=qat.dtype, device=qat.device)
        return cache.geometry_scale * pattern

    def get_monopole_atom_energy(
        self, cache: InteractionCache, qat: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        _ = kwargs
        assert isinstance(cache, _GeometryInteractionCache)
        return 0.5 * cache.geometry_scale * qat.square()


class _CacheClassical(Classical):
    label: str = context(default="E6bCacheClassical")

    def get_cache(self, numbers, ihelp=None, **kwargs):
        _ = (ihelp, kwargs)
        _CACHE_CALLS.append(self.label)
        return numbers.to(dtype=DTYPE).sum()

    def get_energy(self, positions, cache, **kwargs):
        _ = kwargs
        atom_scale = cache / positions.shape[-2]
        return atom_scale * positions.square().sum(dim=-1) * 1.0e-4


def _extra_d3(numbers: list[int], label: str) -> DispersionD3:
    """Create an additional built-in D3 Classical with its own label."""
    component = new_dispersion(
        torch.tensor(numbers, device=DEVICE),
        ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE),
        device=DEVICE,
        dtype=DTYPE,
    )
    assert type(component) is DispersionD3
    component = component.replace(label=label)
    return component


def test_libcint_independent_evaluation_matches_independent_serial_systems() -> (
    None
):
    pytest.importorskip("tad_libcint")
    na, nb = [1, 1], [8, 1, 1]
    a = _system(na, driver=labels.INTDRIVER_LIBCINT)
    b = _system(nb, driver=labels.INTDRIVER_LIBCINT)
    pa, pb = _positions(na), _positions(nb)
    assert not _is_vmap_eligible(a)
    assert not _is_vmap_eligible(b)

    for system, pos in zip((a, b), (pa, pb)):
        actual = singlepoint(system, pos)
        expected = system.singlepoint(pos)
        torch.testing.assert_close(actual.energy, expected.energy)
        torch.testing.assert_close(actual.hcore, expected.hcore)
        torch.testing.assert_close(actual.overlap, expected.overlap)


def test_libcint_independent_evaluation_preserves_shared_fields_and_responses() -> (
    None
):
    pytest.importorskip("tad_libcint")
    numbers = [1, 1]
    system = _system(numbers, driver=labels.INTDRIVER_LIBCINT)
    field = torch.tensor([0.01, -0.02, 0.015], dtype=DTYPE, requires_grad=True)
    field_grad = torch.eye(3, dtype=DTYPE) * 0.002
    pos_a = _positions(numbers).requires_grad_()
    pos_b = _positions(numbers).requires_grad_()
    result = [
        singlepoint(system, pos, field=field, field_grad=field_grad)
        for pos in (pos_a, pos_b)
    ]
    serial = system.singlepoint(pos_a, field=field, field_grad=field_grad)
    torch.testing.assert_close(result[0].energy, serial.energy)
    (composed_field_grad,) = torch.autograd.grad(
        result[0].energy.sum(), field, retain_graph=True
    )
    (serial_field_grad,) = torch.autograd.grad(serial.energy.sum(), field)
    torch.testing.assert_close(composed_field_grad, serial_field_grad)
    (physical_pos_grad,) = torch.autograd.grad(result[0].energy.sum(), pos_a)
    assert torch.count_nonzero(physical_pos_grad) > 0


def test_libcint_independent_evaluation_keeps_per_system_charge_and_spin() -> (
    None
):
    pytest.importorskip("tad_libcint")
    na, nb = [1, 1], [8, 1, 1]
    a = _system(na, driver=labels.INTDRIVER_LIBCINT)
    b = _system(nb, driver=labels.INTDRIVER_LIBCINT)
    pa, pb = _positions(na), _positions(nb)
    for system, pos, charge, spin in zip((a, b), (pa, pb), (1, 0), (1, 0)):
        result = singlepoint(
            system,
            pos,
            torch.tensor(float(charge), dtype=DTYPE),
            torch.tensor(float(spin), dtype=DTYPE),
        )
        serial = system.singlepoint(pos, chrg=charge, spin=spin)
        torch.testing.assert_close(result.energy, serial.energy)
        torch.testing.assert_close(result.scf, serial.scf)
        assert result.charges is not None and serial.charges is not None
        torch.testing.assert_close(result.charges.mono, serial.charges.mono)


def test_libcint_independent_evaluation_preserves_model_parameter_gradient() -> (
    None
):
    pytest.importorskip("tad_libcint")
    par = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    kpol = par.parameter_tree.hamiltonian.xtb.kpol.param
    kpol.requires_grad_(True)
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    config = Config.create(
        method="GFN1-xTB",
        int_driver=labels.INTDRIVER_LIBCINT,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        fermi_etemp=0.0,
    )
    system = Model(par=par, config=config).setup(numbers)
    positions = _positions(numbers.tolist()).requires_grad_()
    composed = singlepoint(system, positions)
    (composed_grad,) = torch.autograd.grad(
        composed.energy.sum(), kpol, retain_graph=True
    )

    serial_positions = positions.detach().clone().requires_grad_()
    serial = system.singlepoint(serial_positions)
    (serial_grad,) = torch.autograd.grad(serial.energy.sum(), kpol)
    torch.testing.assert_close(composed_grad, serial_grad)
    assert torch.isfinite(composed_grad).all()
    assert torch.count_nonzero(composed_grad) > 0
    assert par.parameter_tree.hamiltonian.xtb.kpol.param is kpol


def test_field_label_conflict_is_not_silently_replaced() -> None:
    """Explicit field= rejects Systems carrying a same-label custom Interaction."""
    custom = _NonzeroInteraction()
    custom = custom.replace(label=LABEL_EFIELD)
    numbers = [1, 1]
    system = _system(numbers, interaction=(custom,))
    with pytest.raises(ValueError, match="ElectricField"):
        singlepoint(
            system, _positions(numbers), field=torch.ones(3, dtype=DTYPE)
        )


def test_custom_interaction_independent_and_vmap_eligibility() -> None:
    """Tensor-only custom Interactions are vmap-eligible and match serial evaluation."""
    interaction = _NonzeroInteraction()
    na, nb = [1, 1], [3, 1]
    a = _system(na, interaction=(interaction,))
    b = _system(nb, interaction=(interaction,))
    pa, pb = _positions(na), _positions(nb)
    assert _is_vmap_eligible(a)
    for system, pos in zip((a, b), (pa, pb)):
        actual = singlepoint(system, pos)
        expected = system.singlepoint(pos)
        torch.testing.assert_close(actual.energy, expected.energy)


def test_custom_classical_cache_and_non_component_rejection() -> None:
    """Tensor-only custom Classicals are vmap-eligible while opaque caches fall back."""
    _CACHE_CALLS.clear()
    component = _CacheClassical()
    numbers = [1, 1]
    system = _system(numbers, classical=(component,))
    positions = _positions(numbers)
    assert _is_vmap_eligible(system)
    assert len(_CACHE_CALLS) == 1
    first = singlepoint(system, positions)
    second = singlepoint(system, positions)
    first_classicals = dict(first.classical)
    second_classicals = dict(second.classical)
    assert component.label in first_classicals
    assert torch.count_nonzero(first_classicals[component.label]) > 0
    torch.testing.assert_close(
        first_classicals[component.label], second_classicals[component.label]
    )
    torch.testing.assert_close(first.energy, second.energy)

    class _OpaqueClassical(Classical):
        def get_cache(self, numbers, ihelp=None, **kwargs):
            _ = (numbers, ihelp, kwargs)
            return object()

        def get_energy(self, positions, cache, **kwargs):
            _ = (cache, kwargs)
            return positions.new_zeros(positions.shape[-2])

    # setup data must be a Node, a tensor, None, or a container of them
    with pytest.raises(TypeError, match="'_OpaqueClassical.get_cache'"):
        _system(numbers, classical=(_OpaqueClassical(),))

    with pytest.raises(TypeError, match="Classical"):
        _system([1, 1], classical=(object(),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Interaction"):
        _system([1, 1], interaction=(object(),))  # type: ignore[arg-type]


def test_independent_evaluation_preserves_custom_classical_position_gradient() -> (
    None
):
    """Independent evaluation preserves position gradients through custom Classicals."""
    component = _CacheClassical()
    numbers = [1, 1]
    system = _system(numbers, classical=(component,))
    mapped_pos = _positions(numbers).requires_grad_()
    serial_pos = _positions(numbers).requires_grad_()
    result = singlepoint(system, mapped_pos)
    serial = system.singlepoint(serial_pos)
    (mapped_grad,) = torch.autograd.grad(result.energy.sum(), mapped_pos)
    (serial_grad,) = torch.autograd.grad(serial.energy.sum(), serial_pos)
    torch.testing.assert_close(mapped_grad, serial_grad)
    assert torch.count_nonzero(mapped_grad) > 0


def test_independent_evaluation_preserves_additional_classical_position_gradient() -> (
    None
):
    numbers = [1, 1]
    component = _extra_d3(numbers, "D3:extra")
    system = _system(numbers, classical=(component,))
    mapped_pos = _positions(numbers).requires_grad_()
    serial_pos = _positions(numbers).requires_grad_()
    result = singlepoint(system, mapped_pos)
    serial = system.singlepoint(serial_pos)
    (mapped_grad,) = torch.autograd.grad(result.energy.sum(), mapped_pos)
    (serial_grad,) = torch.autograd.grad(serial.energy.sum(), serial_pos)
    torch.testing.assert_close(mapped_grad, serial_grad)
    assert torch.count_nonzero(mapped_grad) > 0


def test_negative_outer_maxiter_keeps_functional_error_policy() -> None:
    config = Config.create(
        method="GFN1-xTB",
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        maxiter=-1,
    )
    system = Model(
        par=ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE), config=config
    ).setup(torch.tensor([1, 1], device=DEVICE))
    pos = _positions([1, 1])
    with pytest.raises(ValueError, match="maxiter >= 0"):
        singlepoint(system, pos)
    with pytest.raises(ValueError, match="maxiter >= 0"):
        torch.func.vmap(system.singlepoint)(torch.stack((pos, pos)))


def test_classical_only_calculation_retains_separate_route() -> None:
    numbers = [1, 1]
    config = Config.create(
        method="GFN1-xTB",
        int_driver=labels.INTDRIVER_PYTORCH,
        int_level=labels.INTLEVEL_QUADRUPOLE,
        exclude="scf",
    )
    system = Model(
        par=ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE), config=config
    ).setup(torch.tensor(numbers, device=DEVICE))
    assert not _is_vmap_eligible(system)
    result = singlepoint(system, _positions(numbers))
    assert result.scf is not None
    assert torch.count_nonzero(result.scf) == 0
    assert result.charges is None


def test_heterogeneous_classical_results_keep_per_system_schema() -> None:
    """Each heterogeneous lane retains its own configured classical labels."""
    numbers = [1, 1]
    first_component = _extra_d3(numbers, "D3:first")
    second_component = _extra_d3(numbers, "D3:second")
    first_system = _system(numbers, classical=(first_component,))
    second_system = _system(numbers, classical=(second_component,))
    results = [
        singlepoint(first_system, _positions(numbers)),
        singlepoint(second_system, _positions(numbers, shift=0.1)),
    ]

    assert first_component.label in dict(results[0].classical)
    assert second_component.label not in dict(results[0].classical)
    assert second_component.label in dict(results[1].classical)
    assert first_component.label not in dict(results[1].classical)
    labels_0 = tuple(label for label, _ in results[0].classical)
    labels_1 = tuple(label for label, _ in results[1].classical)
    common_0 = tuple(
        label for label in labels_0 if label != first_component.label
    )
    common_1 = tuple(
        label for label in labels_1 if label != second_component.label
    )
    assert common_0 == common_1


def test_s13_strategy_method_and_differentiation_eligibility() -> None:
    """Verify Section 7/8 strategy, method, variable, and response routing."""
    from dxtb import GFN2_XTB
    from dxtb.scf import (
        AndersonConverger,
        AndersonConvergerSettings,
        BroydenConverger,
        BroydenConvergerSettings,
        CDIISConverger,
        CDIISConvergerSettings,
        LinearConverger,
        SCFDifferentiation,
        SCFVariable,
    )

    par_gfn1 = ParamModule(GFN1_XTB, device=DEVICE, dtype=DTYPE)
    par_gfn2 = ParamModule(GFN2_XTB, device=DEVICE, dtype=DTYPE)
    nums_h2 = torch.tensor([1, 1], device=DEVICE)
    nums_h2o = torch.tensor([8, 1, 1], device=DEVICE)
    pos_h2 = _positions([1, 1])
    pos_h2o = _positions([8, 1, 1])

    anderson = AndersonConverger(AndersonConvergerSettings())
    broyden = BroydenConverger(BroydenConvergerSettings())
    cdiis = CDIISConverger(CDIISConvergerSettings())
    linear = LinearConverger()

    # 1. Mixers in unrolled mode -> MAPPED
    mapped_mixers = [
        (par_gfn1, "GFN1-xTB", linear, SCFVariable.CHARGE),
        (par_gfn1, "GFN1-xTB", linear, SCFVariable.POTENTIAL),
        (par_gfn1, "GFN1-xTB", anderson, SCFVariable.POTENTIAL),
        (par_gfn1, "GFN1-xTB", anderson, SCFVariable.CHARGE),
        (par_gfn1, "GFN1-xTB", broyden, SCFVariable.POTENTIAL),
        (par_gfn1, "GFN1-xTB", cdiis, SCFVariable.FOCK),
        (par_gfn2, "GFN2-xTB", anderson, SCFVariable.POTENTIAL),
        (par_gfn2, "GFN2-xTB", anderson, SCFVariable.CHARGE),
        (par_gfn2, "GFN2-xTB", cdiis, SCFVariable.FOCK),
    ]
    for par, method_name, mixer_obj, var in mapped_mixers:
        cfg = Config.create(
            method=method_name,
            int_driver=labels.INTDRIVER_PYTORCH,
            int_level=labels.INTLEVEL_QUADRUPOLE,
            mixer=mixer_obj,
            variable=var,
            differentiation=SCFDifferentiation.UNROLLED,
            convergence="tight",
            maxiter=15,
        )
        model = Model(par=par, config=cfg)
        s_a = model.setup(nums_h2)
        s_b = model.setup(nums_h2o)
        assert _is_vmap_eligible(s_a)
        assert _is_vmap_eligible(s_b)
        padded_nums = torch.tensor([[1, 1, 0], [8, 1, 1]], device=DEVICE)
        pos_h2_pad = torch.zeros_like(pos_h2o)
        pos_h2_pad[:2] = pos_h2
        packed = Calculator(
            padded_nums, par, opts=cfg, device=DEVICE, dtype=DTYPE
        ).singlepoint(torch.stack((pos_h2_pad, pos_h2o)))
        ref_a = s_a.singlepoint(pos_h2)
        ref_b = s_b.singlepoint(pos_h2o)
        torch.testing.assert_close(
            packed.energy[0, :2], ref_a.energy, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            packed.energy[1, :3], ref_b.energy, atol=1e-11, rtol=1e-11
        )

        # Two conformers run as a grouped vmap.
        grouped_calc = Calculator(
            torch.stack((nums_h2o, nums_h2o)),
            par,
            opts=cfg,
            device=DEVICE,
            dtype=DTYPE,
        )
        assert grouped_calc.plan.groups[0].use_vmap
        grouped = grouped_calc.singlepoint(torch.stack((pos_h2o, pos_h2o)))
        for lane in range(2):
            torch.testing.assert_close(
                grouped.energy[lane], ref_b.energy, atol=1e-11, rtol=1e-11
            )

    # 2. Mixers under IMPLICIT differentiation (including CDIIS in FOCK)
    implicit_cases = [
        ("broyden", None),
        (cdiis, SCFVariable.FOCK),
        (anderson, SCFVariable.POTENTIAL),
    ]
    for mixer_val, var_val in implicit_cases:
        cfg_imp = Config.create(
            method="GFN1-xTB",
            int_driver=labels.INTDRIVER_PYTORCH,
            int_level=labels.INTLEVEL_QUADRUPOLE,
            mixer=mixer_val,
            variable=var_val,
            differentiation=SCFDifferentiation.IMPLICIT,
            fermi_etemp=0.0,
            convergence="tight",
        )
        model_imp = Model(par=par_gfn1, config=cfg_imp)
        sys_imp_b = model_imp.setup(nums_h2o)
        p_a = torch.zeros((3, 3), device=DEVICE, dtype=DTYPE)
        p_a[:2] = pos_h2
        p_a.requires_grad_(True)
        p_b = pos_h2o.detach().clone().requires_grad_(True)
        calc_imp = Calculator(
            torch.tensor([[1, 1, 0], [8, 1, 1]], device=DEVICE),
            par_gfn1,
            opts=cfg_imp,
            device=DEVICE,
            dtype=DTYPE,
        )
        packed_imp = calc_imp.singlepoint(torch.stack((p_a, p_b)))
        g_a, g_b = torch.autograd.grad(packed_imp.energy.sum(), (p_a, p_b))
        p_b_ref = pos_h2o.detach().clone().requires_grad_(True)
        ref_b = sys_imp_b.singlepoint(p_b_ref)
        (g_b_ref,) = torch.autograd.grad(ref_b.energy.sum(), p_b_ref)
        torch.testing.assert_close(
            packed_imp.energy[1, :3], ref_b.energy, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(g_b, g_b_ref, atol=1e-9, rtol=1e-9)
