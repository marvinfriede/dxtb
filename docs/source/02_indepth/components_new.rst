.. _indepth_components_new:

Creating New Components
=======================

``dxtb`` supports both custom **classical** contributions (geometry-dependent,
SCF-charge-independent energy terms) and custom self-consistent **interactions**
(charge- or multipole-dependent terms coupled into the SCF cycle). Custom
components can be passed to :class:`~dxtb.calculators.Model` or
:class:`~dxtb.Calculator`, including direct subclasses of
:class:`~dxtb.components.base.Classical` /
:class:`~dxtb.components.base.Interaction` as well as
subclasses of built-in components.

.. note::

   Uniform external electric fields and electric field gradients are evaluation
   inputs rather than setup-time components: pass ``field=`` or ``field_grad=``
   to :meth:`~dxtb.calculators.System.singlepoint` or
   :meth:`~dxtb.Calculator.singlepoint`.


Custom Classical Components
---------------------------

A custom classical contribution inherits from
:class:`~dxtb.components.base.Classical` and implements:

1. :meth:`~dxtb.components.base.Classical.get_cache`: builds
   composition-dependent setup data from ``numbers`` and
   :class:`~dxtb.IndexHelper` during :meth:`~dxtb.calculators.Model.setup`.
2. :meth:`~dxtb.components.base.Classical.get_energy`: evaluates
   atom-resolved energies of shape ``(..., nat)`` from ``positions`` (shape
   ``(..., nat, 3)``) and the setup cache. Single-system evaluation forwards the
   total molecular charge via ``charge=charge``, so ``get_energy`` should accept
   ``charge: Tensor | None = None`` or ``**kwargs: Any``.

.. code-block:: python

    from typing import Any
    import torch
    from tad_mctc.tree import child
    from dxtb import Calculator, GFN1_XTB, IndexHelper
    from dxtb.components.base import Classical, ClassicalCache
    from dxtb.typing import DD, Tensor, override


    class HarmonicRestraintCache(ClassicalCache):
        """Composition-dependent setup data for the harmonic restraint."""

        force_constant: Tensor = child()


    class HarmonicRestraint(Classical):
        """Isotropic harmonic restraint around the origin."""

        force_constant: Tensor = child()

        @override
        def get_cache(
            self,
            numbers: Tensor,
            ihelp: IndexHelper | None = None,
        ) -> HarmonicRestraintCache:
            """Create composition-dependent setup data."""
            return HarmonicRestraintCache(force_constant=self.force_constant)

        @override
        def get_energy(
            self,
            positions: Tensor,
            cache: HarmonicRestraintCache,
            **_: Any,
        ) -> Tensor:
            """Return atom-resolved harmonic restraint energies."""
            return 0.5 * cache.force_constant * positions.square().sum(dim=-1)


    dd: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    restraint = HarmonicRestraint(force_constant=torch.tensor(0.05, **dd))

    numbers = torch.tensor([3, 1], device=dd["device"])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], **dd)

    calc = Calculator(numbers, GFN1_XTB, classical=(restraint,), **dd)
    result = calc.singlepoint(positions)
    print(result.energy.sum(-1))


Custom Self-Consistent Interactions
-----------------------------------

A custom SCF interaction inherits from
:class:`~dxtb.components.base.Interaction` and implements
:meth:`~dxtb.components.base.Interaction.get_cache` together
with the relevant potential and energy hooks:

- Shell-resolved monopoles: :meth:`get_monopole_shell_potential` and
  :meth:`get_monopole_shell_energy` (shape ``(..., nsh)``).
- Atom-resolved monopoles: :meth:`get_monopole_atom_potential` and
  :meth:`get_monopole_atom_energy` (shape ``(..., nat)``).
- Atomic dipoles: :meth:`get_dipole_atom_potential` (shape ``(..., nat, 3)``)
  and :meth:`get_dipole_atom_energy` (shape ``(..., nat)``).
- Atomic quadrupoles: :meth:`get_quadrupole_atom_potential` (shape
  ``(..., nat, 6)``) and :meth:`get_quadrupole_atom_energy` (shape
  ``(..., nat)``).

Each potential hook must return the partial derivative
:math:`\partial E_{\text{int}} / \partial q` of the corresponding energy hook
so that the variational SCF fixed point and implicit differentiation
(``differentiation="implicit"``) remain consistent with unrolled differentiation
(``differentiation="unrolled"``). Monopole hooks may omit ``qdp`` and ``qqp``
from their signatures when unused. An interaction that uses atomic dipole or
quadrupole moments declares the integrals it needs as a class attribute, e.g.
``int_level: ClassVar[int] = dxtb.labels.INTLEVEL_DIPOLE``; overriding a dipole
(quadrupole) hook with a lower ``int_level`` raises a ``TypeError`` when the
class is defined. With ``auto_int_level=True`` (default), the integral level is
raised to the highest ``int_level`` of all interactions.
Unlike classical setups,
:meth:`~dxtb.components.base.Interaction.get_cache` is geometry-dependent and is
evaluated fresh on each singlepoint call.

.. code-block:: python

    import torch
    from tad_mctc.tree import child
    from dxtb import Calculator, GFN1_XTB, IndexHelper
    from dxtb.components.base import Interaction, InteractionCache
    from dxtb.typing import DD, Tensor, override


    class OnsiteShiftCache(InteractionCache):
        """Per-geometry interaction cache."""

        shift: Tensor = child()
        hardness: Tensor = child()


    class OnsiteShift(Interaction):
        """Quadratic atomic charge penalty coupled self-consistently."""

        scale: Tensor = child()
        hardness: Tensor = child()

        @override
        def get_cache(
            self,
            *,
            numbers: Tensor | None = None,
            positions: Tensor | None = None,
            ihelp: IndexHelper | None = None,
        ) -> OnsiteShiftCache:
            assert positions is not None
            radial = self.scale * positions.square().sum(dim=-1)
            return OnsiteShiftCache(shift=radial, hardness=self.hardness)

        @override
        def get_monopole_atom_potential(
            self,
            cache: OnsiteShiftCache,
            qat: Tensor,
            qdp: Tensor | None = None,
            qqp: Tensor | None = None,
        ) -> Tensor:
            return cache.shift + cache.hardness * qat

        @override
        def get_monopole_atom_energy(
            self,
            cache: OnsiteShiftCache,
            qat: Tensor,
            qdp: Tensor | None = None,
            qqp: Tensor | None = None,
        ) -> Tensor:
            return cache.shift * qat + 0.5 * cache.hardness * qat.square()


    dd: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    interaction = OnsiteShift(
        scale=torch.tensor(0.02, **dd),
        hardness=torch.tensor(0.10, **dd),
    )

    numbers = torch.tensor([8, 1, 1], device=dd["device"])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.7, -0.4]],
        **dd,
    )

    calc = Calculator(
        numbers,
        GFN1_XTB,
        interaction=(interaction,),
        opts={"int_driver": "pytorch"},
        **dd,
    )
    result = calc.singlepoint(positions)
    print(result.energy.sum(-1))


Transforms, ``vmap``, and Differentiation
-----------------------------------------

- **Component labels**: Distinct
  :class:`~dxtb.components.base.Interaction` instances and distinct
  :class:`~dxtb.components.base.Classical` instances must have unique
  ``label`` strings, also with respect to the built-in components of the
  parametrization (e.g., ``Repulsion``, ``ShortRangeBond``, ``DispersionD3``,
  ``DispersionD4``, ``IES``, ``Halogen``). The label identifies a component's
  cache and its ``(label, energy)`` entry in ``Result.classical``. Duplicate
  labels raise :class:`ValueError` when the
  :class:`~dxtb.calculators.Model` is created or when
  :meth:`~dxtb.calculators.Model.setup` adds the built-in components. A
  ``Calculator`` sets up every structure of a batch (``batch_mode=1`` padded
  batches and ``batch_mode=2`` conformer batches) with the same
  ``Model.setup``, so the same rule applies to batches. Passing the same
  component object twice keeps it once.
- **Components are Nodes**: Components and their caches are
  :class:`tad_mctc.tree.Node` objects: frozen dataclasses whose fields are
  declared with :func:`~tad_mctc.tree.child` (tensors, Nodes, lists, tuples
  or dicts of them, or static hashable values; ``child(keep_dtype=True)`` for
  fixed-precision tensors) and :func:`~tad_mctc.tree.context` (static
  hashable values). They are constructed with keyword arguments, must not
  define ``__init__`` (use ``_normalize`` to fill in derived fields, or a
  classmethod constructor), and convert with ``.to()`` and ``.type()``. All
  floating-point tensors of a component share one dtype, and all its tensors
  one device. Extra components are not converted: they must have the
  floating-point dtype and the device of the parametrization, otherwise the
  :class:`~dxtb.Calculator` (or ``Model``) raises a ``DtypeError`` or
  ``DeviceError``. Converting the Calculator or System converts them along.
- **Immutability**: A component's fields cannot be reassigned. To change a
  parameter, create a new component with ``component.replace(...)`` and build
  a new Model, System or :class:`~dxtb.Calculator` from it; a System keeps
  the setup computed from the components it was built with. Changing the
  contents of a field in place (an in-place tensor operation, or assigning to
  an entry of a dict field) is not supported and gives undefined results.
- **Setup data**: ``get_cache`` must return a ``Node`` (such as a
  ``ClassicalCache`` or ``InteractionCache``), a tensor, ``None``, or a list,
  tuple (including a ``NamedTuple``) or dict of them; anything else raises
  :class:`TypeError` at setup. Its tensors must have the floating-point dtype
  and the device of the parametrization (classicals, at setup) or of the
  positions (interactions, for each geometry); they are not converted.
- **Hook purity and ``vmap`` compatibility**: ``get_cache``, ``get_energy``,
  and interaction potential/energy hooks must be pure functions of their
  arguments and the component's fields. Single-system evaluation operates on
  one 1D :class:`~dxtb.calculators.System`; conformer/CREST batches can be
  evaluated directly with external ``torch.func.vmap`` over a 1D
  :class:`~dxtb.Calculator` or :class:`~dxtb.calculators.System` when using
  PyTorch integrals, while right-padded 2D batches (``batch_mode=1`` /
  ``batch_mode=2``) are evaluated per structure via the compatibility adapter.
  Custom components that rely on operations unsupported by ``torch.func.vmap``
  (such as ``.item()`` or data-dependent host branching) should be evaluated
  serially or via the ``batch_mode=1`` / ``batch_mode=2`` compatibility adapter
  rather than external ``torch.func.vmap``.
- **Differentiation**: Tensor fields of a component or its cache participate
  in autograd under both ``differentiation="unrolled"`` and
  ``differentiation="implicit"``.
