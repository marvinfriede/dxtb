# SCF failure status: one policy instead of `eager`

Status: **proposal** (not implemented), revised after two reviews; approved in principle. Base:
`5bb8565c` (`origin/refactor`).

## 1. Problem

`eager` (on `singlepoint()`, `scf.solve()` and `_solve_noniterative()`) mixes
two questions:

1. Should a failure raise or warn, or only be reported in the result?
2. May the code read tensor values on the host?

Only the unrolled SCF honours it fully, and the routes into the SCF choose it
differently. The result is that the same failure raises, warns, passes
silently or is silently corrected, depending on the entry point and the
differentiation mode (table below).

The second question no longer needs a flag. The existing host read
(`_host_view` → `unwrap_functorch_tensor`) works under `torch.func`
transforms and `vmap` and returns `None` under `torch.compile`, tracing and
dispatch modes, so a check built on it is skipped there automatically.

The first question is a property of the caller, not of the solver: the
functional `System.singlepoint` reports failures in its `Result` (the E6a
contract), while the `Calculator` and the property functions, which return
no `Result`, raise or warn.

## 2. Current behaviour

Entry points:

- **A**: `Calculator.singlepoint` and `Calculator.energy`: `singlepoint(...,
  eager=True)`.
- **B**: `System.singlepoint`: `eager=False`.
- **C**: property functions on the fixed-P̃ route (`_can_use_fixed_ptilde`:
  implicit SCF, not compiling, charge/spin/temperature not differentiated):
  `_solve_step_from_geom` → `solve_primal_fixed_point`, `_validate_post_solve`.
- **D**: property functions on the generic route: `_energy_core` →
  `_singlepoint_core(..., eager=False)`. Covers unrolled SCF, `torch.compile`,
  differentiated charge/spin/temperature, and atomic Fermi partition.
- **E**: GFN0 (no iterations): `_solve_noniterative`.

Under `torch.compile` every check below is skipped (the host read returns
`None`).

| Failure | A, implicit | A, unrolled | B / D, implicit | B / D, unrolled | C | E, eager / not |
|---|---|---|---|---|---|---|
| Outer non-convergence | raise | warn (raise with `force_convergence`) | raise | **silent** | raise | n/a |
| Post-solve invalid (electron count, non-finite) | raise | warn as "did not converge" | raise | **silent** | raise | n/a |
| Fermi failure codes | raise | raise | raise | **silent** | raise | raise / **silent** |
| Spin inconsistent with electron count | raise | raise | **corrected** | **corrected** | **corrected** | raise / raise if charge is concrete |
| Guess changes the total charge | raise | raise | unchecked | unchecked | unchecked | n/a |
| `maxiter=0` | config error | one-shot, no warning | config error | one-shot | config error | n/a |

"Corrected" means `get_alpha_beta_occupation(validate=False)` replaces the
spin by the parity-consistent value without telling anyone.

Consequences:

- `calc.energy` warns on unrolled non-convergence; `calc.forces` (route D)
  returns the derivative of the unconverged energy silently.
- On the unrolled route a post-solve failure is reported as "SCF did not
  converge", because `_solve_scf_with_meta` folds it into `converged`.
- `Result.converged` cannot tell non-convergence from an invalid solution.

## 3. Design

**The solver computes failure status; the caller decides what to do with it.**

### 3.1 What raises immediately

Everything decidable from Python structure or configuration keeps raising at
the call: `maxiter == 0` with implicit differentiation, unknown guess or
mixer names, shape mismatches, field-label conflicts, missing integral
levels.

Two tensor-valued checks also keep raising where they are today:

- **Implicit primal validity.** `solve_primal_fixed_point` keeps its check
  of the primal solve: Fermi failures raise first, then non-convergence
  raises `SCFConvergenceError`. This runs before `attach_potential_root`
  builds the implicit backward, which is only valid at a valid fixed point.
  (The loop's `converged` already requires Fermi success, so dropping only
  the Fermi part would turn Fermi failures into convergence errors.)
- **Guess charge conservation.** `spread_charges_atomic_to_orbital` raises
  when spreading changes the total charge. That signals a broken
  `IndexHelper`, an internal invariant, not a failed calculation; the check
  is now always on (`validate=True` on every route).

Under `torch.compile` both are skipped, as today. Everything else that
depends on tensor values becomes status.

### 3.2 Status representation

One `int64` tensor per molecule (shape `()` for a 1D System, `(B,)` after
`Result.pack`), a non-differentiable `child(keep_dtype=True)` leaf. Its
meaning is static, in `scf/status.py`:

```python
class SCFStatus(IntFlag):
    OK = 0
    NOT_CONVERGED = 1 << 0         # outer SCF did not establish convergence
    INVALID_TEMPERATURE = 1 << 1   # Fermi: negative electronic temperature
    TOO_MANY_ELECTRONS = 1 << 2    # Fermi: more electrons than orbitals
    FERMI_NOT_CONVERGED = 1 << 3   # Fermi: Fermi-level search failed
    FERMI_ELECTRON_COUNT = 1 << 4  # Fermi: electron count drifted
    ELECTRON_COUNT = 1 << 5        # post-solve: Tr(PS) != nel
    NON_FINITE = 1 << 6            # NaN/Inf in an iterate or the result
    SPIN_MISMATCH = 1 << 7         # explicit spin does not fit nel
```

`NOT_CONVERGED` is `~converged` of the solver loop, which is also false
after a terminal failure and for `maxiter == 0`; it coexists with the more
specific bits, and the checker reports the more specific one.

Sources, all existing tensors:

- `NOT_CONVERGED`: `converged` of the solver loop (the polished `converged`
  of `solve_primal_fixed_point` on the implicit route).
- Fermi bits: the existing priority code, `first_fermi_failure` from the
  trajectory or else `fermi_failure_code` of the final step, mapped to its
  bit. At most one Fermi bit is set.
- `NON_FINITE`: `terminal_failed` unless `first_fermi_failure` is one of the
  two terminal Fermi codes (`INVALID_TEMPERATURE`, `TOO_MANY_ELECTRONS`).
  A lane terminates on a non-finite candidate or on a terminal Fermi code.
  The terminal codes depend only on the input (temperature, electron count
  versus orbitals), so they appear in the first evaluation if at all; when
  the recorded first failure is a recoverable code, a later termination was
  non-finite. Or: the finiteness term of `post_solve_valid`.
- `ELECTRON_COUNT`: the electron-count term of `post_solve_valid`.
- `SPIN_MISMATCH`: computed in the SCF from the requested spin with the
  existing `spin_electron_violations(nel, uhf)` (`too_many |
  parity_mismatch`, the rule of `_check_spin`). Only an explicit spin can
  mismatch; `spin=None` selects the spin. `get_alpha_beta_occupation` and
  its `validate=` contract stay unchanged for direct callers; the SCF calls
  it with `validate=False`.

The trajectory/final distinction of the deleted B5.6 `SCFStatus` is dropped:
no diagnostic needs it.

`SCFResult.status` is always set. `Result.status` is `None` when the SCF is
excluded (`exclude` contains `"scf"` or `"all"`), since no SCF ran.

### 3.3 The checker

```python
def check_scf_status(
    status: Tensor | None,
    config: ConfigSCF,
    *,
    iterations: Tensor,
    residual: Tensor | None,
) -> None:
    """Raise or warn for ``status``; skipped without a host read."""
```

In `scf/status.py`, with no dependency on calculator types; route C has no
result object, only the primal solver outputs. `status=None` (SCF excluded)
returns immediately.

It reads the status once through `_host_view`/`disable_functorch`, the
mechanism the implicit route and `_check_spin` already use inside
`grad`/`jacrev`/`vmap`. The read only decides whether to raise or warn; no
value read on the host feeds back into the computation. Iterations and
residual are read only on failure, for the message. Policy, by priority over
the OR of all molecules, so an input error is never hidden by another
molecule's non-convergence:

1. `INVALID_TEMPERATURE`, `TOO_MANY_ELECTRONS`, `SPIN_MISMATCH`:
   `ValueError`.
2. `FERMI_NOT_CONVERGED`, `FERMI_ELECTRON_COUNT`, `ELECTRON_COUNT`,
   `NON_FINITE`: `RuntimeError`.
3. `NOT_CONVERGED`: `SCFConvergenceWarning`, or `SCFConvergenceError` with
   `force_convergence`; nothing for `maxiter == 0` (one-shot mode).

The message names the molecule index, the iteration count, the mixer and
the residual. The damping value leaves the message, so
`_solve_scf_with_meta` merges into `solve_scf_problem`; no test matches the
damping text.

`_check_codes` and the `eager=` branches disappear; `_check_mask` remains
only for the implicit primal check (§3.1).

### 3.4 Who checks

| Caller | Checks? |
|---|---|
| `System.singlepoint` | No: returns the `Result` with its status |
| `Calculator.singlepoint` / `energy` | Yes: once on the packed `Result` |
| `_energy_core` (route D) | Yes: it drops the `Result` |
| `_solve_step_from_geom` (route C) | Yes: it drops the status |

`Calculator.singlepoint` checks after `runner.run(..., pack=Result.pack)`
and before writing integral files and counting the calculation. The whole
batch is evaluated before a failure is reported, which allows the
batch-wide priority.

Route C and D check where the status is dropped, inside the transforms,
like the implicit route does today. No `(value, status)` returns through
`has_aux` are needed.

Under `torch.compile` the checks are skipped. `System.singlepoint` still
returns the status; the property functions (`system_energy`,
`system_forces`, ...) return no status, so a compiled property function
reports no SCF failure. This is a documented limitation.

### 3.5 Behaviour changes

Compared with the table in §2:

- `calc.forces` and the other property functions on route D, unrolled:
  non-convergence now warns (or raises with `force_convergence`), Fermi and
  post-solve failures now raise.
- Route C/D: an inconsistent explicit spin now raises instead of being
  corrected.
- Routes B/C/D: the guess charge check, skipped today, now runs.
- `Calculator`, unrolled: a post-solve failure raises `RuntimeError` with its
  own message, not a non-convergence warning.
- `Calculator`, batched: failures are reported after the whole batch, with
  the most severe failure first.
- `System.singlepoint`, implicit: failures of the final evaluation (Fermi,
  electron count, non-finite) are reported in `Result.status` instead of
  raised; primal non-convergence and primal Fermi failures still raise.
- `System.singlepoint` with an inconsistent spin: today corrected without
  notice; now corrected and reported as `SPIN_MISMATCH`.
- `Result.converged` (after package 2): `status == 0`, so it is also false
  for an inconsistent spin, which today leaves it true on route B.

The pinned E6a contract
(`test_system_fixed_trip_and_calculator_eager_force_policy`: `System`
reports, `Calculator` raises under `force_convergence`) is kept.

## 4. Decisions

1. **Implicit primal validity stays a hard error everywhere**, independent
   of `force_convergence` (§3.1).
2. **`status` replaces the `converged` field** of `SCFResult` and `Result`;
   `converged` becomes the property `status == 0`. This changes the pytree
   layout fixed in C8a and touches `Result.pack` and `Result.snapshot`.
3. **`System.singlepoint` reports, it does not check** (E6a contract).

## 5. Migration

Two packages, each reviewed separately.

**Package 1: status propagation; outputs and failure policy unchanged.**

- `scf/status.py`: `SCFStatus`.
- `scf/solver.py`, `scf/iterator.py`: build the status from the sources in
  §3.2; split `post_solve_valid` into its electron-count and finiteness
  terms.
- `scf/data.py`, `calculators/result.py`, `calculators/singlepoint.py`:
  `status` leaf next to the existing `converged` field (redundant only
  until package 2), `pack`, `snapshot`, `None` for the excluded SCF.
- Tests: each status bit is set, including an earlier Fermi failure followed
  by a non-finite termination; `Result.pack` and pytree round-trip keep the
  bitmask; SCF-excluded `Result.status is None`; energies, forces and
  Hessians unchanged.

**Package 2: one checker, `eager` removed; intentional behaviour changes.**

- `scf/status.py`: `check_scf_status`.
- `scf/iterator.py`: remove `eager` and `_check_codes`; keep the implicit
  primal check; guess validation always on; merge `_solve_scf_with_meta`.
- `scf/data.py`, `calculators/result.py`: drop the `converged` field, add
  the `converged` property.
- `calculators/singlepoint.py`, `calculators/model.py`,
  `calculators/properties/functional.py`, `calculators/types/energy.py`:
  remove `eager`; check in `Calculator.singlepoint`, `_energy_core` and
  `_solve_step_from_geom`.
- Tests to update: `eager=` in `test/test_scf/test_root_derivatives.py`,
  `test_eager_compatibility.py`, `test_slice3_vpt2_and_vmap.py`,
  `test_scf_index_closure.py`, `test_implicit_root.py`;
  `SCFConvergenceError`/`SCFConvergenceWarning` in 9 files, among them
  `test/test_scf/test_warnings_errors.py`,
  `test/test_calculator/test_singlepoint_core.py`,
  `test/test_calculator/test_e6a0_system_vmap.py` (also
  `test_system_functional_fixed_trip_constructs_one_transform_guess`, which
  pins `validate=False` for the guess),
  `test/test_calculator/test_fixed_ptilde_wigner.py`. The direct utility
  tests in `test/test_wavefunction/test_filling.py` and
  `test/test_scf/test_guess.py` keep their contracts.
- New tests: `System.singlepoint` reports and `Calculator` raises for the same
  failure; route D `forces` with unrolled `maxiter=1` warns; implicit primal
  Fermi failure raises before the root is attached; a batch with one
  non-converged and one invalid-input molecule raises the `ValueError`;
  `vmap` over `System.singlepoint` with one failing lane returns the other
  lanes; `maxiter=0` sets `NOT_CONVERGED` without a warning;
  `torch.compile(system.singlepoint)` returns the status.

Plan: B5.6 in `07-current-state-and-execution-plan.md` is marked superseded
by this proposal.

Package workflow per AGENTS.md: focused `test/test_scf`,
`test/test_calculator`, `test/test_properties` and `test/test_wavefunction`
runs across all five environments (SCF is a low-level change), broad
primary suite, independent Luna/high review.
