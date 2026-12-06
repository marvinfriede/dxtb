# Restructuring plan

Planning documents for the dxtb restructuring (Track 0 item T0.1, step 4).
They live outside the Sphinx sources on purpose: they describe work, not the
API.

| File | Content |
| --- | --- |
| `00-overview.md` | Goals, principles, track map, dependencies, releases |
| `01-T0-baseline.md` | Track 0: baseline before any refactor |
| `02-TB-evaluation-api.md` | Track B: model/system/result, results instead of caches, fields as inputs |
| `03-TC-node-migration.md` | Track C: `Node` containers, retiring `TensorLike` |
| `04-TE-differentiable-core.md` | Track E: higher-order and forward-mode derivatives, `vmap` batching |
| `05-TF-machine-learning.md` | Track F: parameter training, ML terms |
| `06-TD-performance.md` | Track D: compiling and performance |
| `B1-decision-note.md` | Decision note B1 (agreed): model/system/result, results, property functions, batching |
| `E0-decision-note.md` | Decision note E0 (agreed): canonical SCF map, spectral derivative contract, and E3/E4/E6 boundaries |
| `E1.3-L2-official-d3.md` | Official tad-dftd3 0.7.0 integration, local mctc compatibility and s9 derivative acceptance |
| `T0-baseline-report.md` | Track 0 deliverable (T0.11): the recorded baseline |
| `07-current-state-and-execution-plan.md` | Reconciles the original plan with the implementation on `refactor` (formerly `claude/tender-dijkstra-cda42s`); corrected status, dependencies and ordered execution plan |
| `08-scf-redesign-overview.md` | Completed S0–S13 SCF architecture and final design invariants |
| `30-scf-s13-defaults-api-closure.md` | Final S13 benchmark-selected defaults, public strategy API, and redesign closure |
| `31-scf-s13.1-public-boundary-hardening.md` | S13.1 parser-authority and single/batch implicit-response consistency gate |
| `09-scf-s0-audit.md` | S0 baseline classification, functional/legacy architecture inventory, and the synchronization gate before S1 |
| `10-scf-s0.1-matrix-fermi-hardening.md` | S0.1 adaptive matrix-Fermi scaling for large spectra, transform checks, and updated S1 gate |
| `11-scf-s0.1b-reconciliation.md` | Records published-kernel reconciliation, finite scaling envelope, bad-lane isolation, public failure behavior, transform checks, and performance cost |
| `12-scf-s1-core-contracts.md` | S1 core physical-problem/state, method, single-stage strategy, controller reuse, and linear-route migration |
| `13-scf-s1.1-zero-budget-status.md` | Restores the fixed-trip `maxiter=0` final-only status contract while preserving eager compatibility behavior |
| `14-scf-s2a-certification-characterization.md` | Adds diagnostic physical certification metrics and records tolerance, representation, finite-temperature, and transform characterization before S2b integration |
| `15-scf-s2a.1-certification-evidence-correction.md` | Corrects model provenance in S2a characterization, compares raw and orthogonalized stationarity, and records the evidence needed to choose S2b gates |
| `16-scf-s2a.2-certification-policy.md` | Freezes the lazy-loader audit, size-aware stationarity scalar, electron-count rule, internal profiles, and S2b controller design |
| `17-scf-s2b-authoritative-certification.md` | Makes physical certification authoritative for functional SCF, separates root validity from trajectory/finalization status, and records eager/fixed-trip integration and cost |
| `18-scf-s2b.1-certification-hardening.md` | Restores full-diagnostic finite semantics, requires certification at implicit attachment, requires exact `root_x` at finalization, and makes profile tolerance inheritance explicit |
| `19-scf-s3-linear-anderson-method-migration.md` | Migrates Anderson to `SCFMethod` and routes Linear/Anderson through the same one-stage strategy and controller |
| `20-scf-s4-native-broyden.md` | Adds native limited-memory Broyden first-method updates, routes supported representations through the shared controller, and records rank/physical-case evidence |
| `21-scf-s4-review-gate.md` | Records independent S4 equation/safeguard review, expanded rank and Fock evidence, the short-trajectory parity classification, and Python 3.10 dependency status |
| `22-scf-s5-native-cdiis.md` | Adds internal Fock-space commutator CDIIS with orthogonalized stationarity errors, bounded Pulay history, dtype-aware conditioning safeguards, and standalone characterization |
| `23-scf-s6-strategy-switching.md` | Adds eager multi-stage strategy control, compact-to-Fock observation conversion, Broyden/Anderson to CDIIS characterization, and fixed-trip inactive-lane sanitation |
| `24-scf-s7-legacy-xitorch-retirement.md` | Makes functional iterative SCF authoritative, migrates GFN0's retained generalized eigensolve, fixes switched implicit representation ownership, and removes the vendored xitorch and retired SCF engines |
| `25-scf-s8-fixed-occupation-soscf.md` | Adds eager Fock-space SOSCF for fixed occupations using xTB orbital gradients, matrix-free physical Hessian-vector products, safeguarded inner Newton steps, and density-consistent Fock seeds |
| `26-scf-s9-finite-temperature-second-order.md` | Records why orbital-only SOSCF misses thermal occupation response and the evidence-based decision to retain first-order SCF for active smearing |
| `27-scf-s10-energy-diis-startup.md` | Tests xTB density-energy/Fock consistency, audits conventional EDIIS and ADIIS models, benchmarks exact-energy density interpolation, and rejects production adoption because optimizer cost outweighs startup gains |
| `28-scf-s11-differentiation-hardening.md` | Decouples certified-root response coordinates from primal strategy history and validates first-, second-, and third-order implicit response |
| `29-scf-s12-transform-performance-hardening.md` | Records fixed-trip and vmap support boundaries, state isolation, compilation characterization, and performance evidence |
| `30-scf-s13-defaults-api-closure.md` | Freezes the benchmark-backed default candidate, public strategy/differentiation vocabulary, convergence profiles, and remaining support boundaries |
| `scf-failure-status.md` | Proposal: one SCF failure status bitmask and one raise/warn policy in place of the `eager` flag |
| `grouped-vmap-batching.md` | Historical grouped-vmap batching (lanes sharing one System were vmapped); replaced by the per-System loops of the `SingleSystem`/`PaddedBatch` runners (`dxtb._src.calculators.batch`) |

The SCF redesign is complete through S13. The final integrated gate and public
API closure are recorded in `30-scf-s13-defaults-api-closure.md`; later
enhancements listed there are outside this redesign.

The design review referenced by the plan is not in the repository.

## Current execution document

The track files were originally written against `46af7bc`. The baseline work
and subsequent upstream changes invalidated several starting assumptions.
`07-current-state-and-execution-plan.md` records the reviewed state of the
restructuring branch and supersedes package status/dependency information in
the older files where they differ.

In particular:

- B3 is partial rather than complete;
- tad-mctc's Node/ModuleNode infrastructure is already available;
- E5 (PyTorch multipole integrals) is complete;
- E2-core uses the newer PairPlan/pair-builder implementation; packed legacy
  cleanup is tracked separately as E2-legacy;
- T0.8 has a CPU baseline but still lacks the planned GPU baseline.

The code references in the plan point to commit `46af7bc`. `main` has moved
on since (#268 CCA orbital ordering, #269 Fermi smearing, #270 PyTorch
multipole integrals); the baseline report records the commit it was taken at and lists the
starting points that have changed (section 9a).

## Track 0 artefacts

| Path | Package | Content |
| --- | --- | --- |
| `constraints/baseline.txt` | T0.1 | Versions the baseline was recorded with |
| `.github/workflows/baseline.yaml` | T0.1 | CI job installing from the constraints (`slow`/`large` nightly) |
| `test/test_baseline/molecules.py`, `compute.py`, `refdata.py`, `generate*.py`, `reference/` | T0.2 | Reference data (dxtb and tblite) and comparison utility |
| `test/test_baseline/test_reference.py`, `tolerances.py` | T0.2 | Reproduction test and tolerances |
| `test/test_baseline/matrix.py`, `matrix_refs.py`, `test_derivatives.py`, `scans.py` | T0.3 | Derivative status matrix |
| `test/test_baseline/components.py`, `test_components.py` | T0.4 | Component-level derivative checks |
| `test/test_calculator/test_cache/test_stale.py` | T0.5 | Cache findings |
| `docs/source/04_help/known_issues.rst` | T0.6 | Known issues page |
| `test/test_baseline/transforms.py` | T0.7 | Transform status |
| `benchmarks/baseline/workloads.py` | T0.8 | Performance workloads W1-W5 |
| `test/test_baseline/params.py` | T0.9 | Parameter-gradient coverage |
| `test/conftest.py` (`LAYER_MARKERS`), `test/test_baseline/inventory.py` | T0.10 | Layer markers and inventory |
| `test/test_baseline/status/` | T0.3-T0.9 | Recorded status (`python -m test.test_baseline.status ...`) |
| `test/test_baseline/tables.py` | T0.11 | Tables of the report |

Regenerating (repository root, environment from the constraints file; tad-dftd3
and tad-dftd4 are installed with `pip install --no-deps` until they are
released for tad-mctc 0.9, see `dxtb/_src/mctc_shim.py`). Use one thread per
process (`OMP_NUM_THREADS=1`) when several run in parallel (`pytest -n`,
the parallel status runs): the default of four threads each oversubscribes four
cores and makes the runs about ten times slower.

```sh
python -m test.test_baseline.generate            # T0.2 dxtb references
python -m test.test_baseline.generate_tblite     # T0.2 tblite references (pip install tblite)
python -m test.test_baseline.matrix_refs         # T0.3 finite difference references
python -m test.test_baseline.status matrix       # T0.3 status (about 35 min, 4 jobs)
python -m test.test_baseline.status components   # T0.4 status
python -m test.test_baseline.scans               # T0.3 step size and convergence scans
python -m test.test_baseline.transforms          # T0.7
python -m test.test_baseline.params              # T0.9
python benchmarks/baseline/workloads.py W3 --nsys 12 --threads 1   # T0.8, one workload per call;
                                                                   # W2: --nconf 8, W3 GFN2: --nsys 10
python -m test.test_baseline.tables              # tables for the report
```

## Known test flake

The historical xitorch memory-leak cases were replaced by functional
implicit-SCF repeat-call checks in S7. See
[`24-scf-s7-legacy-xitorch-retirement.md`](24-scf-s7-legacy-xitorch-retirement.md)
for current results.
