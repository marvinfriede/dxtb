# Agent execution policy

These settings apply to all remaining restructuring packages unless explicitly overridden by the user.

## Models

### Main implementation agent

Use:

```text
model: Luna
reasoning effort: low
```

The implementation agent owns repository inspection, implementation, focused debugging, test execution, fixing review findings, and package reports.

### Independent reviewer

After each major logical package, request a separate read-only reviewer using:

```text
model: Luna
reasoning effort: high
```

The reviewer must inspect the actual diff and relevant surrounding source, not just the implementation summary.

Review for architecture compliance, hidden mutable state or caching, autograd/transform risks, scope creep, missing tests, lost docstrings or comments (see "Documentation and readability"), and compatibility with later plan packages.

Do not poll a reviewer after every small edit.

A review is required after major logical packages including B4.5, B4.6/final B4 integration, B5, substantial B6 packages, E4 subpackages, Node migration packages, and E6.

Reviewer findings are:

```text
BLOCKER
MAJOR
MINOR
NO FINDING
```

BLOCKER and MAJOR findings must be resolved before proceeding unless explicitly assigned to a later package by the architecture owner.

If the runtime does not expose the actual selected model, report:

```text
Requested reviewer: Luna / high
Actual model identity: not exposed by runtime
```

Do not claim a model identity that cannot be verified.

## Pytest execution policy

Set:

```bash
export OMP_NUM_THREADS=1
```

The machine is shared with production calculations (ORCA, ridft) and is usually heavily loaded. Before each parallel run, check the load and size the worker count to the free cores:

```bash
uptime          # load average
nproc --all     # logical cores (128)
```

Use `-n N --dist worksteal` with N at most the free cores (cores minus load), typically 8 to 16. `-n logical` and `-n auto` would start 128 workers on top of the existing load.

This applies to focused package tests, affected subsystem tests, component baselines, reference baselines, broad CPU suites, and compatibility-matrix pytest runs.

Examples (with N chosen as above):

```bash
python -m pytest -vv \
  -n 8 --dist worksteal \
  test/test_integrals
```

```bash
python -m pytest -vv \
  -n 8 --dist worksteal \
  test/test_baseline/test_components.py
```

```bash
python -m pytest -vv \
  -n 16 --dist worksteal \
  -m "not large and not slow" \
  --random-order-bucket=global \
  test
```

Serial pytest is a diagnostic step for native crashes, xdist-specific failures, or failures that require isolation. It does not replace the parallel validation, which must run again before declaring a package complete.

If that parallel validation still crashes, report it as unresolved.

## CPU-only policy

Current restructuring work is CPU-only.

Do not run CUDA tests, GPU benchmarks, GPU performance investigations, or GPU-specific implementation work.

The T0.8 GPU baseline remains deferred until explicitly requested.

## Test environments

Use only:

```text
/tmp1/friede/dxtb-agentic/envs/py3.10-torch2.7.0
/tmp1/friede/dxtb-agentic/envs/py3.11-torch2.8.0
/tmp1/friede/dxtb-agentic/envs/py3.12-torch2.11.0
/tmp1/friede/dxtb-agentic/envs/py3.12-torch2.13.0
/tmp1/friede/dxtb-agentic/envs/py3.14-torch2.14.1
```

(`/tmp1/friede/dxtb-agentic/envs/py3.10-torch2.6.0` is a retired pre-U1–U4 environment with `torch 2.6.0+cpu`, `tad-mctc 0.9.1`, and `tad-multicharge 0.7.0`; `setup.cfg` requires `torch>=2.7.0,<3`, `tad-mctc==0.11.3`, and `tad-multicharge==0.8.0`.)

Never use the user's interactive Python, Conda, or shell environment.

Use explicit interpreter paths.

Primary environment:

```text
/tmp1/friede/dxtb-agentic/envs/py3.14-torch2.14.1
```

Run broad validation there.

For low-level PyTorch/core changes, run the affected focused suite across all five environments.

### tad-mctc: latest main, editable install

During development, dxtb (including the vendored `tad_dftd`) needs the latest `tad-mctc` main, not the release pinned in `setup.cfg`.
For example, `tad_dftd` imports `tad_mctc.neighbor.triangles`, which no release contains yet.
Install the local `tad-mctc` checkout editable in each test environment, so changes needed in `tad-mctc` can be made and tested together with dxtb:

```bash
<env>/bin/python -m pip install -e <path-to-tad-mctc-checkout>
```

The `tad-mctc==0.11.3` pin is outdated until the next `tad-mctc` release.

## Package workflow

For each major package:

```text
inspect current code and plan
→ implement with Luna / low
→ focused parallel pytest
→ affected subsystem parallel pytest
→ component/reference gates as applicable
→ broad primary CPU suite
→ inspect final diff
→ independent Luna / high review
→ fix BLOCKER/MAJOR findings
→ rerun affected parallel tests
→ package report
→ stop before next package
```

Do not automatically continue through multiple major packages unless explicitly instructed.

## Repository and plan authority

The authoritative implementation plan is:

```text
docs/plan/07-current-state-and-execution-plan.md
```

It supersedes older package status/order where they conflict.

Before each package:

1. read the relevant section of `docs/plan/07-current-state-and-execution-plan.md`;
2. inspect the current source rather than relying on historical line references;
3. inspect `git status`, local HEAD, and the remote branch;
4. ensure work is not based on stale assumptions.

Current restructuring branch:

```text
refactor
```

Do not assume the SHA recorded here remains current. Refresh the branch head at the start of each new task.

## Documentation and readability

The docstrings and comments on `main` are the authors' explanation of the physics and the code. A refactor carries them into the new code.

When moving, merging, or rewriting a function:

- Port its docstrings and comments from `git show main:<path>`, adapted to the new signature.
- Give public functions, classes, and Node fields numpydoc docstrings: a summary, `Parameters`/`Returns` with tensor shapes (`shape: (..., nat, 3)`), and one docstring per Node field.
- Keep each physics comment next to the formula it explains ("Lennard-Jones like potential", "cosine of angle via rule of cosines").
- Write comments about what the code does now. Refactor history (the former loop, the legacy route, package IDs) belongs in the commit message.
- Drop a comment only together with the mechanism it describes.

Keep the structure readable:

- Write kernels batch-agnostic (index trailing dimensions: `...`, `unsqueeze(-1)`, `argmin(-1)`), so one path serves single structures, padded batches, and `vmap`.
- Keep a Setup Node to the data its kernel needs; derive cheap quantities such as pair masks inside the kernel.
- Name a helper for each distinct concept (`_nearest_neighbor`) and let tests call it rather than copy its logic.

A package is complete when `git diff main -- <files>` shows every removed docstring or comment either ported or gone with its mechanism.

Reference example: `src/dxtb/_src/components/classicals/halogen/hal.py`.

## General constraints

Do not:

- weaken tolerances to make refactors pass;
- regenerate golden references without an approved physics change;
- add hidden caches;
- detach differentiable inputs or parameters;
- introduce Python scalar conversions in transform-critical paths;
- introduce new custom autograd Functions without full transform justification;
- mix unrelated later packages into the current package;
- claim tests passed when they were not run;
- claim a reviewer model identity that runtime metadata does not expose.

## Agent skills

### Issue tracker

Issues live as local markdown files under `.scratch/<feature-slug>/` (gitignored, not committed). See `.agent-docs/issue-tracker.md`.

### Triage labels

The five default triage roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`), recorded on a `Status:` line in each issue file. See `.agent-docs/triage-labels.md`.

### Domain docs

Single-context: `.agent-docs/GLOSSARY.md` plus `.agent-docs/adr/`. See `.agent-docs/domain.md`.
