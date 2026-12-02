# TODO / Future Ideas

## Composition-Grouped Lane Batching (`vmap` over chemically identical sub-batches)

### Idea

When evaluating heterogeneous right-padded batches (`batch_mode=1`, e.g., `[H2O, CH4, H2O, NH3, CH4]`), partition the batch by unique unpadded 1D atomic-number composition into homogeneous sub-batches ("lanes"):

- Build one 1D `System` per unique composition instead of one per batch entry.
- Evaluate multi-member composition groups in parallel using `torch.func.vmap` over that group's shared `System`.
- Fall back to per-molecule evaluation for singleton groups and for systems that use non-`vmap`-compatible backends or components (e.g., `libcint`, excluded SCF, or custom components declaring `vmap_compatible = False`).
- Scatter and right-pad the group outputs back into the original batch source order.

### Why Deferred

The current `refactor` branch already introduces large architectural changes across `Model` / `System` / `Calculator`, integrals, and SCF. Keeping `Calculator` limited to two clean `BatchRunner` implementations—`SingleSystem` (1D, directly composable with external `torch.func.vmap` for CREST conformers) and `PaddedBatch` (a thin per-structure compatibility adapter for 2D right-padded batches)—keeps the codebase clean, readable, and easy to maintain while providing a direct plug-in seam (`GroupedBatch`) if lane batching is added later.

### Key Considerations When Revisiting

- **Zero-copy fast path for homogeneous batches**: Dispatch single-composition unpadded batches directly to `vmap` without gather/scatter index copies or result repadding.
- **`O(1)` host–device transfers**: Partition compositions with a single bulk transfer (avoiding per-lane `.item()` / `.tolist()` loops) and keep precomputed gather/scatter index tensors on device across repeated calls.
- **Source order and lane-local autograd gradients**: Scatter outputs deterministically back into original source order while ensuring reverse- and forward-mode gradients (with respect to both positions and `Model` parameters) stay strictly isolated per source molecule.
- **Right-padded atom/AO/MO shapes**: Reassemble heterogeneous scalar, atom-resolved, AO/MO, and multipole outputs cleanly (`pack_results` / `pad_atom_axes`) without leaking padding zeros into energies or derivatives.
- **Transparent non-`vmap` fallback**: Keep fallback for `libcint`, custom components with `vmap_compatible = False`, excluded SCF, and singleton groups seamless and numerically consistent with `vmap` evaluation.

## Native Size-Bucketed Padded 2D Batching (for heterogeneous GPU MLIP training)

### Idea

If GPU training on heterogeneous molecular datasets (e.g., QM9, SPICE, ANI-1x—where nearly every molecule in a mini-batch has a unique formula, so composition-grouped lane `vmap` degrades to group size 1) hits the sequential-loop bottleneck of the `batch_mode=1` compatibility adapter, reintroduce native padded 2D execution `(B, max_nao, max_nao)` so a single batched `torch.linalg.eigh` saturates the GPU (ideally paired with size-bucketed mini-batches so `max_nao ≈ mean_nao`).

### Key Considerations When Revisiting

- **PyTorch integrals (`integral/driver/pytorch/`)**: Support padded shell/pair blocks cleanly without excessive memory blowup across heterogeneous atom counts.
- **Eigensolver, SCF mixers, and implicit AD / CPSCF (`scf/`, `properties/response.py`)**: Mask artificial degenerate padded eigenvalues out of $1 / (\varepsilon_i - \varepsilon_a)$ denominators in Daleckii-Krein / CPSCF, mask padded entries out of Anderson/CDIIS residuals and Gram matrices, and freeze converged molecules cleanly inside mixed batches.
- **Benchmark first**: Only take on the masking complexity if real GPU training profiles show the `batch_mode=1` compatibility loop is the actual bottleneck.
