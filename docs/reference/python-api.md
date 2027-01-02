# Python API guide

The calls you need most, in the order you usually need them. The [API reference](../api/index.md) lists everything.

```python
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra
from pyunwrap import stack_correction as sc
```

## Unwrap

| Call | Returns | Guide |
|---|---|---|
| `ra.from_pretrained(name)` | The network and its settings | [The released model](../guides/released-model.md) |
| `ri.input_coherence(psi, 5, 20, valid)` | Measured coherence | [Prepare](../guides/released-model.md#prepare-an-interferogram) |
| `ri.normalize_amplitude(amplitude)` | Amplitude from 0 to 1 | [Prepare](../guides/released-model.md#prepare-an-interferogram) |
| `ra.predict_k(model, x, device, tta=True, return_votes=True)` | Cycles, error probability, votes | [Predict](../guides/released-model.md#predict) |
| `ra.trust_level(p_err, votes, flags)` | 2, 1 or 0 per pixel | [Trust levels](../guides/trust-levels.md) |
| `unwrap_with_snaphu(psi, coherence, nlooks=20)` | SNAPHU's phase and areas | [Combine with SNAPHU](../guides/hybrid.md) |
| `ri.hybrid_k(k_net, k_snaphu, coherence, 0.15)` | Cycles of the hybrid | [Combine with SNAPHU](../guides/hybrid.md) |

`unwrap_with_snaphu` is in `pyunwrap.utils.snaphu_integration`.

## Stacks

| Call | Returns |
|---|---|
| `ri.triplets_of(pairs)` | Triplets as positions in the list of pairs |
| `sc.closure_fail_pct(k, psi, triplets)` | Percent of blocks that fail closure |
| `ra.closure_flags(k, psi, pairs)` | Failures per pixel, and triplets per pair |
| `ra.trust_maps(model, window, device)` | Cycles, checks and trust levels of a whole window |
| `sc.closure_correct(k, psi, pairs)` | Corrected cycles and a list of changes |
| `local_stack.build_local_windows(products, folder)` | Windows cut from your own stack |

## Simulate and score

| Call | Returns |
|---|---|
| `ri.SimConfig(...)` | Settings of the simulator |
| `ri.simulate_tile(settings, seed)` | One tile with its exact phase |
| `sc.simulate_stack(settings, seed)` | A stack whose true phases add up |
| `ri.true_k(true_unwrapped, wrapped)` | Exact cycles |
| `ri.mode_offset(difference)` | The one constant between two sets of cycles |
| `ri.tile_metrics(k, k_true, masks)` | Correct pixels by type of ground |

## Train

| Call | Returns |
|---|---|
| `ri.calibrate(samples, settings)` | Settings that match your data |
| `ri.write_dataset(path, settings, seeds)` | A file of tiles |
| `ra.train(model, train, val, settings, folder, device)` | The history. The best network is in the folder |
| `ra.choose_hybrid(k, p, k_snaphu, areas, tiles)` | The best hybrid rule |
| `ra.export_hf_release(run, folder)` | A folder that `from_pretrained` can load |

## Shapes and units

| Item | Convention |
|---|---|
| Phase | Radians |
| Cycles `k` | Whole numbers, stored as floating point |
| Coherence, probabilities, votes | 0 to 1 |
| Input `x` | `(pairs, 3, rows, columns)`, `float32` |
| Results of `predict_k` | `(pairs, rows, columns)` |
| No data | NaN in the phase. 0 in all three layers of `x` |
