# Architecture

The package holds two generations of tools that share one network class.

## The released model

```text
realistic.simulate_tile ──► write_dataset ──► AdvancedTileDataset ──► train ──► export_hf_release
   (calibrate)                                                                       │
                                                                                     ▼
wrapped phase, amplitude ──► input_coherence, normalize_amplitude ──► predict_k ◄── from_pretrained
                                                                         │
                                              ┌──────────────────────────┼─────────────────┐
                                              ▼                          ▼                 ▼
                                           hybrid_k                 trust_level      closure_correct
```

| Module | Does |
|---|---|
| [`realistic`](../api/released/realistic.md) | Simulator, calibration, inputs, metrics, real windows, closure errors, hybrid |
| [`training.realistic_advanced`](../api/released/realistic_advanced.md) | Training, prediction, joining of tiles, trust, evaluation, release |
| [`models.ambiguity_net`](../api/models/ambiguity_net.md) | The network |
| [`stack_correction`](../api/stacks/stack_correction.md) | Simulated stacks and closure correction |
| [`alignment`](../api/stacks/alignment.md) | Tests that the products of a stack share one grid |
| [`local_stack`](../api/stacks/local_stack.md) | Windows from a stack made with pygeofetch |
| [`sites`](../api/stacks/sites.md) | Test sites through HyP3 |

On this site `ri` stands for `pyunwrap.realistic`, and `ra` for `pyunwrap.training.realistic_advanced`.

## The first generation

| Module | Does |
|---|---|
| [`synthetic.generator`](../api/data/generator.md) | Named deformation models and single phase components |
| [`data`](../api/data/index.md) | Tiles, data sets and deformation added to real data |
| [`training.trainer`](../api/training/trainer.md), [`training.curriculum`](../api/training/curriculum.md) | The trainer behind `pyunwrap-train` |
| [`inference`](../api/inference/index.md) | `PhaseUnwrapper` and `HybridUnwrapper` for GeoTIFF files |
| [`analytics`, `visualization`](../api/analytics/index.md) | Statistics, explanations, charts, maps and reports |
| [`utils`](../api/utils/index.md) | SNAPHU and export to ONNX |

These tools still work on their own. The results on this site do not come from them, unless a page says so.

## Rules the code keeps

1. **The network predicts cycles, never the phase.** The phase is always rebuilt from the measurement.
2. **Phase is never averaged across tiles.** Only whole cycles are joined.
3. **Training and use measure coherence with the same function.**
4. **An error in an optional part, such as a report, does not stop an unwrapping.**

## With pygeofetch

pygeofetch depends on pyunwrap for the definition of the network and contains its own code for inference. pyunwrap uses pygeofetch
only if you call `ri.snaphu_unwrap` or the evaluation functions that need it. See
[Use it from pygeofetch](../guides/pygeofetch.md).
