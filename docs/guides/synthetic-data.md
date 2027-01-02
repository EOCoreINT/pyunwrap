# Deformation models

The first simulator of the package offers named deformation models and single phase components. It is useful for teaching and for
testing a method on a known source. To train for real Sentinel-1 data, use [the calibrated simulator](simulator.md).

## Make a sample

```{code-block} python
:class: gf-in

from pyunwrap.synthetic.generator import InSARSyntheticGenerator

generator = InSARSyntheticGenerator(size=128, pixel_spacing_m=40.0, seed=0)
kinds = ["gaussian_bowl", "mogi", "okada"]
samples = {kind: generator.generate_sample(kind, base_coherence=0.8) for kind in kinds}
for kind, sample in samples.items():
    print("%-14s cycles from %d to %d" % (kind, sample.ambiguity.min(), sample.ambiguity.max()))
print("parts of the phase:", ", ".join(sample.components))
```

```{code-block} text
:class: gf-print

gaussian_bowl  cycles from -7 to 0
mogi           cycles from -1 to 2
okada          cycles from -26 to 25
parts of the phase: deformation, topography, atmosphere, orbital_ramp, decorrelation_noise, clean_phase
```

```{code-block} python
:class: gf-in

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
for ax, (kind, sample) in zip(axes, samples.items()):
    image = ax.imshow(sample.wrapped_phase, cmap="twilight", interpolation="nearest")
    ax.set_title(kind)
    ax.axis("off")
fig.colorbar(image, ax=axes, shrink=0.85, label="Wrapped phase (rad)")
```

```{image} /_static/img/examples/synthetic-data-2.webp
:alt: Wrapped phase of a subsidence bowl, a volcanic source and a fault
:class: gf-out
```

Here `unwrapped_phase` includes the noise, so that `wrapped_phase + 2π · ambiguity` gives it back exactly.

| Model | Represents |
|---|---|
| `gaussian_bowl` | Subsidence or uplift from mining or groundwater |
| `mogi` | A volcanic source that swells or shrinks (Mogi, 1958) |
| `okada` | Slip on a rectangular fault (Okada, 1985), in a simplified form |

:::{warning}
`okada_dislocation` is a simplified version of the Okada solution. Use it for shapes that look right, not to estimate the slip of a
real fault.
:::

## Single components

Each part can be made alone: `mogi_point_source`, `okada_dislocation`, `gaussian_bowl_deformation`, `topographic_phase`,
`kolmogorov_atmospheric_noise`, `orbital_ramp`, `simulate_coherence_map` and `decorrelation_phase_noise`. The
[API page](../api/data/generator.md) gives their arguments and units.

## Add deformation to real data

`real_injection` adds a known deformation to a real wrapped stack, so the speckle and the noise stay real.

```{code-block} python
:class: gf-in

from pyunwrap.data.real_injection import (
    RealSyntheticInjectionConfig, build_injected_scene, build_tiny_fixture_stack)

stack = build_tiny_fixture_stack(size=64, seed=0)        # a small simulated stand-in for real data
config = RealSyntheticInjectionConfig(seed=1)
scene, info = build_injected_scene(stack, config, time_index=0, injection_kind="mogi")
print(sorted(scene))
```

```{code-block} text
:class: gf-print

['amplitude', 'coherence', 'regime_mask', 'true_ambiguity', 'true_unwrapped', 'wrapped_phase']
```

For your own data, load three files with `load_real_stack`, then `build_real_injection_datasets` writes training, validation and
test files. It splits the scene into blocks, so neighbouring pixels never fall on both sides of the split.

:::{important}
The true cycles of the real background are not known. Unless you give `background_unwrapped`, the background is taken as it is,
without cycles. Only the added deformation has an exact label.
:::
