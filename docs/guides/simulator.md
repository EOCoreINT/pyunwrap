# Simulate interferograms

`pyunwrap.realistic` makes Sentinel-1 tiles whose true phase is known exactly. Use it to test any unwrapping method, or to train a
network.

## One tile

```{code-block} python
:class: gf-in

import numpy as np
from pyunwrap import realistic as ri

settings = ri.SimConfig(goldstein_alpha=None, coherence_gain=0.6, p_fast=0.25)
tile, info = ri.simulate_tile(settings, seed=7)

print(sorted(tile))
print("%d days, %.1f cycles of motion" % (info["dt_days"], info["max_defo_cycles"]))
```

```{code-block} text
:class: gf-print

['amplitude', 'coherence', 'defo_phase', 'high', 'low_moving', 'low_stable', 'true_coherence', 'true_unwrapped', 'wrapped']
48 days, 3.0 cycles of motion
```

The same settings and seed always give the same tile.

| Layer | Meaning |
|---|---|
| `wrapped` | Wrapped phase with noise, radians |
| `true_unwrapped` | The exact phase without noise |
| `coherence` | Measured from the wrapped phase, as the network sees it |
| `true_coherence` | The coherence used to make the noise |
| `amplitude` | Amplitude, scaled to 0 to 1 |
| `defo_phase` | The part of the phase that is ground motion |
| `low_moving`, `low_stable`, `high` | Masks: noisy and moving, noisy and stable, coherent |

```{code-block} python
:class: gf-in

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
layers = [("Wrapped phase", tile["wrapped"], "twilight"), ("True coherence", tile["true_coherence"], "gray"),
          ("Motion only (rad)", tile["defo_phase"], "RdBu_r"), ("True cycles", ri.true_k(tile["true_unwrapped"], tile["wrapped"]), "viridis")]
for ax, (title, data, cmap) in zip(axes, layers):
    image = ax.imshow(data, cmap=cmap, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.8)
```

```{image} /_static/img/examples/simulator-2.webp
:alt: Wrapped phase, true coherence, motion and true cycles of a simulated tile
:class: gf-out
```

## Score a method

`tile_metrics` counts the correct cycles after removing one constant. Here it scores doing nothing at all, the baseline that every
method must beat:

```{code-block} python
:class: gf-in

k_true = ri.true_k(tile["true_unwrapped"], tile["wrapped"])
masks = {name: tile[name] for name in ("low_moving", "low_stable", "high")}
for name, (right, total) in ri.tile_metrics(np.zeros_like(k_true), k_true, masks).items():
    print("%-11s %5.1f %% of %d pixels" % (name, 100 * right / max(total, 1), total))
```

```{code-block} text
:class: gf-print

all          87.9 % of 65536 pixels
low_moving   35.3 % of 5639 pixels
low_stable   94.5 % of 28955 pixels
high        100.0 % of 4 pixels
```

## Settings

| Setting | Default | Released model | Meaning |
|---|---|---|---|
| `size` | 256 | 256 | Pixels per side |
| `pixel_m` | 40 | 40 | Pixel size, metres |
| `looks` | 20 | 20 | Independent looks |
| `goldstein_alpha` | 0.5 | `None` | Strength of the Goldstein filter, `None` for no filter |
| `coherence_gain` | 1.0 | 0.6 | Scale of the coherence, from the calibration |
| `p_fast` | 0.1 | 0.25 | Chance of fast moving ground |
| `max_rate_m_yr` | 0.45 | 0.45 | Limit of the normal rates, metres per year |
| `intervals_days` | 6 to 48 | 6 to 48 | Days between the two images |
| `p_real_pattern` | 0.5 | 0.5 | Share of tiles that borrow a real coherence and amplitude pattern, if you give patterns |

:::{warning}
The defaults are not the released settings. Set `goldstein_alpha=None`, `coherence_gain=0.6` and `p_fast=0.25` to get the tiles the
released model was trained on.
:::

## Match the simulator to your data

`calibrate` compares the texture of real wrapped phase with simulated phase, and picks the filter strength and the coherence scale
that fit best. It needs no unwrapped data.

```python
samples = [(psi_1, None), (psi_2, None)]           # real wrapped phase, and a mask or None
best = ri.calibrate(samples, settings)
print(best["goldstein_alpha"], best["coherence_gain"], best["rms_quantile_error"])
```

Use windows that you will never test on.

## Write a data set

```python
if __name__ == "__main__":                          # needed, because the work runs in several processes
    ri.write_dataset("train.h5", settings, seeds=range(0, 1000), processes=4)
```

The tiles are written in small files that are joined into one. If the run stops, start it again and it continues where it was. Keep
the `train_shards` folder next to `train.h5`, because the data is in it. Use different seeds for training, validation and test.

## Stacks

`stack_correction.simulate_stack` makes many interferograms of one place whose true phases add up exactly. See
[Stacks and closure](stacks.md). [The simulator](../how-it-works/simulator.md) explains the physics.
