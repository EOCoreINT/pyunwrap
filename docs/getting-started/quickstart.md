# Quick start

Make an interferogram whose true answer is known, unwrap it, and see how many cycles are right.

## What you will do

You simulate one Sentinel-1 tile with subsidence, atmosphere and noise. You prepare the three inputs of the network, predict the
cycles, and rebuild the unwrapped phase. Because the scene is simulated, you can then count the correct pixels exactly. On a real
interferogram the truth is not known, and the trust level takes its place.

Every output below comes from a real run on a CPU. The steps that use the trained network need
[access to the model](installation.md#access-to-the-model). The first step works without it.

## 1. Make a scene

```{code-block} python
:class: gf-in

import numpy as np
from pyunwrap import realistic as ri

settings = ri.SimConfig(goldstein_alpha=None, coherence_gain=0.6, p_fast=0.25)   # as for the released model
tile, info = ri.simulate_tile(settings, seed=4)

psi = tile["wrapped"]
print("size:", psi.shape, " phase from %.2f to %.2f rad" % (psi.min(), psi.max()))
print("median coherence: %.2f" % np.median(tile["coherence"]))
```

```{code-block} text
:class: gf-print

size: (256, 256)  phase from -3.14 to 3.14 rad
median coherence: 0.15
```

The simulator also returns `true_unwrapped`, the exact phase before wrapping.

```{code-block} python
:class: gf-in

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
layers = [("Wrapped phase (rad)", psi, "twilight", -np.pi, np.pi),
          ("Measured coherence", tile["coherence"], "gray", 0, 1),
          ("True unwrapped phase (rad)", tile["true_unwrapped"], "viridis", None, None)]
for ax, (title, data, cmap, low, high) in zip(axes, layers):
    image = ax.imshow(data, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.85)
```

```{image} /_static/img/examples/quickstart-2.webp
:alt: Wrapped phase, measured coherence and true unwrapped phase of the simulated tile
:class: gf-out
```

## 2. Load the network

```{code-block} python
:class: gf-in

from pyunwrap.training import realistic_advanced as ra

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet", device="cpu")
print(cfg["architecture"], "| tile", cfg["tiling"]["tile"], "| views", cfg["tta_views"])
```

```{code-block} text
:class: gf-print

AmbiguityNet | tile 256 | views 16
```

The first call downloads 98 MB. Later calls use the copy on your disk.

## 3. Prepare the inputs

The network reads three layers: the wrapped phase divided by π, the coherence **measured from the phase**, and the amplitude on a
log scale from 0 to 1. The simulator has already scaled its amplitude. For real data use `ri.normalize_amplitude`.

```{code-block} python
:class: gf-in

coherence = ri.input_coherence(psi)
x = np.stack([psi / np.pi, coherence, tile["amplitude"]])[None].astype("float32")
print(x.shape)
```

```{code-block} text
:class: gf-print

(1, 3, 256, 256)
```

## 4. Predict the cycles

```{code-block} python
:class: gf-in

k, p_err, votes = ra.predict_k(model, x, "cpu", tta=True, return_votes=True)
unwrapped = psi + 2 * np.pi * k[0]
print("cycles found:", np.unique(k[0]).astype(int).tolist())
```

```{code-block} text
:class: gf-print

cycles found: [-1, 0, 1]
```

`k` is the whole number of cycles, `p_err` the network's probability that it is wrong, and `votes` the share of the 16 views that
agree.

## 5. Check the result

Unwrapping is always defined up to one constant for the scene, so that constant is removed before counting.

```{code-block} python
:class: gf-in

k_true = ri.true_k(tile["true_unwrapped"], psi)
difference = k[0] - k_true
wrong = difference != ri.mode_offset(difference)
print("correct cycles: %.1f %% of pixels" % (100 * np.mean(~wrong)))

rewrapped = np.angle(np.exp(1j * unwrapped))
print("largest change to the measured phase: %.0e rad" % np.abs(np.angle(np.exp(1j * (rewrapped - psi)))).max())
```

```{code-block} text
:class: gf-print

correct cycles: 96.7 % of pixels
largest change to the measured phase: 4e-16 rad
```

The second line shows the main property of the method. The result wraps back to the measurement, up to rounding in the computer.

## 6. Ask which pixels to trust

```{code-block} python
:class: gf-in

level = ra.trust_level(p_err[0], votes[0])
for name, value in (("trusted", 2), ("check", 1), ("not trusted", 0)):
    here = level == value
    print("%-12s %5.1f %% of pixels, %4.1f %% of them wrong" % (name, 100 * here.mean(), 100 * wrong[here].mean()))
```

```{code-block} text
:class: gf-print

trusted       95.7 % of pixels,  1.9 % of them wrong
check          3.0 % of pixels, 29.5 % of them wrong
not trusted    1.2 % of pixels, 49.2 % of them wrong
```

```{code-block} python
:class: gf-in

from matplotlib.colors import ListedColormap

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
image = axes[0].imshow(unwrapped, cmap="viridis", interpolation="nearest")
fig.colorbar(image, ax=axes[0], shrink=0.85)
axes[0].set_title("Unwrapped phase (rad)")
image = axes[1].imshow(level, cmap=ListedColormap(["#d62728", "#ffbf00", "#2ca02c"]), vmin=-0.5, vmax=2.5,
                       interpolation="nearest")
bar = fig.colorbar(image, ax=axes[1], ticks=[0, 1, 2], shrink=0.85)
bar.ax.set_yticklabels(["not trusted", "check", "trusted"])
axes[1].set_title("Trust level")
axes[2].imshow(wrong, cmap="gray_r", interpolation="nearest")
axes[2].set_title("Wrong cycles (black)")
for ax in axes:
    ax.axis("off")
```

```{image} /_static/img/examples/quickstart-8.webp
:alt: Unwrapped phase, trust level and the pixels with a wrong cycle
:class: gf-out
```

This is one simulated tile, not a benchmark. The [results](../results/index.md) pages give the full tests and the baselines.

## Next steps

- [The released model](../guides/released-model.md): real data, inputs and arguments
- [Trust levels](../guides/trust-levels.md): what to do with *check* and *not trusted*
- [Combine with SNAPHU](../guides/hybrid.md): the published hybrid
- [Use it from pygeofetch](../guides/pygeofetch.md): start from a Sentinel-1 pair
