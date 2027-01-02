# The released model

The trained AmbiguityNet, how to load it, what it needs and what it returns.

:::{important}
**Access.** [`Yamforo/pyunwrap-ambiguitynet`](https://huggingface.co/Yamforo/pyunwrap-ambiguitynet) is private while the
research is under review. Until it is public you need access from the authors and a
[Hugging Face login](../getting-started/installation.md#access-to-the-model).
:::

## At a glance

| | |
|---|---|
| **Made for** | Sentinel-1 C-band, square pixels of about 40 m, about 20 looks, no Goldstein filter |
| **Input** | Wrapped phase, coherence measured from it, amplitude |
| **Output** | Whole cycles, an error probability and the agreement of 16 views |
| **Size** | 24.4 million parameters, 98 MB |
| **Range** | At most 10 cycles either side of zero within one tile |
| **Trained on** | 16,000 simulated tiles of 256 × 256 pixels |

## Load it

```python
from pyunwrap.training import realistic_advanced as ra

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet")
```

| Argument | Use |
|---|---|
| `repo_or_dir` | A Hugging Face name, or a folder with the same files |
| `device` | `"cuda"` or `"cpu"`. Chosen for you if left out |
| `revision` | A commit or tag. Fix it in a paper or an automatic run |
| `token` | A token, if you are not logged in. Prefer the login or `HF_TOKEN` |

Only `config.json` and the weights are downloaded, and the weights are in `safetensors`, a format that cannot hold code. The files
are kept in `~/.cache/huggingface`. To work without a connection, download them to a folder once and pass that folder:

```bash
hf download Yamforo/pyunwrap-ambiguitynet config.json model.safetensors --local-dir ambiguitynet
```

```python
model, cfg = ra.from_pretrained("ambiguitynet")
```

## Prepare an interferogram

You need the wrapped phase in radians and, if possible, the amplitude. Mark pixels without data as NaN.

```python
import numpy as np
from pyunwrap import realistic as ri

valid = np.isfinite(psi)
phase = np.where(valid, psi, 0.0).astype("float32")

coherence = ri.input_coherence(phase, cfg["input"]["coherence_window"], cfg["input"]["looks"], valid)
x = np.stack([phase / np.pi, coherence, ri.normalize_amplitude(amplitude)])[None].astype("float32")
```

| Layer | Made with | Note |
|---|---|---|
| Phase | `phase / np.pi` | From −1 to 1 |
| Coherence | `ri.input_coherence` | Measured from the phase, 0 where there is no data |
| Amplitude | `ri.normalize_amplitude` | Takes **linear** amplitude and returns 0 to 1 on a log scale |

:::{warning}
Use the coherence from `ri.input_coherence`, not the coherence layer of your product. The network was trained with this
measurement, and the limits for joining tiles and for the hybrid are set on it.
:::

If your amplitude is in decibels, convert it first with `10 ** (amplitude_db / 20)`.

`x` has the shape `(pairs, 3, rows, columns)`. Put several interferograms of the same size in one array to predict them together.

## Predict

```python
k, p_err, votes = ra.predict_k(model, x, "cuda", tta=True, return_votes=True)
unwrapped = psi + 2 * np.pi * k[0]
```

| Argument | Default | Use |
|---|---|---|
| `tta` | `False` | `True` predicts 16 views and keeps the median. **Use it for real work.** The published results use it |
| `return_votes` | `False` | Also return the share of views that agree |
| `batch` | 16 | Tiles predicted at once. Use a smaller number if the GPU runs out of memory |
| `tile` | 256 | The size the network was trained on. Leave it |

| Output | Meaning |
|---|---|
| `k` | Whole cycles, one map per pair |
| `p_err` | The network's probability that the cycle is wrong, 0 to 1 |
| `votes` | Share of the 16 views that give the final cycle, 0 to 1. Always 1 without `tta` |

Values where there is no data have no meaning. Mask them with `valid`.

## Large scenes

A scene larger than 256 × 256 pixels is cut into tiles that overlap by 64 pixels, and the tiles are joined by whole cycles. You
do not need to do anything. This example uses a simulated scene of 448 × 384 pixels with the corner missing:

```{code-block} python
:class: gf-in

import numpy as np
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet", device="cpu")
settings = ri.SimConfig(size=448, goldstein_alpha=None, coherence_gain=0.6)
scene, _ = ri.simulate_tile(settings, seed=12)

psi = scene["wrapped"][:, :384].copy()
psi[:150, :150] = np.nan

valid = np.isfinite(psi)
phase = np.where(valid, psi, 0.0).astype("float32")
coherence = ri.input_coherence(phase, 5, 20, valid)
amplitude = np.where(valid, scene["amplitude"][:, :384], 0.0)
x = np.stack([phase / np.pi, coherence, amplitude])[None].astype("float32")

k, p_err = ra.predict_k(model, x, "cpu", batch=4)          # one view, to keep the example quick
unwrapped = psi + 2 * np.pi * k[0]

difference = k[0] - ri.true_k(scene["true_unwrapped"][:, :384], phase)
print("correct cycles: %.1f %%" % (100 * np.mean(difference[valid] == ri.mode_offset(difference[valid]))))
```

```{code-block} text
:class: gf-print

correct cycles: 98.1 %
```

```{code-block} python
:class: gf-in

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
layers = [("Wrapped phase (rad)", psi, "twilight"), ("Measured coherence", np.where(valid, coherence, np.nan), "gray"),
          ("Unwrapped phase (rad)", unwrapped, "viridis")]
for ax, (title, data, cmap) in zip(axes, layers):
    image = ax.imshow(data, cmap=cmap, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.8)
```

```{image} /_static/img/examples/released-model-2.webp
:alt: Wrapped phase with an empty corner, measured coherence and the joined unwrapped phase
:class: gf-out
```

If part of a scene touches the rest only through empty pixels, no method can know the cycles between the two parts. pyunwrap then
gives a warning. [Inference and joining](../how-it-works/inference.md) explains how tiles are joined.

## Without installing pyunwrap

The model repository also holds `pyunwrap_hf.py`, one file with the whole recipe. It needs only `torch`, `numpy`,
`huggingface_hub` and `safetensors`:

```python
import importlib.util
import numpy as np
from huggingface_hub import hf_hub_download

path = hf_hub_download("Yamforo/pyunwrap-ambiguitynet", "pyunwrap_hf.py")
spec = importlib.util.spec_from_file_location("pyunwrap_hf", path)
pyunwrap_hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pyunwrap_hf)

model = pyunwrap_hf.load("Yamforo/pyunwrap-ambiguitynet")
out = pyunwrap_hf.unwrap(model, psi, amplitude=amplitude)      # or amplitude_db=...
unwrapped = psi + 2 * np.pi * out["k_net"]
```

This runs a program from the model repository on your computer. If you prefer not to do that, use `ra.from_pretrained`.

## Limits

- Other satellites, wavelengths, pixel sizes and numbers of looks are untested.
- A Goldstein filter changes the scatter of the phase, and with it the measured coherence. Leave it off.
- Very steep motion remains hard. Look at the trust level before you use the centre of a strong bowl.
- It is a research model. Do not rely on it alone where safety is at stake.
