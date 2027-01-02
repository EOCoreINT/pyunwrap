# GeoTIFF files

`PhaseUnwrapper` and `HybridUnwrapper` read three GeoTIFF files and write one. They come from the first generation of the package.

:::{important}
These classes do not follow the recipe of the published results. They use the coherence file you give them, predict each tile
without the 16 views, and have no trust levels. For the released model use [`ra.predict_k`](released-model.md), and write the result
yourself as shown below.
:::

## Read and write GeoTIFF with the released model

```python
import numpy as np
import rasterio
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra

with rasterio.open("wrapped_phase.tif") as src:
    psi = src.read(1, masked=True).filled(np.nan).astype("float32")
    profile = src.profile
with rasterio.open("amplitude.tif") as src:
    amplitude = src.read(1).astype("float32")

valid = np.isfinite(psi)
phase = np.where(valid, psi, 0.0).astype("float32")
x = np.stack([phase / np.pi, ri.input_coherence(phase, 5, 20, valid), ri.normalize_amplitude(amplitude)])[None]

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet")
k, p_err, votes = ra.predict_k(model, x.astype("float32"), "cuda", tta=True, return_votes=True)

profile.update(count=1, dtype="float32", nodata=np.nan)
with rasterio.open("unwrapped_phase.tif", "w", **profile) as dst:
    dst.write(np.where(valid, psi + 2 * np.pi * k[0], np.nan).astype("float32"), 1)
```

## PhaseUnwrapper

It tiles a scene, predicts each tile, aligns the tiles by whole cycles and blends the cycle maps.

```python
from pyunwrap.inference.unwrapper import PhaseUnwrapper

unwrapper = PhaseUnwrapper(model=model, device="cuda")
result = unwrapper.unwrap("wrapped_phase.tif", "coherence.tif", "amplitude.tif", tile_size=256, overlap=64)
result.save_geotiff("unwrapped_phase.tif")
```

| Argument | Default | Meaning |
|---|---|---|
| `tile_size` | 512 | A multiple of 32. Use the size the network was trained on |
| `overlap` | 64 | Pixels shared by neighbouring tiles |
| `mc_dropout_passes` | 5 | Repeated predictions with dropout, for the uncertainty |
| `align_tile_offsets` | `True` | Align tiles by whole cycles before they are blended |
| `generate_report` | `False` | Also write an [HTML report](analytics.md#html-report) |

| In the result | Meaning |
|---|---|
| `unwrapped_phase` | Unwrapped phase, radians |
| `ambiguity_map` | Whole cycles |
| `residue_prob` | The network's error probability |
| `uncertainty` | Spread of the cycles over the dropout passes |

`save_geotiff(path, array_name="ambiguity_map")` writes one of the other layers.

(the-first-hybrid)=
## The first hybrid

`HybridUnwrapper` chooses by the coherence **file**, with two limits and a blend between them:

```python
from pyunwrap.inference.hybrid import HybridUnwrapper, HybridUnwrapperConfig

config = HybridUnwrapperConfig(high_coherence_threshold=0.75, low_coherence_threshold=0.35)
result = HybridUnwrapper(unwrapper, config=config).unwrap(
    "wrapped_phase.tif", "coherence.tif", "amplitude.tif", tile_size=256,
)
```

| Coherence | Method |
|---|---|
| Above 0.75 | SNAPHU, or the scikit-image unwrapper if SNAPHU is not installed |
| Below 0.35 | The network |
| Between | A weighted choice between the two |

Without SNAPHU it prints a message and uses the scikit-image method, which is a different algorithm. `result.provenance_mask` tells
which method supplied each pixel. For the published hybrid see [Combine with SNAPHU](hybrid.md).

## From the command line

`pyunwrap-unwrap` runs the same two classes. See the [command-line reference](../reference/cli.md).
