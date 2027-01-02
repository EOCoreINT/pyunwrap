# Configuration

Every setting of the released model, and where it is stored.

## config.json

The release folder carries its own settings. `ra.from_pretrained` returns them as the second value.

| Key | Value | Used for |
|---|---|---|
| `model_args.k_max` | 10 | Most cycles either side of zero |
| `input.coherence_window` | 5 | Window of `ri.input_coherence`, pixels |
| `input.looks` | 20 | Looks assumed by `ri.input_coherence` |
| `input.pixel_m` | 40 | Pixel size in training, metres |
| `input.wavelength_m` | 0.05546576 | Sentinel-1 wavelength, metres |
| `tiling.tile`, `tiling.overlap` | 256, 64 | Tiles for large scenes, pixels |
| `tiling.stitch_coherence` | 0.15 | Coherence needed to join tiles |
| `hybrid.threshold` | 0.15 | The network below this coherence |
| `tta_views` | 16 | Views of each tile |

:::{note}
`ra.predict_k` uses the same tiles, overlap and joining limit, but as fixed values in the code. Changing `config.json` does not
change them.
:::

## Settings in the code

| Class | Controls | Page |
|---|---|---|
| `ri.SimConfig` | The simulator | [Simulate interferograms](../guides/simulator.md#settings) |
| `ra.AugmentConfig` | Changes to training tiles | [Training](../how-it-works/training.md#changes-to-each-tile) |
| `ra.TrainConfig` | The training run | [Train your own model](../guides/training.md#training) |
| `HybridUnwrapperConfig` | The first hybrid | [GeoTIFF files](../guides/geotiff.md#the-first-hybrid) |
| `RealSyntheticInjectionConfig` | Deformation added to real data | [Deformation models](../guides/synthetic-data.md#add-deformation-to-real-data) |
| `CurriculumReplayConfig` | Mix of easy and hard tiles in the first trainer | [API](../api/training/curriculum.md) |

## Environment variables

These belong to the libraries that pyunwrap uses.

| Variable | Effect |
|---|---|
| `HF_TOKEN` | Token for Hugging Face, instead of a login |
| `HF_HOME` | Folder for downloaded models |
| `HF_HUB_OFFLINE=1` | Use only files that are already downloaded |
| `CUDA_VISIBLE_DEVICES` | Which GPU to use. An empty value means the CPU |
