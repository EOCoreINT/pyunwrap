# Train your own model

How the released model was trained, and how to repeat or change it.

[`01_train_v1_advanced.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/01_train_v1_advanced.ipynb) holds the
complete run, with calibration, training, tests and figures. This page shows its main calls. A GPU is needed for a full training.

```{raw} html
<ol class="gf-steps">
<li><b>Split</b>Set real windows apart for testing before anything else.</li>
<li><b>Calibrate</b>Match the simulator to the remaining real windows.</li>
<li><b>Simulate</b>Write training, validation and test tiles.</li>
<li><b>Train</b>Train on changing copies of the tiles, and keep the best epoch.</li>
<li><b>Choose</b>Pick the hybrid rule on validation tiles.</li>
<li><b>Test</b>Score once on test tiles and on the held out real windows.</li>
</ol>
```

## Data

```python
from pyunwrap import realistic as ri

settings = ri.SimConfig(goldstein_alpha=None, coherence_gain=0.6, p_fast=0.25)
ri.write_dataset("train.h5", settings, range(5_000_000, 5_016_000))
ri.write_dataset("val.h5", settings, range(6_000_000, 6_000_400))
ri.write_dataset("test.h5", settings, range(7_000_000, 7_000_400))
```

## Training

```python
from torch.utils.data import DataLoader
from pyunwrap.models.ambiguity_net import AmbiguityNet
from pyunwrap.training import realistic_advanced as ra

changes = ra.AugmentConfig()
train = DataLoader(ra.AdvancedTileDataset("train.h5", changes, seed=2026), batch_size=16, shuffle=True,
                   num_workers=8, drop_last=True, worker_init_fn=ra.worker_init)
val = DataLoader(ra.AdvancedTileDataset("val.h5", None), batch_size=16)

model = AmbiguityNet(pretrained=True, k_max=10.0).to("cuda")
history = ra.train(
    model, train, val, ra.TrainConfig(), "run/checkpoints", "cuda",
    extra_state={"sim_config": settings.as_dict(), "augment": changes.as_dict(), "k_max": 10.0},
)
```

Keep `extra_state`. The release step reads the simulator settings from it.

If the run stops, call `train` again with the same folder. It continues from `last.pt`. `best.pt` holds the epoch with the most
correct cycles on noisy moving ground, among the epochs with at least 99.5 % on coherent ground.

| Setting | Released model | Meaning |
|---|---|---|
| `epochs` | 60, best was 52 | Passes over the 16,000 tiles |
| `lr` | 3e-4 | Highest learning rate, after a warm-up of 2 epochs |
| `weight_decay` | 1e-4 | For AdamW |
| `ema_decay` | 0.999 | Running average of the weights. The average is what is tested and saved |
| `w_region` | 0.5 | Weight of the loss over blocks of 8 and 32 pixels |
| `min_val_high` | 99.5 | Lowest accuracy on coherent ground for an epoch to be kept |

[Training](../how-it-works/training.md) explains the loss and the changes made to each tile.

## Choose the hybrid

```python
import numpy as np

model, state = ra.load_model("run/checkpoints/best.pt", "cuda")
number = np.arange(200)
tiles = ra.load_tiles("val.h5", number)
k, p = ra.predict_k(model, ra.tiles_to_x(tiles), "cuda")
k_snaphu, areas = ra.snaphu_tiles(tiles, number, "run/snaphu")
rule, table = ra.choose_hybrid(k, p, k_snaphu, areas, tiles)
```

`snaphu_tiles` runs SNAPHU through pygeofetch, so it needs `pygeofetch` and SNAPHU.

## Test

```python
number = np.arange(400)
test = ra.load_tiles("test.h5", number)
k, p = ra.predict_k(model, ra.tiles_to_x(test), "cuda", tta=True)
k_snaphu, _ = ra.snaphu_tiles(test, number, "run/snaphu_test")
print(ra.score_table(ra.score({"network": k, "SNAPHU": k_snaphu, "nothing": np.zeros_like(k)}, test)))
```

On real windows use `ra.real_window_table` for closure and `ra.real_agreement_table` for the agreement with HyP3. The second one
always includes the result of no unwrapping.

## Make a release folder

```python
import json
from pathlib import Path

Path("run/hybrid_choice.json").write_text(json.dumps(rule))
ra.export_hf_release("run", "release")
model, cfg = ra.from_pretrained("release")
```

The folder holds the weights as `safetensors` and a `config.json` with everything needed to use them: input recipe, tile size and
hybrid rule. It loads like the released model, also in pygeofetch with `LearnedUnwrapper.from_pretrained("release")`.

## Train on your own area

- Calibrate the simulator on your own windows, and keep test windows apart from the start.
- For another wavelength, pixel size or number of looks, change `wavelength_m`, `pixel_m` and `looks`, and train again. This has not
  been tested.
- Use the same `input_coherence` window and looks in training and in use.

## The first trainer

`pyunwrap-train` runs the trainer of the first generation, with its own file format, loss and curriculum. It is kept so that the
earlier experiments can be repeated. See the [command-line reference](../reference/cli.md) and
[First-generation experiments](../results/first-generation.md).
