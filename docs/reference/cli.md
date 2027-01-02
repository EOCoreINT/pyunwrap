# Command line

Two commands are installed with the package. Both belong to the first generation of tools.

:::{note}
There is no command yet for the released model with its 16 views and trust levels. Use the
[Python calls](../guides/released-model.md), or unwrap through [pygeofetch](../guides/pygeofetch.md).
:::

## pyunwrap-unwrap

Unwraps one interferogram from GeoTIFF files with a network you trained, alone or with the
[first hybrid](../guides/geotiff.md#the-first-hybrid).

```bash
pyunwrap-unwrap --wrapped-phase wrapped.tif --coherence coherence.tif --amplitude amplitude.tif \
  --checkpoint network.pt --output unwrapped.tif --tile-size 256
```

| Option | Default | Meaning |
|---|---|---|
| `--wrapped-phase` | required | Wrapped phase, radians |
| `--coherence` | required | Coherence, 0 to 1 |
| `--amplitude` | required | Amplitude |
| `--checkpoint` | required | Weights saved with `torch.save(model.state_dict(), ...)` |
| `--output` | required | GeoTIFF to write |
| `--tile-size` | 512 | A multiple of 32. Use the size of your training tiles |
| `--overlap` | 64 | Pixels shared by neighbouring tiles |
| `--k-max` | 10 | The value used in training |
| `--device` | chosen for you | `cuda` or `cpu` |
| `--hybrid`, `--no-hybrid` | hybrid | Combine with SNAPHU, or use the network alone |
| `--high-coherence-threshold` | 0.75 | SNAPHU above this coherence |
| `--low-coherence-threshold` | 0.35 | The network below this coherence |

## pyunwrap-train

Trains a network with the trainer of the first generation. To train like the released model, see
[Train your own model](../guides/training.md).

```bash
pyunwrap-train --train-hdf5 train.h5 --val-hdf5 val.h5 --out-dir runs/first
```

The HDF5 files have the layout of `pyunwrap.data.preprocessing.save_tiles_hdf5`. Files from `ri.write_dataset` have another layout
and do not work here.

| Option | Default | Meaning |
|---|---|---|
| `--train-hdf5`, `--val-hdf5` | | Training and validation tiles. Needed unless `--real-data-path` is given |
| `--finetune-hdf5` | | Tiles with SNAPHU results as labels, for the last epochs |
| `--real-data-path` | | Folder with `amplitude.npy`, `wrapped_phase.npy` and `coherence.npy`, to add deformation to |
| `--out-dir` | `./runs/pyunwrap` | Logs and checkpoints |
| `--epochs` | 60 | Passes over the data |
| `--warmup-epochs` | 5 | Epochs with a rising learning rate |
| `--finetune-start-epoch` | 55 | First epoch on the fine-tuning tiles |
| `--lr` | 1e-4 | Highest learning rate |
| `--batch-size` | 16 | Tiles per step |
| `--num-workers` | 4 | Processes that load data |
| `--grad-clip-norm` | 1.0 | Limit for the gradient |
| `--validate-every` | 5 | Epochs between validations |
| `--k-max` | 10 | Most cycles either side of zero |
| `--no-pretrained` | | Start from random weights instead of ImageNet |
| `--no-curriculum` | | Use all tiles from the first epoch |
| `--use-curriculum-replay` | | Keep a share of easy tiles at all times |
| `--no-stratified-validation` | | Report only one average |
| `--smoothness-weight` | off | Weight of an extra loss for smooth phase |
| `--device` | chosen for you | `cuda` or `cpu` |

Run a command with `--help` to see the options of your version.
