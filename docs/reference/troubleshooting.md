# Troubleshooting

## Loading the model

| Message or sign | Likely cause | What to do |
|---|---|---|
| `401`, `403` or `Repository Not Found` | No access, or not logged in | Ask for access, then run `hf auth login` |
| `loading from Hugging Face needs: pip install ...` | The `hf` part is missing | `pip install "pyunwrap-insar[hf]"` |
| No connection | The files were never downloaded | Connect once, or load a folder with the files |
| `Missing key(s) in state_dict` | The weights belong to another network | Use the `config.json` of the same release |

## Running it

| Message or sign | Likely cause | What to do |
|---|---|---|
| `CUDA out of memory` | Too many tiles at once | Lower `batch`, for example to 4 |
| Very slow | 16 views on a CPU | Use a GPU, or `tta=False` for a quick look |
| `tiles do not overlap the rest of the scene on valid pixels` | Parts of the scene are separated by empty pixels | Do not compare the phase between the parts |
| `tile_size=... must be a multiple of 32` | `PhaseUnwrapper` needs that | Use 256 |

## The result looks wrong

| What you see | Likely cause | What to do |
|---|---|---|
| Errors nearly everywhere | Phase not in radians, or not divided by π in `x` | Check [the inputs](../guides/released-model.md#prepare-an-interferogram) |
| Much of the area is not trusted | Very low coherence, or data unlike the training | Check the looks and the pixel size. Make sure no filter was used |
| Poor result with good coherence | A coherence layer from another product was used | Use `ri.input_coherence` |
| Strange result at the border of the data | Empty pixels were not marked | Pass `valid`, and set the phase there to 0 in `x` |
| The result differs from SNAPHU by a constant | Normal. Each has its own constant | Remove `ri.mode_offset` of the difference |
| Steps along straight lines | Version 0.1.4 and an empty area | See [Known issues](known-issues.md#tiles-next-to-an-empty-area) |
| Too little motion in the centre of a bowl | Motion too steep for the network | Compare with SNAPHU, and use a shorter time between images |

## Training

| Message or sign | Likely cause | What to do |
|---|---|---|
| The data set starts new processes again and again | The call is not protected | Put it under `if __name__ == "__main__":` |
| Files cannot be read after moving `train.h5` | The `_shards` folder was left behind | Move both |
| `KeyError: 'sim_config'` in `export_hf_release` | `extra_state` was not passed to `train` | Pass it as in [the guide](../guides/training.md#training) |

Still stuck? [Open an issue](https://github.com/EOCoreINT/pyunwrap/issues).
