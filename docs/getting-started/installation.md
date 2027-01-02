# Installation

pyunwrap needs Python 3.10 or newer. The package on PyPI is called `pyunwrap-insar`, and the module you import is `pyunwrap`.

```bash
pip install "pyunwrap-insar[hf]"
```

The `hf` part adds what is needed to load the released model from Hugging Face. To work from the source instead:

```bash
git clone https://github.com/EOCoreINT/pyunwrap.git
cd pyunwrap
pip install -e ".[hf]"
```

:::{important}
Version 0.1.4 on PyPI can leave cycle jumps in scenes that have an empty corner and are larger than 256 × 256 pixels. The source
version has the correction. See [Known issues](../reference/known-issues.md#tiles-next-to-an-empty-area).
:::

Check the installation:

```bash
python -c "from pyunwrap import realistic; print('pyunwrap is ready')"
```

## Optional parts

| Extra | Adds | Use it for |
|---|---|---|
| `hf` | `huggingface_hub`, `safetensors` | Loading the released model |
| `snaphu` | `snaphu` | SNAPHU, for the hybrid and for comparison |
| `maps` | `folium`, `leafmap` | Interactive maps |
| `deploy` | `onnx`, `onnxscript`, `onnxconverter-common`, `openvino` | Exporting a network to ONNX |
| `notebooks` | `jupyter`, `ipykernel` | Running the notebooks |
| `dev` | `pytest`, `black`, `ruff`, `mypy` | Development and tests |
| `docs` | `sphinx` and its extensions | Building this site |

Ask for several at once with `pip install "pyunwrap-insar[hf,snaphu]"`.

The examples on this site also draw figures with `matplotlib`. Install it with `pip install matplotlib` if you do not have it.

:::{note}
SNAPHU has its own licence, which limits commercial use. Read it before you use SNAPHU in a product.
:::

## GPU or CPU

PyTorch is installed with pyunwrap. A CUDA GPU is recommended for whole scenes, because each tile is predicted 16 times. The model
also runs on a CPU, more slowly. For a quick look on a CPU, use one view instead of 16 with `tta=False`.

To get a PyTorch build for your GPU, follow the [PyTorch instructions](https://pytorch.org/get-started/locally/) before you
install pyunwrap.

## Access to the model

The trained network is at [`Yamforo/pyunwrap-ambiguitynet`](https://huggingface.co/Yamforo/pyunwrap-ambiguitynet) on Hugging
Face. The repository is private while the research is under review. Until it is public, ask the authors for access and log in once:

```bash
hf auth login
```

On a server, set the `HF_TOKEN` environment variable instead. Do not write a token into a script or notebook.

Everything that does not need the trained network works without access: the simulator, stacks and closure, training, and the wider
toolkit.

## Next step

Go to the [Quick start](quickstart.md).
