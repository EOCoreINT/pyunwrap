# Export to ONNX

Run a network without PyTorch, through ONNX Runtime or OpenVINO.

```bash
pip install "pyunwrap-insar[hf,deploy]"
```

## Export

```python
from pyunwrap.training import realistic_advanced as ra
from pyunwrap.utils.deployment import export_to_onnx

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet", device="cpu")
export_to_onnx(model, "ambiguitynet.onnx", fp16=False)
```

`fp16=True` halves the file. Compare its cycles with the full version before you rely on it.

## Run

```python
import numpy as np
from pyunwrap.utils.deployment import InferenceEngine

engine = InferenceEngine("ambiguitynet.onnx")
k, k_continuous, p_err, phase = engine.run(x.astype(np.float32))      # x: (1, 3, 256, 256)
```

`InferenceEngine` uses the GPU through ONNX Runtime if it can, then OpenVINO, then the CPU. Prepare `x` as in
[The released model](released-model.md#prepare-an-interferogram).

:::{important}
The exported file holds the network only. It predicts one view of one tile. The 16 views, the votes, the joining of tiles and the
trust levels are part of `ra.predict_k`, so the published results do not describe the exported file alone.
:::

## Use it on a GeoTIFF

```python
from pyunwrap.inference.unwrapper import PhaseUnwrapper

unwrapper = PhaseUnwrapper(onnx_path="ambiguitynet.onnx")
result = unwrapper.unwrap("wrapped_phase.tif", "coherence.tif", "amplitude.tif", tile_size=256)
```

See [GeoTIFF files](geotiff.md) for what this class does and does not do.

## Models on Zenodo

`PhaseUnwrapper.from_pretrained` downloads an ONNX file from a Zenodo record that you name. The released model is not distributed
that way. Load it with `ra.from_pretrained`.
