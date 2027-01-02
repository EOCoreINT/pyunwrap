# Use it from pygeofetch

[pygeofetch](https://pygeofetch.readthedocs.io) finds and downloads Sentinel-1 data, makes the interferogram and builds the time
series. pyunwrap supplies the trained network for the unwrapping step.

```{raw} html
<ol class="gf-steps">
<li><b>Find</b>pygeofetch searches for two Sentinel-1 images and downloads them.</li>
<li><b>Interfere</b>It aligns them and makes the wrapped phase, coherence and amplitude.</li>
<li><b>Unwrap</b>It downloads the pyunwrap model from Hugging Face and predicts the cycles.</li>
<li><b>Measure</b>It turns many unwrapped pairs into a displacement time series.</li>
</ol>
```

## Install

```bash
pip install "pygeofetch[learned-unwrap]"
```

This adds PyTorch, `huggingface_hub`, `safetensors` and `pyunwrap-insar`. While the model is private you also need
[access and a login](../getting-started/installation.md#access-to-the-model).

## Unwrap a pair

```python
from pygeofetch.insar import InterferogramGenerator, LearnedUnwrapper

result = InterferogramGenerator().process_pair(
    "ref.tif", "sec.tif", dem="dem.tif",
    reference_safe_zip="ref.SAFE.zip", secondary_safe_zip="sec.SAFE.zip",
    reference_orbit_file="ref.EOF", secondary_orbit_file="sec.EOF",
    looks_azimuth=2, looks_range=8,
)

unwrapper = LearnedUnwrapper.from_pretrained()
res = unwrapper.unwrap_pair(
    result.interferogram, result.coherence, result.profile, amplitude_db=result.amplitude,
)
res.save("unwrapped/")
```

pygeofetch fixes the model to one tested version and checks the weights against a known checksum. The page
[Unwrapping with the pyunwrap model](https://pygeofetch.readthedocs.io/en/latest/processing/sar-insar/learned-unwrapping.html)
in the pygeofetch documentation explains every argument and every output.

## Names on both sides

| pygeofetch | pyunwrap | Read more |
|---|---|---|
| `LearnedUnwrapper.from_pretrained` | `ra.from_pretrained` | [The released model](released-model.md) |
| `ambiguity_map` | `k` | [Method](../how-it-works/method.md) |
| `residue_prob` | `p_err` | [Network](../how-it-works/network.md) |
| `votes` | `votes` | [Inference and joining](../how-it-works/inference.md) |
| `trust` | `ra.trust_level` | [Trust levels](trust-levels.md) |
| `measured_coherence` | `ri.input_coherence` | [Core concepts](../getting-started/concepts.md#measured-coherence) |
| `HybridUnwrapper` | `ri.hybrid_k` | [Combine with SNAPHU](hybrid.md). The two choose by different coherence |

## Which one should you use?

| You want to | Use |
|---|---|
| Go from Sentinel-1 images to displacement | pygeofetch |
| Unwrap an interferogram you already have as arrays | pyunwrap, or pygeofetch |
| Check a stack with closure and trust levels | pyunwrap, [Stacks and closure](stacks.md) |
| Simulate scenes, train or change the network | pyunwrap |

## Check a pygeofetch stack with pyunwrap

If you have a folder of pairs made with pygeofetch, pyunwrap can cut it into windows with a common grid and check their closure.
See [Your own stack](stacks.md#your-own-stack).
