# Combine with SNAPHU

The published hybrid uses the network where the measured coherence is below 0.15, and SNAPHU everywhere else.

## Why combine them

On coherent ground SNAPHU is slightly better than the network, 99.93 % against 99.75 % correct cycles on simulated tiles. On noisy
ground the network is clearly better, 95.60 % against 92.61 % where the ground also moves. The hybrid keeps the strength of each.

```{raw} html
<ol class="gf-steps">
<li><b>Measure</b>Measure the coherence from the phase.</li>
<li><b>Unwrap twice</b>Predict the cycles with the network, and unwrap with SNAPHU.</li>
<li><b>Align</b>Shift the network by one whole number of cycles so that it agrees with SNAPHU on coherent ground.</li>
<li><b>Choose</b>Take the network where coherence is below 0.15, and SNAPHU elsewhere.</li>
</ol>
```

## Example

SNAPHU needs `pip install "pyunwrap-insar[snaphu]"`. The scene is the simulated tile of the
[Quick start](../getting-started/quickstart.md).

```{code-block} python
:class: gf-in

import numpy as np
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra
from pyunwrap.utils.snaphu_integration import unwrap_with_snaphu

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet", device="cpu")
settings = ri.SimConfig(goldstein_alpha=None, coherence_gain=0.6, p_fast=0.25)
tile, _ = ri.simulate_tile(settings, seed=4)
psi, coherence = tile["wrapped"], tile["coherence"]

x = np.stack([psi / np.pi, coherence, tile["amplitude"]])[None].astype("float32")
k_net = ra.predict_k(model, x, "cpu", tta=True)[0][0]

classical = unwrap_with_snaphu(psi, coherence, nlooks=20.0)
k_snaphu = np.round((classical.unwrapped_phase - psi) / (2 * np.pi))
```

Now combine them. `hybrid_k` also does the alignment.

```{code-block} python
:class: gf-in

threshold = cfg["hybrid"]["threshold"]
k_hybrid = ri.hybrid_k(k_net, k_snaphu, coherence, threshold)
unwrapped = psi + 2 * np.pi * k_hybrid

print("coherence limit: %.2f, network used on %.0f %% of pixels" % (threshold, 100 * np.mean(coherence < threshold)))

k_true = ri.true_k(tile["true_unwrapped"], psi)
for name, cycles in (("SNAPHU", k_snaphu), ("network", k_net), ("hybrid", k_hybrid)):
    difference = cycles - k_true
    print("%-8s %.1f %% correct" % (name, 100 * np.mean(difference == ri.mode_offset(difference))))
```

```{code-block} text
:class: gf-print

coherence limit: 0.15, network used on 49 % of pixels
SNAPHU   93.7 % correct
network  96.7 % correct
hybrid   96.7 % correct
```

One tile shows how the code works. It does not show which method is better. For that see the
[test on 400 tiles](../results/simulated.md).

## Where the limit of 0.15 comes from

Several rules were compared on 200 simulated validation tiles, separate from the test tiles. The rule that got the most cycles
right on noisy moving ground was kept, as long as it lost no more than 0.2 points on coherent ground. That was a coherence limit
of 0.15. `ra.choose_hybrid` repeats the choice for a model you train yourself.

## Settings that matter

- **`nlooks`.** SNAPHU uses it to judge how noisy the phase is. Give the looks of your interferogram.
- **The coherence.** Use the coherence from `ri.input_coherence` for the choice. The limit has no meaning on another product's
  coherence layer.
- **Separate areas.** SNAPHU can return areas that are not connected, each with its own constant. `classical.conncomp` labels
  them. `hybrid_k` uses one shift for the whole scene, so check scenes where the label has several values.

## Three things called hybrid

| Name | Chooses by | Status |
|---|---|---|
| `ri.hybrid_k`, this page | Measured coherence below 0.15 | The published hybrid. All results on this site use it |
| [`HybridUnwrapper`](geotiff.md#the-first-hybrid) in pyunwrap | Product coherence, 0.35 and 0.75, with a blend between | First generation |
| `HybridUnwrapper` in pygeofetch | The coherence you pass, 0.15 | See [Use it from pygeofetch](pygeofetch.md) |
