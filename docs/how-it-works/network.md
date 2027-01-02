# The network

AmbiguityNet is a U-Net with a ResNet-34 encoder and two outputs.

## Inputs

| Layer | Range | How it is made |
|---|---|---|
| Wrapped phase | −1 to 1 | {math}`\psi / \pi` |
| Measured coherence | 0 to 1 | From the scatter of the phase in a 5 × 5 window |
| Amplitude | 0 to 1 | Logarithm, cut at the 1st and 99th percentile |

### Measured coherence

In each window, {math}`R` is the length of the mean of {math}`e^{i\psi}`. After removing the bias of a small sample of {math}`n`
pixels, it gives the variance of the phase, and from that the coherence for {math}`L = 20` looks:

```{math}
R_c^2 = \frac{n R^2 - 1}{n - 1}, \qquad \sigma^2 = -\ln R_c^2, \qquad \gamma = \frac{1}{\sqrt{1 + 2 L \sigma^2}}
```

Steep fringes also scatter the phase inside a window, so the measured coherence falls there even if the ground is coherent. The
network sees the same effect in training.

## Layers

| Part | Detail |
|---|---|
| Encoder | ResNet-34, started from ImageNet weights, five levels down to 1/32 of the size |
| Decoder | Five steps with 256, 128, 64, 32 and 16 channels, joined to the encoder level of the same size where there is one |
| Dropout | 0.1 |
| Parameters | 24,436,258 |

The sides of an input must be multiples of 32. The released model is always run on tiles of 256 × 256.

## Outputs

**Cycles.** The first output is limited to ten cycles either side of zero and then rounded:

```{math}
k_{\text{net}} = 10 \tanh(z), \qquad \hat k = \operatorname{round}(k_{\text{net}})
```

Rounding has no useful gradient. In training the gradient is passed through as if rounding were not there, which is known as a
straight-through estimator.

**Error probability.** The second output, between 0 and 1, is the network's own estimate that the cycle at a pixel is wrong. It is
trained on the network's real mistakes. In the code it is called `residue_prob`, a name from the first generation.

## Use it directly

```python
import torch
from pyunwrap.models.ambiguity_net import AmbiguityNet

net = AmbiguityNet(pretrained=False, k_max=10.0).eval()
with torch.no_grad():
    out = net(torch.zeros(1, 3, 256, 256))
out.k_hat, out.k_continuous, out.residue_prob, out.phi_hat
```

For real work call [`ra.predict_k`](../guides/released-model.md), which adds the views, the votes and the joining of tiles.

## Limits

- A tile of 256 pixels is about 10 km wide at 40 m. Motion much wider than that is seen only in parts.
- More than ten cycles from zero within one tile cannot be represented.
- In the centre of a very steep bowl the network can miss a cycle.
