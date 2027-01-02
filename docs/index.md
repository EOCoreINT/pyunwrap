# pyunwrap

**Phase unwrapping for Sentinel-1 interferograms, with a trust level for every pixel.**
pyunwrap uses a neural network to find the whole number of phase cycles at each pixel. It is made for the places where
coherence is low and classical unwrapping struggles, and it tells you which parts of the result to rely on.

```bash
pip install "pyunwrap-insar[hf]"
```

:::{figure} /_static/img/method-flow.webp
:alt: A calibrated simulator trains AmbiguityNet. An interferogram goes into the network, which predicts the cycles. Where coherence is below 0.15 the network is used, elsewhere SNAPHU. The result is the wrapped phase plus two pi k, with a trust level per pixel.

From an interferogram to an unwrapped phase with a trust level. The network is used where coherence is low, and SNAPHU elsewhere.
The small pictures are illustrations, not results.
:::

## Overview

Radar interferometry measures ground motion through the phase of a radar signal. The measured phase repeats every cycle, so the
number of whole cycles is lost and has to be recovered before any motion can be read. This step is called phase unwrapping, and
many of the errors in an InSAR study begin there.

Classical methods such as SNAPHU do this well while the phase is clean. In farmland, forest and fast moving ground the phase
becomes noisy, and whole areas can end up on the wrong cycle without any warning.

pyunwrap takes another route. Its network, AmbiguityNet, predicts the **integer number of cycles** and never the phase itself.
The unwrapped phase is the measured phase plus those cycles, so wrapping it again always gives back the measurement. Sixteen
views of each tile, the network's own error estimate and triplet closure are then combined into three levels: *trusted*, *check*
and *not trusted*.

:::{note}
pyunwrap is a research package. Each page says what was tested and what was not.
[Known issues and limits](reference/known-issues.md) lists what to watch for.
:::

### Unwrap a scene

```python
import numpy as np
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra

model, cfg = ra.from_pretrained("Yamforo/pyunwrap-ambiguitynet")

# psi: wrapped phase in radians. amplitude: linear amplitude. Both are (rows, columns).
coherence = ri.input_coherence(psi)
x = np.stack([psi / np.pi, coherence, ri.normalize_amplitude(amplitude)])[None].astype("float32")

k, p_err, votes = ra.predict_k(model, x, "cuda", tta=True, return_votes=True)
unwrapped = psi + 2 * np.pi * k[0]
trust = ra.trust_level(p_err[0], votes[0])      # 2 trusted, 1 check, 0 not trusted
```

The [Quick start](getting-started/quickstart.md) does the same step by step on a simulated scene, with the output of every step.

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`rocket;1.1em` Get started
:link: getting-started/quickstart
:link-type: doc

Install the package, make a scene and unwrap it.
:::

:::{grid-item-card} {octicon}`cpu;1.1em` The released model
:link: guides/released-model
:link-type: doc

Access, loading, inputs and outputs of the trained network.
:::

:::{grid-item-card} {octicon}`shield-check;1.1em` Trust levels
:link: guides/trust-levels
:link-type: doc

Know which pixels to keep, which to check and which to leave out.
:::

:::{grid-item-card} {octicon}`git-merge;1.1em` Combine with SNAPHU
:link: guides/hybrid
:link-type: doc

The network where coherence is low, SNAPHU where it is high.
:::

:::{grid-item-card} {octicon}`link;1.1em` Use it from pygeofetch
:link: guides/pygeofetch
:link-type: doc

From a Sentinel-1 pair to an unwrapped phase in one chain.
:::

:::{grid-item-card} {octicon}`stack;1.1em` Stacks and closure
:link: guides/stacks
:link-type: doc

Check and correct cycles over many interferograms.
:::

:::{grid-item-card} {octicon}`graph;1.1em` Results
:link: results/index
:link-type: doc

Simulated tests, Mexico City and Upper Silesia, with the baselines.
:::

:::{grid-item-card} {octicon}`gear;1.1em` How it works
:link: how-it-works/index
:link-type: doc

The method, the network, the simulator and the training, with their limits.
:::

:::{grid-item-card} {octicon}`book;1.1em` API reference
:link: api/index
:link-type: doc

Every module, class and function, with its source code.
:::
::::

## Who it is for

- **InSAR analysts** who build time series over farmland, forest or mining areas and lose too much to bad unwrapping.
- **Researchers** who want a method with a stated test for every claim, and a simulator with exact labels.
- **Users of [pygeofetch](https://pygeofetch.readthedocs.io)** who want to understand the model that pygeofetch downloads.

## How the documentation is organised

| Section | Use it to |
|---|---|
| **Getting started** | Install pyunwrap, unwrap a first scene and learn the main ideas. |
| **Guides** | Do one task: run the model, read the trust levels, combine with SNAPHU, work with stacks, train. |
| **Results** | See how well it works, on which data, and against which baselines. |
| **How it works** | Read what happens inside: method, network, joining of tiles, trust, simulator and training. |
| **Reference** | Look up calls, commands, settings, limits and terms. |
| **Project** | Cite the work, contribute, and read the changelog. |

:::{toctree}
:hidden:
:caption: For users

getting-started/index
guides/index
results/index
:::

:::{toctree}
:hidden:
:caption: How it works

Overview <how-it-works/index>
how-it-works/method
how-it-works/network
how-it-works/inference
how-it-works/trust
how-it-works/closure
how-it-works/simulator
how-it-works/training
how-it-works/architecture
:::

:::{toctree}
:hidden:
:caption: Reference

API reference </api/index>
Python API guide <reference/python-api>
reference/cli
reference/configuration
reference/known-issues
reference/troubleshooting
reference/testing
reference/glossary
:::

:::{toctree}
:hidden:
:caption: Project

project/citation
project/changelog
project/contributing
:::
