# Guides

One page for each task. Start with the released model if you have an interferogram to unwrap.

## Unwrap

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`cpu;1.1em` The released model
:link: released-model
:link-type: doc

Load the trained network, prepare the inputs and read the outputs.
:::

:::{grid-item-card} {octicon}`shield-check;1.1em` Trust levels
:link: trust-levels
:link-type: doc

Turn the network's checks into a mask you can use.
:::

:::{grid-item-card} {octicon}`git-merge;1.1em` Combine with SNAPHU
:link: hybrid
:link-type: doc

The published hybrid, step by step.
:::

:::{grid-item-card} {octicon}`link;1.1em` Use it from pygeofetch
:link: pygeofetch
:link-type: doc

From a Sentinel-1 pair to an unwrapped phase.
:::

:::{grid-item-card} {octicon}`stack;1.1em` Stacks and closure
:link: stacks
:link-type: doc

Measure closure over many pairs, and correct the cycles it proves wrong.
:::

:::{grid-item-card} {octicon}`file;1.1em` GeoTIFF files
:link: geotiff
:link-type: doc

Read and write GeoTIFF with the package's first unwrapping classes.
:::
::::

## Simulate and train

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`beaker;1.1em` Simulate interferograms
:link: simulator
:link-type: doc

Scenes with exact labels, calibrated to real Sentinel-1 data.
:::

:::{grid-item-card} {octicon}`mortar-board;1.1em` Train your own model
:link: training
:link-type: doc

Data, training, evaluation and a release folder.
:::

:::{grid-item-card} {octicon}`pulse;1.1em` Deformation models
:link: synthetic-data
:link-type: doc

Bowls, faults and volcanic sources, alone or added to real data.
:::

:::{grid-item-card} {octicon}`graph;1.1em` Analytics and reports
:link: analytics
:link-type: doc

Residues, gradients, errors, charts, maps and an HTML report.
:::

:::{grid-item-card} {octicon}`package;1.1em` Export to ONNX
:link: deployment
:link-type: doc

Run a network without PyTorch.
:::
::::

```{toctree}
:hidden:

released-model
trust-levels
hybrid
pygeofetch
stacks
geotiff
simulator
training
synthetic-data
analytics
deployment
```
