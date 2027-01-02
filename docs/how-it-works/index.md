# How it works

What happens between a wrapped interferogram and an unwrapped one with trust levels, with the equations, the assumptions and the
limits of each step.

```{raw} html
<ol class="gf-steps">
<li><b>Simulate</b>Make tiles with known cycles, whose noise looks like real Sentinel-1 data.</li>
<li><b>Train</b>Teach the network to give the cycles, up to one constant per tile.</li>
<li><b>Prepare</b>Measure the coherence from the phase, and scale the amplitude.</li>
<li><b>Predict</b>Predict every tile in 16 views and keep the median.</li>
<li><b>Join</b>Line tiles up by whole cycles where they overlap.</li>
<li><b>Judge</b>Combine error probability, votes and closure into a trust level.</li>
</ol>
```

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`number;1.1em` Method
:link: method
:link-type: doc

Why the network predicts whole cycles, and what that guarantees.
:::

:::{grid-item-card} {octicon}`cpu;1.1em` The network
:link: network
:link-type: doc

Inputs, layers and the two outputs of AmbiguityNet.
:::

:::{grid-item-card} {octicon}`apps;1.1em` Inference and joining
:link: inference
:link-type: doc

Sixteen views, tiles, and how they become one map.
:::

:::{grid-item-card} {octicon}`shield-check;1.1em` Trust
:link: trust
:link-type: doc

Three checks, and how each was tested.
:::

:::{grid-item-card} {octicon}`sync;1.1em` Closure
:link: closure
:link-type: doc

What three interferograms can prove, and what they cannot.
:::

:::{grid-item-card} {octicon}`beaker;1.1em` The simulator
:link: simulator
:link-type: doc

Motion, atmosphere, coherence and noise, and the calibration.
:::

:::{grid-item-card} {octicon}`mortar-board;1.1em` Training
:link: training
:link-type: doc

The loss, the changes to each tile and the choice of epoch.
:::

:::{grid-item-card} {octicon}`file-directory;1.1em` Architecture
:link: architecture
:link-type: doc

Which module does what, and how data moves between them.
:::
::::
