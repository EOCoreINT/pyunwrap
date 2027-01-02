# Method

pyunwrap treats unwrapping as the search for a whole number at every pixel.

## The problem

The satellite measures the wrapped phase {math}`\psi`, which lies between −π and π. The phase we want is

```{math}
\phi = \psi + 2\pi k, \qquad k \in \mathbb{Z}
```

All the missing information is in the integer {math}`k`.

Classical methods look at neighbouring pixels. They rest on the Itoh condition, that the true phase changes by less than half a
cycle between neighbours. Steep motion breaks it, and so does noise. SNAPHU finds the cheapest set of cycle jumps over the whole
scene, with costs that depend on coherence. It is the standard, and it is hard to beat where the phase is clean.

## The choice

AmbiguityNet predicts {math}`k`. It has learned from many simulated scenes how motion, atmosphere and noise look together, so it
can use the shape of a whole tile where neighbouring pixels alone say too little.

The phase is then rebuilt from the **measured** phase:

```{math}
\hat\phi = \psi + 2\pi \hat k, \qquad \hat k = \operatorname{round}(k_{\text{net}})
```

Two things follow.

- **The result always wraps back to the measurement.** This holds for any {math}`\hat k`, right or wrong.
- **Every error is a whole number of cycles.** Errors can be counted exactly, and closure can find many of them.

:::{important}
Wrapping back to the measurement is a property of the formula. It is not evidence that the cycles are right. That is why pyunwrap
reports correct cycles, closure and trust, and not this property, as its results.
:::

## One constant

A tile holds no information about its absolute number of cycles. The network is therefore trained and tested up to one constant per
tile. When two sets of cycles are compared, the most common difference between them is removed first. This is `ri.mode_offset`.

## The hybrid rule

With the measured coherence {math}`\gamma`:

```{math}
k = \begin{cases} k_{\text{network}} + c & \gamma < 0.15 \\ k_{\text{SNAPHU}} & \gamma \ge 0.15 \end{cases}
```

Here {math}`c` is the one whole number that brings the network in line with SNAPHU on the pixels SNAPHU keeps.

## What it assumes

- The phase looks like the phase of the simulator: C-band, about 40 m pixels, about 20 looks, no filter.
- Within one tile the cycles stay within 10 of zero.
- The noise of neighbouring pixels has the same character as in training.

## Read more

- K. Itoh (1982), *Analysis of the phase unwrapping algorithm*, Applied Optics 21(14).
- C. W. Chen and H. A. Zebker (2001), *Two-dimensional phase unwrapping with use of statistical models for cost functions in
  nonlinear optimization*, JOSA A 18(2). The SNAPHU paper.
