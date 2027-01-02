# Core concepts

The ideas you need to read the rest of this site.

## Wrapped and unwrapped phase

A radar satellite measures phase only within one cycle, from −π to π. The unwrapped phase {math}`\phi` is the measured phase
{math}`\psi` plus a whole number of cycles {math}`k`:

```{math}
\phi = \psi + 2\pi k
```

For Sentinel-1 one cycle is about 28 mm of motion towards or away from the satellite. A wrong {math}`k` is therefore not a small
error. It moves the result by 28 mm or more.

## Why low coherence is hard

Coherence runs from 0 to 1 and says how similar the two radar images are. Classical unwrapping compares neighbouring pixels. It
assumes that the phase changes by less than half a cycle from one pixel to the next. Noise breaks that assumption, and one wrong
step can carry a whole area onto the wrong cycle.

:::{figure} /figures/30_problem_low_coherence.png
:alt: Following neighbours across a subsidence bowl gives no errors at coherence 0.6 and 44 percent of points on the wrong cycle at coherence 0.15.

The same bowl of 3 cycles at two levels of coherence. Following neighbours recovers it at 0.6. At 0.15 noise puts 44 % of the
points on the wrong cycle.
:::

## Predict cycles, not phase

A network that predicts the phase directly can return values that do not agree with the measurement. AmbiguityNet predicts only
{math}`k`. It can choose a wrong cycle, but it cannot change what the satellite measured.

## Measured coherence

pyunwrap measures coherence itself, from the scatter of the phase in a 5 × 5 window. It does this in training and in use, so the
network always sees the same kind of input. The coherence layer of another product is calculated in another way and will differ.
Do not replace one with the other.

## One constant per scene

Interferometry measures change relative to a place. Every unwrapped result can be shifted by a constant number of cycles and
remain equally valid. Compare two results only after removing that constant, and choose a stable reference area for your own work.

## Closure

Take three dates and their three interferograms. The motion from the first date to the second, plus the second to the third, must
equal the first to the third. If the three unwrapped phases do not add up, at least one has a wrong cycle.

Closure needs no ground truth, which makes it very useful. It also has a blind spot: an error that appears in the same way in all
three interferograms still adds up. Good closure is necessary, but it does not prove that a result is right.

## Trust level

Each pixel is given one of three levels.

| Level | Value | Meaning |
|---|---|---|
| Trusted | 2 | The network is confident and all 16 views agree |
| Check | 1 | Something between the two. Look at it before you use it |
| Not trusted | 0 | The views disagree, or closure fails. Leave it out |

See [Trust levels](../guides/trust-levels.md) for the rules and how well they work.

## The hybrid

SNAPHU is already very good where coherence is high. The hybrid keeps it there and uses the network only where the measured
coherence is below 0.15. See [Combine with SNAPHU](../guides/hybrid.md).
