# The simulator

No real interferogram comes with its true cycles. The network therefore learns from simulated tiles, and the simulator has to look
like the real thing.

## The phase

```{math}
\phi = \underbrace{-\frac{4\pi}{\lambda}\, r\, \Delta t}_{\text{motion}} + \text{turbulence} + \text{height effect} + \text{ramp}
```

| Part | Model |
|---|---|
| Motion {math}`r` | One to four bowls with soft or sharp edges, sometimes a step or a compact source. 15 % of tiles are stable |
| Time {math}`\Delta t` | 6 to 48 days |
| Turbulence | Random field with a power law of 8/3 or 11/3, 0.2 to 2.5 rad |
| Height effect | Follows a simulated relief, up to 2 rad |
| Ramp | A plane, up to 2 rad |

{math}`\lambda` is 55.5 mm. Most bowls move down by up to 0.45 m per year, and a part of them by up to 1.5 m per year.

## The coherence

Half of the training tiles borrow the **pattern** of coherence and amplitude from real training windows, with the level drawn new.
The others use simulated land cover: towns that stay coherent, vegetation that loses coherence with time, and water. Patches of very
low coherence are then placed on moving and on stable ground.

## The noise

The simulator draws 20 pairs of correlated radar looks with the chosen coherence and averages them. The noise thus has the
statistics of real speckle, and no formula for its size has to be assumed. The coherence layer given to the network is measured from
this noisy phase, never taken from the simulation.

## Calibration

The scatter of real phase was compared with simulated phase through the quantiles of the measured coherence, at windows of 3, 5 and
9 pixels. The best match was a coherence scale of 0.6 and no Goldstein filter, with a mean error of 0.028 in the quantiles.

Only the nine training windows were used for this, never the windows kept for testing.

## What is real and what is not

| Part of the training data | Source |
|---|---|
| Motion, atmosphere, ramps | Simulated |
| Noise | Simulated, with statistics matched to real windows |
| Patterns of coherence and amplitude | Real in half of the tiles |
| Cycles, the labels | Exact, from the simulation |

The code can also place real noise into simulated tiles. The released model was trained without that.

## Limits

- Motion follows the kind seen in Mexico City. Narrow mining troughs, landslides and earthquakes are not modelled as such.
- There are no processing errors, such as shifts between images or steps between bursts.
- Steep terrain, with its shadows and layover, is not simulated.

See [Simulate interferograms](../guides/simulator.md) for the code.
