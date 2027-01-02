# Mexico City

Parts of Mexico City sink by up to about 40 cm a year because groundwater is pumped out. The ground moves fast and the city is mostly
coherent.

## Data

| | |
|---|---|
| Interferograms | HyP3 products of Sentinel-1, 40 m pixels, 20 looks |
| Test | Two windows of 256 × 256 pixels, 72 pairs in all |
| Used in training? | The windows themselves, no. Other windows of the same area were used to calibrate the simulator |

## Results

| Measure | No unwrapping | SNAPHU | Network, 16 views | Hybrid |
|---|---|---|---|---|
| Blocks that fail closure | 18.2 % | 0.81 % | **0.13 %** | **0.13 %** |
| Agreement with HyP3 | 72.2 % | **99.73 %** | 99.64 % | |

Where the measured coherence is below 0.2, SNAPHU fails closure on 1.84 % of the blocks and the network on 0.30 %. Above 0.2 neither
fails.

SNAPHU agrees slightly better with HyP3. That is expected, because HyP3 uses SNAPHU as well.

## Does the trust level mean anything?

:::{figure} /figures/35_trust_levels_mexico_city.png
:alt: Trusted pixels differ from HyP3 on 0.18 percent, check pixels on 6.4 percent and pixels that are not trusted on 39.5 percent.
:width: 75%

Share of pixels that differ from HyP3, by trust level.
:::

| Level | Share of pixels | Differ from HyP3 |
|---|---|---|
| Trusted | 96.7 % | 0.18 % |
| Check | 2.6 % | 6.4 % |
| Not trusted | 0.7 % | 39.5 % |

The levels put the pixels in the right order. Almost the whole area can be kept, and the few pixels left out are much more often in
doubt.

## Limits

- The held out windows belong to the same area and season as the windows used for calibration. This is a test in a new place, not in a
  new kind of landscape. [Upper Silesia](upper-silesia.md) is that test.
- There is no independent measurement of the cycles here.
