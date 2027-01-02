# Upper Silesia

Coal mining in southern Poland makes small, deep troughs under farmland, forest and towns. Coherence is very low. Nothing from this
area was used to train, calibrate or choose the model.

## Data

| | |
|---|---|
| Satellite | Sentinel-1, track 175 ascending, April to December 2017 |
| Test | 8 windows of 256 × 256 pixels at 40 m, 82 pairs of 12 and 24 days |
| Reference | None. Closure is the only test |

:::{figure} /figures/32_silesia_study_area.png
:alt: Mean coherence of 82 pairs in Upper Silesia, mostly below 0.3, and the cumulative change from pyunwrap with mining troughs.

Mean coherence, and the change over the whole period from pyunwrap. The deepest trough, in the circle, reaches about 360 mm towards
the satellite's line of sight. SNAPHU gives about 425 mm.
:::

There is no measurement on the ground to say which of the two depths is closer to the truth.

## Results

| Measure | No unwrapping | SNAPHU | Network, 16 views | Hybrid |
|---|---|---|---|---|
| Blocks that fail closure | 5.5 % | 21.4 % | **9.2 %** | 9.3 % |

:::{figure} /figures/33_silesia_closure_by_coherence.png
:alt: Below coherence 0.2 SNAPHU fails closure on 22.6 percent of blocks and pyunwrap on 9.6 percent. Above it the two are level.

Failures by coherence. Below 0.2, where 93 % of the blocks lie, SNAPHU fails on 22.6 % and pyunwrap on 9.6 %. Above it the two are
level.
:::

:::{important}
Doing nothing at all fails on only 5.5 %. That does not make it right. It misses the troughs in every pair in the same way, and
closure cannot see an error that repeats. A low closure error alone is no proof, for any method.
:::

## One pair from close up

:::{figure} /figures/34_silesia_pair_closeup.png
:alt: One pair in Upper Silesia with wrapped phase, coherence, trust map, SNAPHU and pyunwrap results, closure failures and a profile.

The pair of 10 and 22 May 2017. SNAPHU fails closure over large areas, shown in orange, and pyunwrap over much less, shown in blue.
:::

The trust levels of this pair were made without closure. Pixels that are not trusted fail closure on 36.7 %, and trusted ones on
9.0 %. The order is right, but 9 % is far more than in Mexico City. In a landscape like this one, add closure to the trust level and
confirm important results in another way.

The analysis is in [notebook 05](notebooks.md).
