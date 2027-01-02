# Trust levels

Every pixel gets one of three levels, so you can decide what goes into your analysis.

## The rules

```python
level = ra.trust_level(p_err[0], votes[0])      # 2 trusted, 1 check, 0 not trusted
```

| Level | Value | One interferogram | With closure from a stack |
|---|---|---|---|
| **Trusted** | 2 | Error probability below 0.2 and all 16 views agree | and closure was checked and passed |
| **Check** | 1 | Everything else | or closure could not be checked |
| **Not trusted** | 0 | Fewer than 75 % of the views agree, so fewer than 12 of 16 | or closure fails |

Use `tta=True` and `return_votes=True` in `predict_k`. With one view the votes are always 1 and say nothing.

## How well they sort right from wrong

On 400 simulated tiles the truth is exact:

| Level | Share of pixels | Wrong cycles |
|---|---|---|
| Trusted | 95.05 % | 0.74 % |
| Check | 3.59 % | 18.8 % |
| Not trusted | 1.36 % | 43.9 % |

On two Mexico City windows that were held out of training, the comparison is with HyP3 from the Alaska Satellite Facility:

:::{figure} /figures/35_trust_levels_mexico_city.png
:alt: Trusted pixels differ from HyP3 on 0.18 percent, check pixels on 6.4 percent and pixels that are not trusted on 39.5 percent.
:width: 75%

Share of pixels that differ from HyP3, by trust level. 96.7 % of the pixels are trusted.
:::

HyP3 also uses SNAPHU, so it is a reference and not the truth.

:::{note}
*Not trusted* does not mean wrong. More than half of those pixels are right. It means that the chance of an error is too high to
use them without another check.
:::

## Use them as a mask

Keep the trusted pixels and leave the others empty:

```python
import numpy as np

clean = np.where(level == 2, unwrapped, np.nan)
```

| Your work | Suggested choice |
|---|---|
| Time series and published rates | Trusted only |
| Finding where something moves | Trusted and check, with the level shown beside the map |
| Anything where safety is at stake | Trusted only, confirmed by another measurement |

These are starting points. Check them on your own area.

## Add closure

With three or more connected interferograms, closure adds an independent check. For a stack in the
[window format](stacks.md#the-window-format), one call does everything:

```python
maps = ra.trust_maps(model, window, "cuda")
maps["level"]       # the trust level of every pair, closure included
```

It also returns `k`, `p_err`, `votes`, `coherence`, `flags` (how many triplets fail at each pixel) and `n_triplets`.

To do it yourself:

```python
flags, n_triplets = ra.closure_flags(k, psi_stack, pairs)
level = ra.trust_level(p_err, votes, flags)
```

Closure is tested on blocks of 3 × 3 pixels, 120 m at 40 m pixels. When a triplet fails, closure cannot say which of its three
interferograms is wrong, so all three are marked.

## Change the limits

```python
strict = ra.trust_level(p_err[0], votes[0], p_trust=0.1)
```

| Argument | Default | Meaning |
|---|---|---|
| `p_trust` | 0.2 | Highest error probability of a trusted pixel |
| `vote_trust` | 1.0 | Share of views needed to trust |
| `vote_reject` | 0.75 | Below this share the pixel is not trusted |

The figures above hold only for the default limits. If you change them, test them again on data with a known answer, for example
with the [simulator](simulator.md).
