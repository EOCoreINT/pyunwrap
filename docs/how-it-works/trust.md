# Trust

Three checks look at each pixel from different sides. Together they give the trust level.

## The checks

| Check | Question | Source |
|---|---|---|
| Error probability {math}`p` | Does the network expect to be wrong here? | Second output of the network |
| Votes {math}`v` | Do the 16 views give the same cycle? | [Sixteen views](inference.md#sixteen-views) |
| Closure | Do three interferograms add up? | [Closure](closure.md), if there is a stack |

The first two come from the same network, so they can share a mistake. Closure comes from the data and does not.

## The rule

```{math}
\text{level} = \begin{cases}
\text{not trusted} & v < 0.75 \ \text{or closure fails} \\
\text{trusted} & p < 0.2 \ \text{and}\ v = 1 \ \text{and closure passes, if available} \\
\text{check} & \text{otherwise}
\end{cases}
```

*Not trusted* goes first. A pixel that fails closure is never trusted, however sure the network is. Where closure could not be
checked in a stack, the best level is *check*.

## How well it works

A useful measure is the chance that a wrong pixel gets a higher risk than a right one. A value of 0.5 means no information, and 1
means a perfect order. On the simulated test tiles:

| Ordered by | Value |
|---|---|
| Coherence alone | 0.82 |
| Error probability and votes together | 0.93 |

So the trust level says more than a mask made from coherence.

On real data the truth is unknown. Two references were used:

- **HyP3, Mexico City.** Trusted pixels differ on 0.18 %, *check* on 6.4 %, *not trusted* on 39.5 %.
- **Closure, one pair in Upper Silesia.** With levels made without closure, pixels that are not trusted fail closure on 36.7 %,
  and trusted ones on 9.0 %.

The second result carries a warning as well. In very noisy ground that the network has never seen, even trusted pixels fail closure
on 9 %. There, use closure as part of the level, and be careful.

## Limits

- The limits of 0.2, 1 and 0.75 were not tuned for each site.
- The level speaks about whole cycles only. Atmosphere, orbit errors and noise within a cycle are not part of it.
- A wrong answer that all 16 views share, and that closes, is marked as trusted.
