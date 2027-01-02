# Simulated tests

400 test tiles of 256 × 256 pixels, made with seeds that were not used for training or for any choice. The true cycles are known
exactly.

## Correct cycles

| Ground | SNAPHU | Network, one view | Network, 16 views | Hybrid, 16 views |
|---|---|---|---|---|
| All pixels | 96.55 % | 97.72 % | 98.03 % | **98.16 %** |
| Noisy and moving | 92.61 % | 95.03 % | 95.60 % | **95.68 %** |
| Noisy and stable | 94.39 % | 96.94 % | 97.24 % | **97.27 %** |
| Coherent | **99.93 %** | 99.63 % | 99.75 % | 99.91 % |

*Noisy* means a true coherence below 0.3. *Moving* means more than 1 rad of motion between the two dates, and *stable* less than
0.3 rad. *Coherent* means 0.5 or more. One constant per tile was removed before counting.

On noisy moving ground the hybrid leaves 4.3 % of the cycles wrong, and SNAPHU 7.4 %. On coherent ground SNAPHU remains the best,
and the hybrid stays within 0.02 points of it.

## Trust levels

| Level | Share of pixels | Wrong cycles |
|---|---|---|
| Trusted | 95.05 % | 0.74 % |
| Check | 3.59 % | 18.8 % |
| Not trusted | 1.36 % | 43.9 % |

## How the comparison was made

- SNAPHU had the same phase and the same measured coherence as the network, the true number of looks and the `smooth` cost.
- The hybrid rule was chosen on 200 validation tiles and not changed afterwards.
- The test tiles use only simulated patterns of coherence. The training tiles also borrow real ones.

## Limits

These tiles come from the same simulator as the training tiles. They show that the network learned its task, and how it compares
with SNAPHU on that kind of scene. They do not show how it behaves on real data. For that, see [Mexico City](mexico-city.md) and
[Upper Silesia](upper-silesia.md).
