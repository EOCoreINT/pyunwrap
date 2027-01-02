# Closure

Three dates give three interferograms that must agree with each other. This needs no ground truth.

## The test

For dates {math}`a < b < c`, the unwrapped phases {math}`u` give

```{math}
C = u_{ab} + u_{bc} - u_{ac} = \Xi + 2\pi N
```

{math}`\Xi` is the closure of the wrapped phase. It depends only on the data and is the same for every method. {math}`N` is an
integer that depends on the unwrapping. If {math}`N` is not zero, at least one of the three interferograms is on the wrong cycle.

pyunwrap measures it on blocks of 3 × 3 pixels, 120 m at 40 m pixels:

1. Average the closure in each block.
2. Remove the median of the triplet, because each interferogram has its own constant.
3. Count the block as failed if the rest is larger than half a cycle, {math}`|C| > \pi`.

## Correct what it proves

`closure_correct` looks for the smallest set of whole cycles {math}`x` that makes each failing area add up:

```{math}
N_t + x_{ab} + x_{bc} - x_{ac} = 0 \ \text{for every triplet } t, \qquad \min \sum_p w_p \,|x_p|
```

This is the same idea as the phase closure correction of MintPy (Yunjun, Fattahi and Amelung, 2019). pyunwrap adds a safety test.
It solves the problem again without the pair it wants to change. If another explanation fits almost as well, the area is left as it
is. A change is also kept only if it removes at least half of the failures around it.

## What it cannot see

- **Errors of a date.** An error that belongs to one acquisition cancels in every triplet. Atmosphere does the same.
- **Errors that repeat.** If a fringe is missing in the same way in all three interferograms, the closure is still zero.
- **Small errors.** Single wrong pixels hardly change the mean of a block.
- **Which pair is wrong**, if each pair belongs to only one triplet.

For this reason doing nothing at all can score well. In Upper Silesia, adding no cycles fails on 5.5 % of the blocks, fewer than any
method, and it is still wrong in the mining troughs. Always show that baseline.

Try all of this on a simulated stack in [Stacks and closure](../guides/stacks.md).

## Read more

- Z. Yunjun, H. Fattahi and F. Amelung (2019), *Small baseline InSAR time series analysis: Unwrapping error correction and noise
  reduction*, Computers & Geosciences 133.
