# Training

How the released model learned, and how its best epoch was chosen.

## The data

| Set | Tiles | Purpose |
|---|---|---|
| Training | 16,000 | Learning |
| Validation | 400 | Choice of the epoch. 200 of them also for the hybrid rule |
| Test | 400 | Reported once. All with simulated coherence patterns |

Each tile has 256 × 256 pixels. The seeds of the three sets do not overlap. Real windows from Mexico City were split before
anything else: nine for calibration and patterns, one set apart for a later model, and two held out for testing.

## Changes to each tile

Every time a tile is used it is changed in a way that keeps its label exact: a turn or flip, a change of sign, a constant phase, and
in half of the cases an extra ramp of up to three cycles. The coherence is measured again after the change.

## The loss

The absolute number of cycles cannot be seen in a tile. The main term therefore compares cycles after removing the mean error
{math}`\bar e` of the tile:

```{math}
\mathcal{L} = \operatorname{Huber}(e - \bar e) + 0.5\,\lVert \nabla k - \nabla k^* \rVert_1 + 0.2\, \mathcal{L}_{\text{error}}
+ 0.5\, \mathcal{L}_{\text{region}} + 10^{-3}\, \bar k^{\,2}
```

| Term | What it asks for |
|---|---|
| Huber | The right shape of the cycles |
| Gradient | Jumps in the right place |
| Error | An honest error probability, trained on the network's present mistakes |
| Region | No whole areas that are off. It compares means of blocks of 8 and 32 pixels |
| Centre | Cycles near zero, because the constant is free |

## The run

AdamW with a highest rate of 3e-4, a warm-up of 2 epochs and a slow decrease, for 60 epochs with 16 tiles at a time. A running
average of the weights is tested after every epoch. The epoch that was kept had the most correct cycles on noisy moving ground among
those with at least 99.5 % on coherent ground. That was epoch 52.

## What was tried and not released

A second network also learned from real data, through real noise and closure. That notebook is kept in the repository as
[notebook 02](../results/notebooks.md), and the released model is the first network.

See [Train your own model](../guides/training.md) for the code.
