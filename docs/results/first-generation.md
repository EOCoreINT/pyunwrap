# First-generation experiments

The first networks of the package, trained in 2026 on small synthetic scenes.

:::{warning}
**These results are superseded.** They do not describe the released model. They were made on synthetic data only and had no result for
*no unwrapping*, so their conclusions about low coherence do not stand. They are kept because what they taught about training is
still useful.
:::

## Setup

The network was AmbiguityNet with 24.4 million parameters, trained on 360 tiles of 64 × 64 pixels for 60 epochs on one CPU core. The
tiles became harder in three stages, at epochs 1, 21 and 51.

## Experiment 1: a learning rate that ended too early

```{image} /_static/experiments/full_training_curve.png
:alt: Training loss over 60 epochs with a jump at each change of stage
```

The loss jumped when harder tiles arrived, which is expected. After the last change it did not recover. By then the learning rate had
fallen to about 1/15,000 of its highest value, so the network could no longer learn from the hardest tiles. Since then each stage
starts its own warm-up and decrease.

## Experiment 2: against SNAPHU

```{image} /_static/experiments/benchmark_comparison.png
:alt: Error of the first network and SNAPHU on seven synthetic scenes
```

SNAPHU was more accurate on all seven scenes. The gap became smaller as the scenes became harder, from 8.3 times the error of SNAPHU
to 1.1 times. Numbers: [benchmark_results_60epoch.csv](/_static/experiments/benchmark_results_60epoch.csv).

## Experiment 3: the new schedule

```{image} /_static/experiments/three_way_comparison.png
:alt: Error of SNAPHU, the first network and the network with the corrected schedule
```

With the corrected schedule the network improved on six of seven scenes, and became much worse on the easiest one:

| Network | Error on the easy scene |
|---|---|
| Stopped before the last stage | 2.44 rad |
| First schedule, 60 epochs | 12.23 rad |
| Corrected schedule, 60 epochs | 21.32 rad |

The network forgot easy scenes while it learned hard ones. Numbers:
[three_way_comparison.csv](/_static/experiments/three_way_comparison.csv).

## What changed afterwards

| Lesson | In the released model |
|---|---|
| Changing the mix of tiles makes the network forget | No stages. All kinds of tiles from the first epoch |
| Small synthetic scenes are not enough | 16,000 tiles from a simulator matched to real data |
| The absolute number of cycles cannot be seen in a tile | A loss that ignores one constant per tile |
| One average score hides failures | Scores by type of ground, and a floor for coherent ground |
| Without a baseline a score means little | No unwrapping is reported for real data |

See [Results](index.md) for the present model.
