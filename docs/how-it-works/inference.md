# Inference and joining

How one interferogram becomes many predictions, and how they become one map.

## Sixteen views

Each tile is turned by 0, 90, 180 and 270 degrees, with and without a flip, and with and without a change of the sign of the
phase. That gives 4 × 2 × 2 = 16 views of the same ground. The correct cycles turn, flip and change sign with the view, so each
answer can be brought back to the original.

```{raw} html
<ol class="gf-steps">
<li><b>Predict</b>Run the network on all 16 views.</li>
<li><b>Undo</b>Turn, flip and change the sign of each answer back.</li>
<li><b>Align</b>Shift each answer by one whole number to agree with the first.</li>
<li><b>Combine</b>Take the median at each pixel, and round it.</li>
<li><b>Count</b>The vote is the share of views equal to the final answer.</li>
</ol>
```

The error probability is the mean of the 16 views. On the simulated test the views raise the share of correct cycles from 97.72 %
to 98.03 %. They also supply the votes for the [trust level](trust.md).

## Tiles

Scenes larger than 256 × 256 pixels are cut into tiles of that size which overlap by 64 pixels. Running the network on a larger
image in one piece is possible, but it was not trained that way and can put a step of one cycle across the scene.

## Joining tiles

Each tile has its own constant. Two neighbours are joined by the most common difference of their cycles in the area they share.

1. Measure every overlap, and count its pixels with a coherence of 0.15 or more.
2. Join the pair with the largest coherent overlap first, wherever it is in the scene. Continue from large to small.
3. Use overlaps with 200 coherent pixels or fewer only at the end, and only on pixels that hold data.
4. Never compare tiles over empty pixels. What the network returns there has no meaning.
5. Each pixel takes its cycles, probability and votes from the tile whose centre is nearest.

Nothing is averaged between tiles, so the result stays a whole number everywhere. SNAPHU is not involved.

If some tiles do not touch the rest on real data, pyunwrap gives a warning. Their cycles can differ from the rest by a constant that
the data do not contain.

:::{note}
In version 0.1.4 on PyPI the joining could compare tiles over empty pixels. On a simulated scene with an empty corner that left
85.69 % correct cycles, and the corrected joining 99.93 %. Scenes up to 256 × 256 pixels are not affected.
:::

## Cost

Inference time grows with the number of tiles, and the 16 views make it 16 times longer. Use `batch` to match the memory of the GPU,
and `tta=False` for a quick look.
