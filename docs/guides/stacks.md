# Stacks and closure

With several interferograms of the same place, cycles can be checked against each other, and some errors can be corrected.

## Make a stack

The example uses a simulated stack, so the truth is known. Seven dates, 12 days apart, give the pairs of 12 and 24 days.

```{code-block} python
:class: gf-in

import numpy as np
from pyunwrap import realistic as ri
from pyunwrap import stack_correction as sc

settings = ri.SimConfig(size=128, goldstein_alpha=None, coherence_gain=0.6)
stack = sc.simulate_stack(settings, seed=3, n_dates=7)
psi, pairs = stack["psi"], stack["pairs"]
triplets = ri.triplets_of(pairs)
print(len(pairs), "pairs,", len(triplets), "triplets")
```

```{code-block} text
:class: gf-print

11 pairs, 5 triplets
```

## Measure closure

`closure_fail_pct` gives the share of blocks of 3 × 3 pixels where three interferograms do not add up.

```{code-block} python
:class: gf-in

k_true = sc.stack_true_k(stack)
print("true cycles:    %.2f %% of blocks fail" % sc.closure_fail_pct(k_true, psi, triplets))
print("no unwrapping:  %.2f %% of blocks fail" % sc.closure_fail_pct(np.zeros_like(k_true), psi, triplets))
```

```{code-block} text
:class: gf-print

true cycles:    0.00 % of blocks fail
no unwrapping:  7.12 % of blocks fail
```

Always compute the second number as well. If adding no cycles at all closes nearly as well as your result, closure tells you very
little about that scene.

## Correct what closure proves

Here we add four errors of one cycle to single pairs, then let closure find them.

```{code-block} python
:class: gf-in

rng = np.random.default_rng(0)
damaged, log = sc.inject_errors(k_true, pairs, rng, n_pair=4, n_date=0)
corrected, changes = sc.closure_correct(damaged, psi, pairs)

for name, cycles in (("with errors", damaged), ("corrected", corrected)):
    wrong = 100 * sc.wrong_maps(cycles, k_true).mean()
    print("%-12s %.2f %% wrong cycles, %.2f %% of blocks fail" % (name, wrong, sc.closure_fail_pct(cycles, psi, triplets)))
```

```{code-block} text
:class: gf-print

with errors  2.79 % wrong cycles, 9.48 % of blocks fail
corrected    0.04 % wrong cycles, 0.00 % of blocks fail
```

`closure_correct` adds only whole cycles, and only where closure leaves one clear answer. If two explanations fit almost equally
well, it leaves the area as it is. An error in a pair that belongs to a single triplet can therefore be seen but not corrected.

| Argument | Use |
|---|---|
| `risk` | The network's risk per pixel. It helps to choose between equal explanations |
| `prior` | A second unwrapping, such as SNAPHU, as another opinion |
| `block` | Size of the blocks in pixels, 3 by default |
| `max_changes` | The most pairs that may change in one area, 2 by default |

## What closure cannot see

An error that belongs to one **date** is shared by all pairs of that date and adds up to zero. Atmosphere and orbit errors behave
in the same way. Here is such an error:

```{code-block} python
:class: gf-in

rng = np.random.default_rng(1)
hidden, _ = sc.inject_errors(k_true, pairs, rng, n_pair=0, n_date=1)
print("%.2f %% wrong cycles, %.2f %% of blocks fail"
      % (100 * sc.wrong_maps(hidden, k_true).mean(), sc.closure_fail_pct(hidden, psi, triplets)))
```

```{code-block} text
:class: gf-print

5.72 % wrong cycles, 0.00 % of blocks fail
```

:::{important}
Low closure error is necessary but not enough. Report it together with the result of no unwrapping and, where you can, a
comparison with an independent measurement.
:::

## Test the correction on your own data

`planted_error_test` plants errors of known size in your own unwrapped stack, corrects them and reports how many were repaired.
It needs no ground truth:

```python
report = sc.planted_error_test(k, psi, pairs, coherence, np.random.default_rng(0))
```

(the-window-format)=
## The window format

The stack tools work with a dictionary, which `ri.load_window` reads from a `.npz` file:

| Key | Shape | Content |
|---|---|---|
| `psi` | (pairs, rows, columns) | Wrapped phase, radians |
| `logamp` | (pairs, rows, columns) | Log amplitude |
| `pairs` | list | Two dates per pair |
| `valid` | (rows, columns) | Pixels with data in every pair |
| `k_hyp3` | (pairs, rows, columns) | Cycles of HyP3 if there are any, −128 elsewhere |

`ra.window_to_x(window)` makes the network's input from it, and `ra.trust_maps(model, window, device)` the trust levels.

(your-own-stack)=
## Your own stack

pyunwrap reads a folder with one subfolder per pair, named with the two dates, as pygeofetch writes them:

```text
stack/
  2024-01-05_2024-01-17/
    wrapped_phase.tif
    amplitude.tif
    result.json
  2024-01-17_2024-01-29/
    ...
```

```python
from pyunwrap import local_stack, realistic as ri

products = local_stack.local_products("stack/")
windows = local_stack.build_local_windows(products, "windows/", res=40.0)
window = ri.load_window(windows[0])
```

All pairs are placed on one grid by averaging the complex interferogram. This matters: closure only makes sense when a pixel is
the same place in every pair.

## Check the alignment

A shift of part of a pixel between products looks like a closure error. Two tools test for it:

```python
from pyunwrap import alignment

table = alignment.closure_shift_fit(windows)     # shift of each pair, estimated from the phase
```

For HyP3 products, `alignment.grid_report(alignment.product_grids(products))` compares the grids in the file headers.

## Test sites from HyP3

`pyunwrap.sites` plans, orders and downloads HyP3 interferograms for the package's test sites. It needs `hyp3_sdk`, `asf_search`
and an Earthdata account. Ordering uses credits of your account, so `submit_or_reuse` orders nothing unless you pass
`submit=True`. See the [API page](../api/stacks/sites.md) and [notebook 03](../results/notebooks.md).
