# Results

How well the released model works, on which data, and against which baselines.

| Test | Measure | No unwrapping | SNAPHU | Network | Hybrid |
|---|---|---|---|---|---|
| [400 simulated tiles](simulated.md) | Correct cycles, higher is better | | 96.55 % | 98.03 % | **98.16 %** |
| Same, noisy moving ground | Correct cycles, higher is better | | 92.61 % | 95.60 % | **95.68 %** |
| [Mexico City](mexico-city.md), held out windows | Closure failures, lower is better | 18.2 % | 0.81 % | **0.13 %** | **0.13 %** |
| Same | Agreement with HyP3, higher is better | 72.2 % | **99.73 %** | 99.64 % | |
| [Upper Silesia](upper-silesia.md), never seen in training | Closure failures, lower is better | 5.5 % | 21.4 % | **9.2 %** | 9.3 % |

Network and hybrid use 16 views. Bold marks the best unwrapping method, without counting the baseline of no unwrapping.

**In short:** a clear gain where coherence is low, and the same quality as SNAPHU where it is high.

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`beaker;1.1em` Simulated tests
:link: simulated
:link-type: doc

Exact labels, by type of ground.
:::

:::{grid-item-card} {octicon}`home;1.1em` Mexico City
:link: mexico-city
:link-type: doc

Fast subsidence under a city, on windows held out of training.
:::

:::{grid-item-card} {octicon}`globe;1.1em` Upper Silesia
:link: upper-silesia
:link-type: doc

Coal mining in farmland and forest, a site the model never saw.
:::

:::{grid-item-card} {octicon}`history;1.1em` First-generation experiments
:link: first-generation
:link-type: doc

Earlier findings, kept for the record.
:::

:::{grid-item-card} {octicon}`file-code;1.1em` Notebooks
:link: notebooks
:link-type: doc

The notebooks behind these numbers.
:::
::::

## How to read them

- **Simulated labels are exact.** They show what is right and wrong, for scenes that look like the simulator.
- **Closure is not truth.** It finds many errors and misses others. See [Closure](../how-it-works/closure.md).
- **HyP3 is a reference.** It also uses SNAPHU, and is weakest where coherence is low.
- **No unwrapping is always shown for real data.** A number means little if doing nothing gives the same.
- **Two real sites are not the world.** Test the model on your own area before you rely on it.

```{toctree}
:hidden:

simulated
mexico-city
upper-silesia
first-generation
notebooks
```
