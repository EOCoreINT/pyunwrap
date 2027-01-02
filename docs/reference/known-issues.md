# Known issues and limits

Behaviour that may surprise you, and the limits of the method. Each issue was checked in the code.

| Area | Issue | Affects |
|---|---|---|
| Joining | [Tiles next to an empty area](#tiles-next-to-an-empty-area) | Version 0.1.4, scenes larger than 256 × 256. Corrected in 0.1.5 |
| Access | [The model is private](#the-model-is-private) | Everyone without access |
| Names | [Several hybrids](#several-hybrids) | `HybridUnwrapper` |
| Command line | [No command for the released model](#no-command-for-the-released-model) | `pyunwrap-unwrap` |
| SNAPHU | [Two ways to run SNAPHU](#two-ways-to-run-snaphu) | `ri.snaphu_unwrap` |

## Tiles next to an empty area

**What you see.** In version 0.1.4, a scene larger than 256 × 256 pixels with an empty corner can have steps of whole cycles between
tiles.

**Cause.** Tiles were sometimes compared over pixels without data, where the prediction has no meaning.

**What to do.** Use version 0.1.5 or newer:

```bash
pip install --upgrade "pyunwrap-insar[hf]>=0.1.5"
```

If PyPI does not offer 0.1.5 yet, install the source version:

```bash
pip install "pyunwrap-insar[hf] @ git+https://github.com/EOCoreINT/pyunwrap.git"
```

`LearnedUnwrapper.from_pretrained` in pygeofetch has its own code and is not affected.

## The model is private

The weights on Hugging Face need access from the authors until the review is finished. See
[Installation](../getting-started/installation.md#access-to-the-model).

## Several hybrids

`HybridUnwrapper` in pyunwrap is not the hybrid of the published results. That one is `ri.hybrid_k`. See
[Three things called hybrid](../guides/hybrid.md#three-things-called-hybrid).

## No command for the released model

`pyunwrap-unwrap` predicts one view, uses the coherence file you give it and has no trust levels. Use Python or pygeofetch.

## Two ways to run SNAPHU

`unwrap_with_snaphu` needs only the `snaphu` package. `ri.snaphu_unwrap`, which the evaluation uses, runs SNAPHU through pygeofetch and
therefore needs pygeofetch as well.

## Limits of the method

- **Sentinel-1 only.** C-band, about 40 m pixels and 20 looks. Everything else is untested.
- **No ground truth on real data.** Closure and agreement with HyP3 are checks. They are not proof.
- **Little gain on coherent ground.** SNAPHU is already very good there.
- **One constant per scene.** Choose a stable reference area.
- **Strong motion.** In very steep bowls the network can find too few cycles. On one simulated scene with a peak of 25 rad it got
  only 65.7 % of the cycles right.
- **Two real sites.** Mexico City and Upper Silesia are the tests on this site.
- **A research model.** Do not rely on it alone where safety is at stake.

Found something else? [Open an issue](https://github.com/EOCoreINT/pyunwrap/issues) with the version, a small example and the numbers
you expected.
