<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/assets/logo-horizontal-dark.svg">
  <img src="https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/assets/logo-horizontal.svg" alt="pyunwrap" width="420">
</picture>

**Deep learning InSAR phase unwrapping that knows when to trust itself.**

[![PyPI](https://img.shields.io/pypi/v/pyunwrap-insar.svg)](https://pypi.org/project/pyunwrap-insar/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/EOCoreINT/pyunwrap/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/EOCoreINT/pyunwrap/blob/main/pyproject.toml)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Docs](https://readthedocs.org/projects/pyunwrap/badge/?version=latest)](https://pyunwrap.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22209219.svg)](https://doi.org/10.5281/zenodo.22209219)
[![Status: research](https://img.shields.io/badge/status-research-orange)](https://github.com/EOCoreINT/pyunwrap#limitations)

[Statement of need](https://github.com/EOCoreINT/pyunwrap#statement-of-need) ·
[Approach](https://github.com/EOCoreINT/pyunwrap#research-approach) ·
[Results](https://github.com/EOCoreINT/pyunwrap#results-on-real-sentinel-1-data) ·
[Case studies](https://github.com/EOCoreINT/pyunwrap#case-studies) ·
[Limitations](https://github.com/EOCoreINT/pyunwrap#limitations) ·
[Install](https://github.com/EOCoreINT/pyunwrap#installation) ·
[Quickstart](https://github.com/EOCoreINT/pyunwrap#quickstart) ·
[Notebooks](https://github.com/EOCoreINT/pyunwrap#notebooks) ·
[Citation](https://github.com/EOCoreINT/pyunwrap#citation)

</div>

---

`pyunwrap` unwraps Sentinel-1 interferograms with a neural network, `AmbiguityNet`, that predicts the **whole
number of phase cycles** at every pixel. Where coherence is too low for classical unwrapping, the network takes
over; where it is high, SNAPHU keeps the job. Every pixel comes with a **trust level** built from the network's
own error estimate, the agreement of 16 views of the input, and triplet closure, so a user can see which parts of
a map to rely on.

> [!NOTE]
> **In short, on real Sentinel-1 data**
> - **Mexico City** (held-out windows, 72 pairs): agrees with ASF HyP3 on 99.6 % of pixels, and fails closure on
>   0.13 % of blocks against 0.81 % for SNAPHU on the same input.
> - **Upper Silesia** (a mining area never seen in training, 82 pairs): closure failures cut from 21.4 % (SNAPHU)
>   to 9.2 %.

## Statement of need

InSAR turns pairs of radar images into maps of ground motion with millimetre precision. It is how subsidence
from mining, groundwater extraction and urban loading is monitored over whole regions. The measured phase,
however, is **wrapped**: it only repeats between −π and π, and the number of whole cycles lost at each pixel has
to be recovered before any motion can be read. That step, **phase unwrapping**, is where most InSAR errors begin.

Classical unwrappers such as SNAPHU (minimum-cost flow) work by following the phase from neighbour to neighbour.
That is reliable while the phase is clean, but where coherence drops (vegetation, farmland, water, long time
spans) the phase becomes noise, a single wrong step is carried across the scene, and whole areas end up on the
wrong cycle, often without any warning.

![Following neighbours across a subsidence bowl: no errors at coherence 0.6, 44 % of points on the wrong cycle at coherence 0.15](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/30_problem_low_coherence.png)

*The same 3 cycle subsidence bowl measured at two coherence levels. At 0.6, following neighbours recovers it.
At 0.15, the noise sends 44 % of points onto the wrong cycle, and the error persists to the end of the profile.*

Deep learning has been proposed for this problem many times, but three gaps keep it out of practical use:

1. **No guarantee of consistency.** A network that regresses the unwrapped phase directly can return values that
   do not even re-wrap to the measured data.
2. **No honest real-data evaluation.** Most methods are scored on simulations only, or against SNAPHU itself, and
   rarely against the trivial baseline of not unwrapping at all.
3. **No way to know when it is wrong.** A single unwrapped map gives no indication of which pixels to trust.

`pyunwrap` addresses all three. It is aimed at InSAR researchers and analysts who build time series (for example
SBAS) and need unwrapping that holds up in low-coherence areas, together with a per-pixel statement of how far to
rely on it.

## Research approach

![The pyunwrap method: a calibrated simulator trains AmbiguityNet, which predicts cycles on 256 x 256 tiles from 16 views; where coherence is below 0.15 the network is used, elsewhere SNAPHU, and every pixel gets a trust level](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/31_method_flow.png)

**Predict cycles, not phase.** `AmbiguityNet` (a U-Net with a ResNet-34 encoder) predicts the integer cycle count
`k` of each pixel, and the unwrapped phase is rebuilt as `φ = ψ + 2πk`. The result therefore always re-wraps to
the measured interferogram exactly; the network only has to get the integer right.

**Train on a simulator calibrated to real data.** The network is trained on 16 000 simulated 256 × 256 tiles
(40 m pixels, 20 looks, C-band) with subsidence and uplift, turbulent atmosphere, orbit ramps and decorrelation
noise. The simulator's settings are calibrated so that its phase texture matches real Sentinel-1 windows, and
real deformation patterns are transplanted into simulated tiles. Labels stay exact, because the truth is known
in simulation.

**Ask 16 times.** At inference each tile is also predicted rotated, mirrored and with the phase sign flipped. The
16 answers are aligned and the median is kept (test-time augmentation). How many of them agree is itself a
measure of confidence.

**Send each pixel to the best solver.** The coherence is measured from the phase itself. Where it is below 0.15
the network's answer is used; elsewhere SNAPHU's. The threshold was chosen on a separate selection window, not
on the test data.

**Give every pixel a trust level.** The network's error head, the vote of the 16 views and, where a stack is
available, triplet closure (do the cycles of three pairs add up?) are combined into three levels: *trusted*,
*check* and *not trusted*.

**Any scene size.** Scenes larger than the 256 × 256 training windows are cut into overlapping tiles that are
stitched to each other through their overlaps, without help from a classical unwrapper.

**Judge honestly.** No real interferogram has ground truth, so `pyunwrap` reports several independent checks
and the trivial baseline alongside every result: agreement with HyP3 (a reference, not truth, since HyP3 is
itself SNAPHU), triplet closure on 120 m blocks, and *no unwrapping* (`k = 0`).

## Results on real Sentinel-1 data

| Site | Data | Check | No unwrapping | SNAPHU | pyunwrap network | pyunwrap hybrid |
|---|---|---|---|---|---|---|
| Mexico City | 2 held-out windows, 72 pairs | Agreement with HyP3 | 72.2 % | 99.73 % | 99.64 % | |
| Mexico City | same | Blocks failing closure | 18.2 % | 0.81 % | 0.13 % | 0.13 % |
| Upper Silesia | 8 windows, 82 pairs, unseen site | Blocks failing closure | 5.5 % | 21.4 % | 9.2 % | 9.3 % |

On simulated test tiles (400, with exact labels), pyunwrap gets the cycle right on 98.2 % of pixels against
96.6 % for SNAPHU, and on 95.7 % against 92.6 % in low-coherence moving ground.

## Case studies

### Mexico City: does the trust level mean anything?

Mexico City subsides by up to about 40 cm a year from groundwater extraction. The network was trained with
windows from this area, and two windows were held out completely for testing.

![On the held-out Mexico City windows, trusted pixels differ from HyP3 on 0.18 %, check pixels on 6.4 %, not trusted pixels on 39.5 %](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/35_trust_levels_mexico_city.png)

*Trust levels against HyP3 on the held-out windows. 96.7 % of pixels are trusted, and only 0.18 % of those differ
from HyP3; pixels marked not trusted differ on 39.5 %. The levels sort pixels by how likely they are to be wrong.*

### Upper Silesia: an unseen mining site in low coherence

Coal mining in Upper Silesia (Poland) produces fast, local subsidence troughs in farmland and forest, where
coherence is very low. None of this area was used in training. Eight windows along Sentinel-1 track A175 were
unwrapped for April to December 2017.

![Upper Silesia: mean coherence of 82 pairs, mostly below 0.3, and pyunwrap's cumulative line-of-sight change with mining troughs](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/32_silesia_study_area.png)

*Mean coherence (left) is below 0.2 on most of the area. The cumulative change from pyunwrap (right) shows the
mining troughs; the deepest (circle) reaches about 360 mm in line of sight, against about 425 mm with SNAPHU.*

![Closure failures by coherence in Upper Silesia: below 0.2, SNAPHU fails on 22.6 % of blocks and pyunwrap on 9.6 %](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/33_silesia_closure_by_coherence.png)

*Blocks failing triplet closure. Below coherence 0.2, which covers 93 % of the blocks, SNAPHU fails on 22.6 % and
pyunwrap on 9.6 %; above it the two are level. Not unwrapping at all scores lowest in that band, because closure
cannot see an error that repeats in every pair, which is why a low closure score alone is not proof.*

![One Silesia pair: wrapped phase, coherence, trust map, SNAPHU and pyunwrap results, closure failures and a profile](https://raw.githubusercontent.com/EOCoreINT/pyunwrap/main/docs/figures/34_silesia_pair_closeup.png)

*One pair (2017-05-10 to 2017-05-22). SNAPHU's result fails closure over large areas (f, orange); pyunwrap's
much less (blue). Trust levels were made without closure and still match it: pixels marked not trusted fail
closure on 36.7 %, trusted ones on 9.0 %.*

Taken together: **a large gain where coherence is low, and the same answer as SNAPHU where it is high.**

## Limitations

- **Trained for Sentinel-1 C-band** at about 40 m pixels and 20 looks. Other sensors, wavelengths and resolutions
  are untested.
- **Closure is not ground truth.** It cannot detect an error that is the same in every pair; in Upper Silesia, not
  unwrapping scored better on closure than any method.
- **HyP3 is SNAPHU too**, so agreement with HyP3 is weakest exactly where the network is meant to help.
- **Little to gain on coherent ground.** Where coherence is high SNAPHU is already reliable, and the hybrid leaves
  it in charge; the benefit is concentrated in low-coherence areas.
- **Defined up to one constant per scene**, as any unwrapping.
- A research model: check the trust levels, and do not rely on it alone for safety-critical decisions.

## Installation

```bash
git clone https://github.com/EOCoreINT/pyunwrap.git
cd pyunwrap
pip install -e ".[notebooks]"
```

The package is also on PyPI as `pyunwrap-insar` (the importable module is `pyunwrap`); the released model's code
described here requires the source version until the next PyPI release. PyTorch with CUDA is recommended:
inference runs on a CPU, but test-time augmentation makes it slow there.

| Extra | Adds | Use case |
|---|---|---|
| `dev` | `pytest`, `black`, `ruff`, `mypy` | Development, testing, linting |
| `notebooks` | `jupyter`, `ipykernel` | Running the notebooks |
| `snaphu` | `snaphu` (isce-framework bindings) | SNAPHU comparison and the hybrid |
| `maps` | `folium`, `leafmap` | Interactive maps |
| `deploy` | `openvino`, `onnx` | ONNX export, OpenVINO inference |
| `docs` | `sphinx` and friends | Building the documentation |

## Quickstart

```python
import numpy as np
from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra

model, cfg = ra.from_pretrained("path/or/hf-repo")      # the released model (see Model availability)

# psi: wrapped phase (H, W) in radians, NaN = no data; amplitude: linear amplitude (H, W)
valid = np.isfinite(psi)
p0 = np.where(valid, psi, 0.0).astype(np.float32)
x = np.stack([p0 / np.pi,
              ri.input_coherence(p0, cfg["input"]["coherence_window"], cfg["input"]["looks"], valid),
              ri.normalize_amplitude(amplitude)])[None].astype(np.float32)

k, p_err, votes = ra.predict_k(model, x, "cuda", tta=True, return_votes=True)  # any size; tiles above 256 x 256
unwrapped = psi + 2 * np.pi * k[0]
```

`ri.hybrid_k` builds the hybrid (network where the measured coherence is below the threshold, SNAPHU elsewhere);
`ra.trust_level` turns the error head and votes into trust levels, and `ra.trust_maps` adds closure for a stack of
pairs.

### Model availability

The released network (epoch 52 of the `advanced_v1` run) is hosted on Hugging Face as a private repository while
the work is under review, with its weights (`safetensors`), configuration, calibration and a self-contained
inference file that needs no `pyunwrap` installation. It will be made public after review; until then, contact
the authors for access. `ra.export_hf_release(run_dir, out_dir)` writes the same release folder from any training
run.

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_train_v1_advanced.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/01_train_v1_advanced.ipynb) | Trains the released model: calibrated simulator, exact-label augmentation, EMA weights; reports SNAPHU, the network, TTA and the hybrid on simulated tiles and the held-out Mexico City windows, with trust calibration |
| [`02_train_v2_advanced.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/02_train_v2_advanced.ipynb) | Fine-tunes with real data without labels (closure, SNAPHU anchor and self-consistency losses); checkpoint chosen on a separate selection window |
| [`03_out_of_domain_testbench.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/03_out_of_domain_testbench.ipynb) | Builds windows at Sentinel-1 sites never used in training (including Upper Silesia) and scores every model there |
| [`04_closure_correction.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/04_closure_correction.ipynb) | Fixes whole-cycle errors that triplet closure can prove, and tests the fix against exact truth |
| [`05_case_study_silesia.ipynb`](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/05_case_study_silesia.ipynb) | The Upper Silesia case study: closure by coherence, trust against closure, the deepest trough's time series and the figures above |

Run outputs go to `runs/` (not in git). Set `PYUNWRAP_SMOKE=1` for a short end-to-end check.

## The wider toolkit

The package also contains the first generation of tools the research grew from, still usable on their own:

- **Synthetic interferograms** ([`pyunwrap.synthetic`](https://github.com/EOCoreINT/pyunwrap/blob/main/pyunwrap/synthetic/generator.py)): Gaussian bowls, Okada
  faults, Mogi sources, topography, turbulent atmosphere, orbit ramps and decorrelation, with exact ground truth.
- **Real-data injection** ([`pyunwrap.data.real_injection`](https://github.com/EOCoreINT/pyunwrap/blob/main/pyunwrap/data/real_injection.py)): known deformation
  injected into a real wrapped stack, keeping real speckle and decorrelation.
- **Tiled inference and the classical hybrid** ([`pyunwrap.inference`](https://github.com/EOCoreINT/pyunwrap/tree/main/pyunwrap/inference/)): `PhaseUnwrapper`
  and `HybridUnwrapper` for GeoTIFF input, merging integer cycle maps, never the phase itself.
- **Analytics and reports** ([`pyunwrap.analytics`](https://github.com/EOCoreINT/pyunwrap/tree/main/pyunwrap/analytics/), [`pyunwrap.visualization`](https://github.com/EOCoreINT/pyunwrap/tree/main/pyunwrap/visualization/)):
  residues, Nyquist violations, uncertainty calibration, interactive maps and an HTML report.

> [!NOTE]
> Benchmarks in [`docs/experiments.md`](https://github.com/EOCoreINT/pyunwrap/blob/main/docs/experiments.md) come from that first generation and had no
> *no unwrapping* baseline. Their low-coherence conclusions are superseded by the results above.

## Documentation and tests

The documentation site is built with Sphinx (`docs/`) for [pyunwrap.readthedocs.io](https://pyunwrap.readthedocs.io).

```bash
pip install -e ".[docs]" && sphinx-build -b html docs docs/_build/html
pip install -e ".[dev]" && pytest -m "not slow"
```

## Citation

If `pyunwrap` is useful in your research, please cite the archived release:

```bibtex
@software{pyunwrap2026,
  title  = {pyunwrap: Physics-Informed Deep Learning for InSAR Phase Unwrapping},
  author = {Appiah Kubi, Samuel},
  year   = {2026},
  url    = {https://github.com/EOCoreINT/pyunwrap},
  doi    = {10.5281/zenodo.22209219}
}
```

A paper describing the real-data results is in preparation for IGARSS 2027.

## References

- Chen, C. W., & Zebker, H. A. (2001). Two-dimensional phase unwrapping with use of statistical models for cost
  functions in nonlinear optimization (SNAPHU). *JOSA A*, 18(2).
- Hogenson, K., et al. (2016). Hybrid Pluggable Processing Pipeline (HyP3): a cloud-based infrastructure for
  generic processing of SAR data. *AGU Fall Meeting*.
- Itoh, K. (1982). Analysis of the phase unwrapping algorithm. *Applied Optics*, 21(14).
- Berardino, P., Fornaro, G., Lanari, R., & Sansosti, E. (2002). A new algorithm for surface deformation
  monitoring based on small baseline differential SAR interferograms. *IEEE TGRS*, 40(11).
- Okada, Y. (1985). Surface deformation due to shear and tensile faults in a half-space. *BSSA*, 75(4).
- Mogi, K. (1958). Relations between the eruptions of various volcanoes and the deformations of the ground
  surfaces around them. *Bulletin of the Earthquake Research Institute*, 36.

## Contributing

Bug reports, documentation and improvements are welcome. See [`CONTRIBUTING.md`](https://github.com/EOCoreINT/pyunwrap/blob/main/CONTRIBUTING.md) for the
development setup and the design principles of the physics-critical modules.

## License

[MIT](https://github.com/EOCoreINT/pyunwrap/blob/main/LICENSE)
