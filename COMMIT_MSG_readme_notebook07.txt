docs: rewrite README around honest evaluation; add staged-curriculum notebook and figures

Rewrite README.md, add four figures, and add the 07 advanced GPU notebook.
No library code under pyunwrap/ is changed.

Why
---
Re-checking the earlier benchmarks showed that the claim "the learned model
wins in low coherence" is matched, scene by scene, by a do-nothing predictor
(k = 0 everywhere). The benchmark had no trivial baseline, so those wins did
not show learning. The README, status section and hybrid-unwrapper rationale
are updated so they no longer rest on that claim.

README
------
- Withdraw the low-coherence claim; add a status banner at the top.
- New section "How we judge a model honestly":
  * the absolute cycle count is unobservable, so every score is computed
    after removing each tile's whole-cycle offset;
  * headline metric is skill = 1 - RMSE(model) / RMSE(do-nothing), with a
    per-stage oracle ceiling to read it against.
- Hybrid section: keep the router as a design option, add a warning that it
  is not a demonstrated advantage; mark docs/experiments.md and notebooks
  01-03 benchmark conclusions as superseded until re-run with a do-nothing
  baseline.
- New sections "Synthetic data engine" and "Staged curriculum training"
  (stage table, ambiguity budget max|k| <= 8, domain randomisation).
- Project status now reports the latest internal run (synthetic validation
  data, not a released checkpoint): skill about +55 % easy, +50 % moderate,
  0 % hard against ceilings of about 100 / 98 / 66 %; 77 % exact cycles vs
  56 % for do-nothing. States plainly that hard scenes are not learned and
  progress plateaued after about epoch 15.
- Fix the docs extra to name sphinx-rtd-theme (as in pyproject.toml), add a
  Python 3.14 forkserver / HDF5 tip, list notebook 07.

Figures (assets/, resized to 1600 px wide)
------------------------------------------
- fig_interferogram_gallery.png : bowl / Okada / Mogi / control, with truth
- fig_physics_identity.png      : re-wrap difference 8.9e-16 rad; captioned as
                                  self-consistency only, not accuracy
- fig_scene_anatomy.png         : how a composite training scene is built
- fig_curriculum_stages.png     : easy / moderate / hard in C and L band
Result figures from the earlier zero-skill run (full-scene outputs, hybrid
benchmark, sweeps, accuracy plots) are deliberately NOT included.

Notebook: notebooks/07_advanced_gpu_pipeline.ipynb (new)
--------------------------------------------------------
- Three-stage curriculum (easy from epoch 1, moderate 5, hard 10) with a
  per-stage scene profile and +-25 % parameter jitter.
- Fix: the "easy" tier barely wrapped (2 cm bowl; under one fringe at
  C-band, almost none in L-band), so it taught only k = 0. Bowls are now
  sized in fringes (easy 2-4, moderate 3-6), converted to metres per band.
  EASY_MIN_MAX_K = 1 rejects any easy scene with no full wrap. The
  learnability meter skips and counts flat scenes (flat_scenes column).
  GENERATOR_VERSION bumped to staged-v2 to invalidate cached data.
- Offset-invariant loss (target shifted by the whole-cycle difference of tile
  medians), plus a check cell asserting the loss is unchanged for targets
  k, k+5 and k-9.
- [skill] line at every validation, per stage, with do-nothing and ceiling
  baselines; best.pt selected by offset-corrected RMSE.
- EXPERIMENT switch ("full" | "easy_only") for a 40-epoch easy-only
  diagnostic, to separate "the model cannot fit simple scenes" from "mixing
  in hard data holds it back".
- Owner's map at the top: where each knob lives and what a healthy run looks
  like.

Measured effect of the data fix (24 validation scenes, same seeds)
-------------------------------------------------------------------
- Do-nothing exact-cycle share on easy / moderate: about 90 % -> about 48 %.
- Easy skill in training: +0 % before, about +55 % after.
- Maximum achievable skill over all stages: 69 % -> 80 %.

Known limitations (not addressed here)
--------------------------------------
- The model has not learned the hard stage (skill about 0 %, ceiling 66 %).
- Easy and moderate plateau near 55 % of a possible ~100 %.
- No validation on real Sentinel-1 data; the real-data injection pipeline
  has not been run on real data.
- docs/experiments.md and notebooks 01-03 still contain the superseded
  benchmark conclusions; a do-nothing column for the benchmark harness is
  still to be added.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ESfGwPfWQNL18FcGqKNTs8
