# Glossary

**Ambiguity.** The whole number of cycles that is missing from the wrapped phase. Written {math}`k`.

**AmbiguityNet.** The network of pyunwrap. See [The network](../how-it-works/network.md).

**Amplitude.** The strength of the radar echo.

**Baseline, temporal.** The time between the two images of an interferogram. Not the same as a baseline in a comparison, such as *no
unwrapping*.

**C-band.** Radar waves of about 5.6 cm, used by Sentinel-1.

**Closure.** The sum of three interferograms between three dates, which should be zero. See [Closure](../how-it-works/closure.md).

**Coherence.** Similarity of two radar images, from 0 to 1.

**Coherence, measured.** Coherence estimated from the scatter of the wrapped phase with `ri.input_coherence`.

**Connected component.** An area that SNAPHU could unwrap as one piece.

**Cycle.** A change of phase by 2π. For Sentinel-1 it equals about 28 mm of motion in line of sight.

**Goldstein filter.** A filter that smooths an interferogram. Leave it off for the released model.

**HyP3.** The processing service of the Alaska Satellite Facility. It unwraps with SNAPHU.

**Hybrid.** The network where measured coherence is below 0.15, and SNAPHU elsewhere.

**Interferogram.** The phase difference between two radar images of the same place.

**Line of sight.** The direction between the satellite and the ground. InSAR measures motion along it.

**Looks.** The number of independent measurements averaged in a pixel. More looks give less noise and larger pixels.

**Mode offset.** The most common difference between two sets of cycles. It is removed before they are compared.

**Residue.** A point around which the wrapped phase does not add up to zero.

**SBAS.** A method that turns many interferograms with short baselines into a time series.

**SNAPHU.** The most used classical unwrapping program, by Chen and Zebker.

**Tile.** A square part of a scene, 256 × 256 pixels for the released model.

**Triplet.** Three interferograms between three dates.

**Trust level.** *Trusted*, *check* or *not trusted*. See [Trust levels](../guides/trust-levels.md).

**TTA.** Test-time augmentation: predicting several views of the same tile and combining them.

**Votes.** The share of the 16 views that agree with the final cycle.

**Wrapped phase.** Phase known only within one cycle, from −π to π.
