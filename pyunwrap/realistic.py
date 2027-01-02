"""
realistic_insar.py -- realistic training data, a gauge-invariant loss and regime metrics for pyunwrap.

Why this exists
---------------
The first pyunwrap models were trained on scenes that do not look like the interferograms they are
applied to, against a loss that asked for something a tile cannot know:

* noise: raw 4-look speckle at uniform coherence levels, while HyP3 / pygeofetch products are
  multilooked (e.g. 10 x 2 = 20 looks) and usually Goldstein-filtered, with decorrelation in
  spatial patches (fields, vegetation, water) next to coherent urban ground;
* labels: the absolute cycle count k. A 256-pixel tile cut from a larger scene carries no
  information about its absolute k, so an absolute-k MSE forces the network to guess a constant;
* the real-data injection module labels the real wrapped background as if it had no ambiguity, so
  every real fringe and every noise wrap becomes a false 2*pi jump in the label -- most of them in the
  low-coherence areas the model is meant to help with.

What this module does instead
-----------------------------
* A scene simulator (``simulate_tile``) with Mexico-City-like deformation (several subsidence bowls with
  flat bottoms and sharp edges, geological steps, optional Mogi sources), turbulent + stratified
  atmosphere and orbital ramps, a structured TRUE coherence map (land-cover patches with temporal
  decay, or a real coherence pattern re-scaled to a random level), decorrelated patches deliberately
  placed ON deforming ground (the use case) and on stable ground (the hallucination control),
  L-look complex speckle, and Goldstein filtering with pygeofetch's own filter.
* The model's coherence channel is MEASURED from the observed phase (``input_coherence``), exactly as it
  will be at inference, so there is no mismatch between a product's coherence layer and training.
* Labels are exact: k = round((phi_true - psi_observed) / 2 pi), phi_true = deformation + atmosphere + ramp.
* ``gauge_invariant_loss`` scores k only up to one constant per tile, plus k differences between
  neighbours, plus an error-probability head (``residue_prob`` = probability this pixel's cycle is wrong).
* ``tile_metrics`` reports the % of correct cycles (one offset per tile removed) in three strata:
  low coherence on moving ground (the target), low coherence on stable ground (must stay near zero:
  hallucination control), and high coherence (must not be worse than SNAPHU).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

WAVELENGTH_C_M = 0.05546576


# --------------------------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    size: int = 256  # tile edge, pixels
    pixel_m: float = 40.0  # pixel spacing (HyP3 INT40 / pygeofetch 40 m products)
    looks: int = 20  # equivalent looks of the product (HyP3 40 m: 10 x 2)
    goldstein_alpha: float | None = 0.5  # None = unfiltered product (pygeofetch raw interferograms)
    wavelength_m: float = WAVELENGTH_C_M
    intervals_days: tuple = (6, 12, 12, 12, 18, 24, 24, 36, 48)
    max_rate_m_yr: float = 0.45  # strongest LOS subsidence rate (Mexico City: ~0.35-0.40)
    p_stable: float = 0.15  # tiles with no deformation at all
    p_patch_on_defo: float = 0.7  # put a decorrelated patch on the moving ground
    p_patch_on_stable: float = 0.5  # and one on stable ground (hallucination control)
    atmo_std_rad: tuple = (0.2, 2.5)  # turbulent troposphere, std over the tile
    strat_rad: tuple = (0.0, 2.0)  # stratified troposphere, range over the relief
    ramp_rad: tuple = (0.0, 2.0)  # residual orbital ramp across the tile
    coherence_window: int = 5  # window of the measured (input) coherence
    low_coherence: float = 0.3  # TRUE coherence below this = "low coherence" stratum
    moving_rad: float = 1.0  # |deformation phase| above this (about 4.4 mm LOS) = "moving ground"
    stable_rad: float = 0.3  # |deformation phase| below this = "stable ground" stratum
    p_real_pattern: float = (
        0.5  # share of tiles using a real coherence/amplitude pattern (if given)
    )
    coherence_gain: float = (
        1.0  # multiplies the true coherence: set by `calibrate` against real crops
    )
    p_fast: float = 0.1  # share of bowls up to 1.5 m/yr (mining-like, dense fringes)
    noise_bank: str | None = (
        None  # .npy written by `build_noise_bank`: real noise + amplitude patches
    )
    p_real_noise: float = 0.0  # share of tiles whose noise is REAL noise from that bank

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------------- #
# random fields
# --------------------------------------------------------------------------------------------- #
def fractal_field(shape, beta, rng, cutoff_px=None):
    """Zero-mean, unit-std Gaussian field with power spectrum ~ k^-beta (beta 8/3 thin / 11/3 thick
    turbulent layer, ~4 for terrain). ``cutoff_px`` flattens the spectrum above that wavelength."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0 / max(h, w)
    if cutoff_px:
        k = np.maximum(k, 1.0 / cutoff_px)
    amp = k ** (-beta / 2.0)
    amp[0, 0] = 0.0
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    f = np.real(np.fft.ifft2(noise * amp))
    s = f.std()
    return (f - f.mean()) / (s if s > 0 else 1.0)


def _grid(cfg):
    n = cfg.size
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    return x * cfg.pixel_m, y * cfg.pixel_m


# --------------------------------------------------------------------------------------------- #
# deformation (LOS displacement rate, m/yr; positive = towards the satellite)
# --------------------------------------------------------------------------------------------- #
def deformation_rate(cfg, rng):
    """Mexico-City-like LOS rate field. Returns (rate m/yr, description)."""
    n = cfg.size
    X, Y = _grid(cfg)
    ext = n * cfg.pixel_m
    rate = np.zeros((n, n))
    parts = []
    if rng.random() < cfg.p_stable:
        return rate, ["stable"]
    for _ in range(int(rng.integers(1, 5))):  # subsidence bowls
        cx, cy = rng.uniform(0.0, 1.0, 2) * ext
        R = float(np.exp(rng.uniform(np.log(300.0), np.log(7000.0))))
        edge = R * rng.uniform(0.05, 0.6)  # sharp (lake-bed edge) .. smooth
        ell, th = rng.uniform(0.5, 1.0), rng.uniform(0, np.pi)
        xr = (X - cx) * np.cos(th) + (Y - cy) * np.sin(th)
        yr = (-(X - cx) * np.sin(th) + (Y - cy) * np.cos(th)) / ell
        r = np.hypot(xr, yr)
        top = 1.5 if rng.random() < cfg.p_fast else cfg.max_rate_m_yr
        peak = rng.uniform(0.01, top) * (-1 if rng.random() < 0.9 else 1)
        rate += peak / (1.0 + np.exp(np.clip((r - R) / edge, -50, 50)))
        parts.append(f"bowl R={R:.0f}m edge={edge:.0f}m {peak*1e3:.0f}mm/yr")
    if rng.random() < 0.3:  # geological boundary / fault step
        th = rng.uniform(0, np.pi)
        d = (X - rng.uniform(0, ext)) * np.cos(th) + (Y - rng.uniform(0, ext)) * np.sin(th)
        width = rng.uniform(40.0, 400.0)
        step = rng.uniform(0.02, 0.2) * rng.choice([-1, 1])
        rate += step * 0.5 * (1 + np.tanh(d / width))
        parts.append(f"step {step*1e3:.0f}mm/yr width={width:.0f}m")
    if rng.random() < 0.15:  # compact source (Mogi-like)
        cx, cy = rng.uniform(0.1, 0.9, 2) * ext
        depth = rng.uniform(300.0, 3000.0)
        r2 = (X - cx) ** 2 + (Y - cy) ** 2 + depth**2
        uz = depth / r2**1.5
        uz = uz / uz.max() * rng.uniform(0.02, 0.3) * rng.choice([-1, 1])
        rate += uz
        parts.append(f"mogi depth={depth:.0f}m")
    return rate, parts


# --------------------------------------------------------------------------------------------- #
# coherence (TRUE) and amplitude
# --------------------------------------------------------------------------------------------- #
def landcover_coherence(cfg, rng, dt_days):
    """Patchy true coherence: coherent urban ground, decorrelating vegetation/fields, near-zero water."""
    n = cfg.size
    lc = fractal_field((n, n), rng.uniform(2.5, 4.0), rng)
    u = rng.uniform(0.0, 1.0)  # how urban the tile is
    q = np.quantile(lc, [1 - u, min(1.0, 1 - u + rng.uniform(0.1, 0.4))])
    urban = lc >= q[0]
    water = lc < np.quantile(lc, rng.uniform(0.0, 0.08))
    tau_veg = rng.uniform(10.0, 60.0)  # vegetation decorrelation time (days)
    g_urban = rng.uniform(0.55, 0.95)
    g_veg = rng.uniform(0.15, 0.6) * np.exp(-dt_days / tau_veg) + 0.03
    g = np.where(urban, g_urban, g_veg)
    g = np.where(water, rng.uniform(0.0, 0.05), g)
    g = g * (1 + 0.15 * fractal_field((n, n), 2.0, rng))  # small-scale texture
    g = gaussian_filter(g, rng.uniform(0.5, 2.0))
    return np.clip(g, 0.0, 0.98)


def rescale_pattern(pattern, rng):
    """Keep a real coherence map's spatial structure, re-draw its level: rank -> Beta quantiles."""
    flat = pattern.ravel()
    ranks = np.argsort(np.argsort(flat)).astype(np.float64) / max(flat.size - 1, 1)
    mean = rng.uniform(0.15, 0.75)
    conc = rng.uniform(2.0, 8.0)
    from scipy.stats import beta as _beta

    g = _beta.ppf(np.clip(ranks, 1e-4, 1 - 1e-4), mean * conc, (1 - mean) * conc)
    return np.clip(g.reshape(pattern.shape), 0.0, 0.98)


def add_patches(g, rate_phase, cfg, rng):
    """Decorrelated patches (fields, vegetation, construction): one on moving ground, one on stable."""
    n = cfg.size
    Y, X = np.mgrid[0:n, 0:n]

    def patch(cy, cx):
        a, b = rng.uniform(6, 60, 2)
        th = rng.uniform(0, np.pi)
        xr = (X - cx) * np.cos(th) + (Y - cy) * np.sin(th)
        yr = -(X - cx) * np.sin(th) + (Y - cy) * np.cos(th)
        if rng.random() < 0.5:  # field (rectangle) or blob (ellipse)
            m = (np.abs(xr) < a) & (np.abs(yr) < b)
        else:
            m = (xr / a) ** 2 + (yr / b) ** 2 < 1
        return m

    moving = np.abs(rate_phase) > cfg.moving_rad
    stable = np.abs(rate_phase) < cfg.stable_rad
    out = g.copy()
    for want, p, nmax in ((moving, cfg.p_patch_on_defo, 3), (stable, cfg.p_patch_on_stable, 2)):
        if want.any() and rng.random() < p:
            where = np.argwhere(want)
            for _ in range(int(rng.integers(1, nmax + 1))):
                cy, cx = where[int(rng.integers(0, len(where)))]
                out = np.where(patch(cy, cx), rng.uniform(0.0, 0.2), out)
    return gaussian_filter(out, 0.7)


def simulate_amplitude(g, rng):
    """Backscatter amplitude: bright where coherent (urban), dark where water, with speckle texture."""
    base = np.exp(1.5 * gaussian_filter(rng.normal(size=g.shape), 1.5) + 2.0 * g)
    return base * rng.gamma(4.0, 0.25, size=g.shape)


# --------------------------------------------------------------------------------------------- #
# observation: L-look speckle + Goldstein, measured coherence
# --------------------------------------------------------------------------------------------- #
def multilook_interferogram(phase, gamma, amplitude, looks, rng):
    """Mean of `looks` correlated complex speckle products with coherence `gamma`, times exp(i phase)."""
    shp = (looks,) + phase.shape
    a = (rng.normal(size=shp) + 1j * rng.normal(size=shp)) / np.sqrt(2)
    b = (rng.normal(size=shp) + 1j * rng.normal(size=shp)) / np.sqrt(2)
    g = np.clip(gamma, 0.0, 0.999)[None]
    s2 = g * a + np.sqrt(1 - g**2) * b
    ifg = np.mean(a * np.conj(s2), axis=0)
    return (amplitude * ifg * np.exp(1j * phase)).astype(np.complex64)


def goldstein(ifg, alpha):
    """Goldstein filter as used in pygeofetch (same code path as its interferogram chain)."""
    from pygeofetch.insar.unwrap import goldstein_filter

    return goldstein_filter(ifg, alpha=alpha)


def input_coherence(wrapped, window=5, looks=20, valid=None):
    """Coherence MEASURED from the phase scatter in a window (debiased resultant length -> Cramer-Rao).
    This is the model's coherence channel at training AND inference: use the same function on real
    products instead of their coherence layer (HyP3's corr layer is computed after filtering)."""
    v = np.ones(wrapped.shape, bool) if valid is None else valid
    z = np.where(v, np.exp(1j * np.nan_to_num(wrapped)), 0)
    n = uniform_filter(v.astype(float), window) * window**2
    zr = uniform_filter(z.real, window) * window**2
    zi = uniform_filter(z.imag, window) * window**2
    nn = np.maximum(n, 2.0)
    r2 = (zr**2 + zi**2) / nn**2
    r2 = np.clip((nn * r2 - 1.0) / (nn - 1.0), 1e-6, 1.0)  # remove the small-sample bias
    var = np.clip(-np.log(r2), 0.0, None)  # wrapped-normal phase variance
    g = 1.0 / np.sqrt(1.0 + 2.0 * looks * var)
    return np.where(v, g, 0.0).astype(np.float32)


def normalize_amplitude(amplitude):
    """pyunwrap's own amplitude normalisation (log, 1-99 percentile), as PhaseUnwrapper applies at inference."""
    from pyunwrap.data.preprocessing import normalize_amplitude as _norm

    return _norm(np.asarray(amplitude, dtype=np.float64)).astype(np.float32)


def wrap(p):
    return np.angle(np.exp(1j * p))


# --------------------------------------------------------------------------------------------- #
# one training tile
# --------------------------------------------------------------------------------------------- #
def simulate_tile(cfg: SimConfig, seed: int, patterns=None):
    """One realistic tile. Returns a dict of float32 arrays plus a metadata dict.
    Keys: wrapped (rad), coherence (measured, model input), amplitude (normalized), true_unwrapped (rad),
    true_coherence, defo_phase (rad), and uint8 masks low_moving / low_stable / high."""
    rng = np.random.default_rng(seed)
    n = cfg.size
    dt = float(rng.choice(cfg.intervals_days))
    rate, parts = deformation_rate(cfg, rng)
    defo_phase = -4 * np.pi / cfg.wavelength_m * rate * dt / 365.25
    # atmosphere: turbulence + stratified (on a synthetic relief) + orbital ramp
    atmo = rng.uniform(*cfg.atmo_std_rad) * fractal_field((n, n), rng.choice([8 / 3, 11 / 3]), rng)
    relief = fractal_field((n, n), 4.0, rng)
    strat = rng.uniform(*cfg.strat_rad) * (relief - relief.min()) / max(np.ptp(relief), 1e-9)
    yy, xx = np.mgrid[0:n, 0:n] / n
    th = rng.uniform(0, 2 * np.pi)
    ramp = rng.uniform(*cfg.ramp_rad) * (np.cos(th) * xx + np.sin(th) * yy)
    phi_true = defo_phase + atmo + strat + ramp
    phi_true = phi_true - np.median(phi_true)

    # real-noise transplant: observed = wrap(simulated signal + real noise from a product outside the test area)
    if (
        cfg.noise_bank
        and rng.random() < cfg.p_real_noise
        and min(_noise_bank(cfg.noise_bank).shape[-2:]) >= cfg.size
    ):
        return _real_noise_tile(cfg, rng, seed, dt, parts, defo_phase, phi_true)

    # true coherence + amplitude: real pattern (re-levelled) or land-cover simulation
    use_real = patterns is not None and len(patterns) > 0 and rng.random() < cfg.p_real_pattern
    if use_real:
        pc, pa = patterns[int(rng.integers(0, len(patterns)))]
        r0 = int(rng.integers(0, pc.shape[0] - n + 1))
        c0 = int(rng.integers(0, pc.shape[1] - n + 1))
        pc, pa = pc[r0 : r0 + n, c0 : c0 + n], pa[r0 : r0 + n, c0 : c0 + n]
        k = int(rng.integers(0, 4))
        pc, pa = np.rot90(pc, k), np.rot90(pa, k)
        gamma = rescale_pattern(pc, rng)
        amp = np.where(np.isfinite(pa) & (pa > 0), pa, np.nanmedian(pa))
    else:
        gamma = landcover_coherence(cfg, rng, dt)
        amp = None
    gamma = add_patches(gamma, defo_phase, cfg, rng)
    gamma = np.clip(gamma * cfg.coherence_gain, 0.0, 0.98)
    if amp is None:
        amp = simulate_amplitude(gamma, rng)

    ifg = multilook_interferogram(phi_true, gamma, amp, cfg.looks, rng)
    if cfg.goldstein_alpha:
        ifg = goldstein(ifg, cfg.goldstein_alpha)
    psi = np.angle(ifg)
    coh_in = input_coherence(psi, cfg.coherence_window, cfg.looks)

    low = gamma < cfg.low_coherence
    moving = np.abs(defo_phase) > cfg.moving_rad  # deformation is zero away from its sources
    stable = np.abs(defo_phase) < cfg.stable_rad
    out = {
        "wrapped": psi.astype(np.float32),
        "coherence": coh_in,
        "amplitude": normalize_amplitude(amp),
        "true_unwrapped": phi_true.astype(np.float32),
        "true_coherence": gamma.astype(np.float32),
        "defo_phase": defo_phase.astype(np.float32),
        "low_moving": (low & moving).astype(np.uint8),
        "low_stable": (low & stable).astype(np.uint8),
        "high": (gamma >= 0.5).astype(np.uint8),
    }
    meta = {
        "seed": int(seed),
        "dt_days": dt,
        "parts": "; ".join(parts),
        "real_pattern": bool(use_real),
        "real_noise": False,
        "max_defo_cycles": float(np.ptp(defo_phase) / (2 * np.pi)),
    }
    return out, meta


_BANK = {}


def _noise_bank(path):
    if path not in _BANK:
        _BANK[path] = np.load(path, mmap_mode="r")  # (N, 2, H, W) float16: noise, log amplitude
    return _BANK[path]


def _real_noise_tile(cfg, rng, seed, dt, parts, defo_phase, phi_true):
    bank = _noise_bank(cfg.noise_bank)
    i = int(rng.integers(0, bank.shape[0]))
    n = cfg.size
    noise = np.asarray(bank[i, 0], np.float64)
    logamp = np.asarray(bank[i, 1], np.float64)
    if noise.shape != (n, n):
        r0 = int(rng.integers(0, noise.shape[0] - n + 1))
        c0 = int(rng.integers(0, noise.shape[1] - n + 1))
        noise, logamp = noise[r0 : r0 + n, c0 : c0 + n], logamp[r0 : r0 + n, c0 : c0 + n]
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    noise, logamp = np.rot90(noise, k), np.rot90(logamp, k)
    if flip:
        noise, logamp = noise[:, ::-1], logamp[:, ::-1]
    psi = wrap(phi_true + noise)
    coh_in = input_coherence(psi, cfg.coherence_window, cfg.looks)
    gamma = input_coherence(noise, 9, cfg.looks)  # proxy for the true coherence: the noise alone
    low = gamma < cfg.low_coherence
    out = {
        "wrapped": psi.astype(np.float32),
        "coherence": coh_in,
        "amplitude": normalize_amplitude(np.exp(logamp)),
        "true_unwrapped": phi_true.astype(np.float32),
        "true_coherence": gamma.astype(np.float32),
        "defo_phase": defo_phase.astype(np.float32),
        "low_moving": (low & (np.abs(defo_phase) > cfg.moving_rad)).astype(np.uint8),
        "low_stable": (low & (np.abs(defo_phase) < cfg.stable_rad)).astype(np.uint8),
        "high": (gamma >= 0.5).astype(np.uint8),
    }
    meta = {
        "seed": int(seed),
        "dt_days": dt,
        "parts": "; ".join(parts),
        "real_pattern": True,
        "real_noise": True,
        "max_defo_cycles": float(np.ptp(defo_phase) / (2 * np.pi)),
    }
    return out, meta


def true_k(true_unwrapped, wrapped):
    return np.round((true_unwrapped - wrapped) / (2 * np.pi))


# --------------------------------------------------------------------------------------------- #
# storage + dataset
# --------------------------------------------------------------------------------------------- #
FLOAT_KEYS = ("wrapped", "coherence", "amplitude", "true_unwrapped", "true_coherence", "defo_phase")
MASK_KEYS = ("low_moving", "low_stable", "high")


_W = {}


def _init_sim_worker(cfg_dict, patterns):
    """Runs once per worker process: the config and the patterns are sent ONCE, not with every tile."""
    _W["cfg"] = SimConfig(**cfg_dict)
    _W["patterns"] = patterns


def _sim_seed(seed):
    return simulate_tile(_W["cfg"], int(seed), _W["patterns"])


def dataset_meta(path):
    """Per-tile metadata of a dataset file (new files: 'meta_json' dataset; older files: the 'meta' attribute)."""
    import json

    import h5py

    with h5py.File(path, "r") as f:
        if "meta_json" in f:
            return [json.loads(x) for x in f["meta_json"].asstr()[:]]
        return json.loads(f.attrs["meta"])


def _write_shard(shard, tiles, metas, cfg, b0):
    """One batch -> one small HDF5 file, written under a temporary name and renamed when complete."""
    import json

    import h5py

    tmp = shard.with_suffix(".tmp.h5")
    s = cfg.size
    with h5py.File(tmp, "w") as f:
        for k in FLOAT_KEYS + MASK_KEYS:
            f.create_dataset(
                k, data=np.stack([t[k] for t in tiles]), chunks=(1, s, s), compression="lzf"
            )
        f.create_dataset(
            "meta_json",
            data=[json.dumps(m) for m in metas],
            dtype=__import__("h5py").string_dtype(),
        )
        f.attrs["first_index"] = b0
        f.attrs["count"] = len(tiles)
        f.attrs["complete"] = True
    tmp.replace(shard)


def write_dataset(
    path, cfg: SimConfig, seeds, patterns=None, processes=None, progress=True, batch=256
):
    """Simulate tiles for `seeds` in parallel, `batch` tiles at a time, with bounded memory and crash safety.

    * Memory: the workers receive the config and the patterns once (pool initializer); at most `batch` tiles
      are held in memory; each batch is written before the next one starts.
    * Crash safety: every batch is its own file `<name>_shards/shard_XXXXXXX.h5`, written under a temporary
      name and renamed when complete, so a crash (or a full RAM / killed kernel) loses at most one batch.
      Rerunning continues with the first missing shard.
    * Result: `<name>.h5` is a small HDF5 file whose datasets are *virtual*, stitched from the shards without
      copying; it reads exactly like a normal file (keep the `_shards` folder next to it)."""
    import json
    import multiprocessing as mp
    import shutil
    import time

    import h5py

    path = Path(path)
    seeds = [int(x) for x in seeds]
    n, s = len(seeds), cfg.size
    if path.exists():
        try:
            with h5py.File(path, "r") as f:
                if (
                    f.attrs.get("complete", False)
                    and int(f.attrs["n"]) == n
                    and f["wrapped"][n - 1].size
                ):
                    return path
        except (OSError, KeyError):
            pass
        path.unlink()
    sdir = path.with_name(path.stem + "_shards")
    manifest = {
        "config": cfg.as_dict(),
        "n": n,
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "batch": batch,
    }
    mfile = sdir / "manifest.json"
    mtext = json.dumps(manifest, sort_keys=True)
    if sdir.exists() and (not mfile.exists() or mfile.read_text() != mtext):
        shutil.rmtree(sdir)  # different settings: start again
    sdir.mkdir(parents=True, exist_ok=True)
    mfile.write_text(mtext)
    for t in sdir.glob("*.tmp.h5"):
        t.unlink()  # an interrupted batch
    starts = list(range(0, n, batch))
    shard_of = {b0: sdir / f"shard_{b0:07d}.h5" for b0 in starts}
    todo = [b0 for b0 in starts if not shard_of[b0].exists()]
    if progress and len(todo) < len(starts):
        print(
            f"  {path.name}: resuming, {len(starts) - len(todo)}/{len(starts)} batches already on disk",
            flush=True,
        )
    t0 = time.time()
    made = 0
    if todo:
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes,
            initializer=_init_sim_worker,
            initargs=(cfg.as_dict(), patterns),
            maxtasksperchild=500,
        ) as pool:
            for b0 in todo:
                chunk = seeds[b0 : b0 + batch]
                tiles, metas = [], []
                for tile, meta in pool.imap(_sim_seed, chunk, chunksize=2):
                    tiles.append(tile)
                    metas.append(meta)
                _write_shard(shard_of[b0], tiles, metas, cfg, b0)
                del tiles, metas
                made += len(chunk)
                if progress:
                    left = sum(min(batch, n - b) for b in todo) - made
                    print(
                        f"  {path.name}: {n - left}/{n} tiles ({time.time() - t0:.0f} s, "
                        f"~{left / max(made / max(time.time() - t0, 1e-9), 1e-9) / 60:.1f} min left)",
                        flush=True,
                    )
    # stitch: virtual datasets over the shards (relative paths, so the folder can be moved as a whole)
    tmp = path.with_suffix(".tmp.h5")
    metas = []
    with h5py.File(tmp, "w", libver="latest") as f:
        for k in FLOAT_KEYS + MASK_KEYS:
            dt = "float32" if k in FLOAT_KEYS else "uint8"
            layout = h5py.VirtualLayout(shape=(n, s, s), dtype=dt)
            for b0 in starts:
                m = min(batch, n - b0)
                layout[b0 : b0 + m] = h5py.VirtualSource(
                    f"{sdir.name}/{shard_of[b0].name}", k, shape=(m, s, s)
                )
            f.create_virtual_dataset(k, layout, fillvalue=0)
        for b0 in starts:
            with h5py.File(shard_of[b0], "r") as g:
                metas.extend(g["meta_json"].asstr()[:])
        f.create_dataset("meta_json", data=metas, dtype=h5py.string_dtype())
        f.attrs["config"] = json.dumps(cfg.as_dict())
        f.attrs["n"] = n
        f.attrs["complete"] = True
        f.attrs["shards"] = sdir.name
    tmp.replace(path)
    return path


def worker_init(worker_id):
    """DataLoader worker_init_fn: a different augmentation stream per worker and epoch.
    Lives in this module (not the notebook) so it can be pickled: Python 3.14 starts DataLoader
    workers with 'forkserver', which re-imports functions by name and cannot see notebook globals.
    """
    import torch

    info = torch.utils.data.get_worker_info()
    info.dataset._rng = np.random.default_rng(info.seed % 2**32)


class TileDataset:
    """torch Dataset over a file written by `write_dataset`; dihedral augmentation on request."""

    def __init__(self, path, augment=False, seed=0):
        import h5py

        self.path, self.augment = str(path), augment
        with h5py.File(self.path, "r") as f:
            self.n = int(f.attrs["n"])
        self._f = None
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import h5py
        import torch

        if self._f is None:
            self._f = h5py.File(self.path, "r")
        f = self._f
        a = {k: np.asarray(f[k][i]) for k in FLOAT_KEYS + MASK_KEYS}
        if self.augment:
            k = int(self._rng.integers(0, 4))
            flip = bool(self._rng.integers(0, 2))
            for key, val in a.items():
                v = np.rot90(val, k)
                a[key] = np.ascontiguousarray(v[:, ::-1] if flip else v)
        x = np.stack([a["wrapped"] / np.pi, a["coherence"], a["amplitude"]]).astype(np.float32)
        kt = true_k(a["true_unwrapped"], a["wrapped"]).astype(np.float32)
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
        return {
            "x": t(x),
            "k_true": t(kt[None]),
            "low_moving": t(a["low_moving"][None]),
            "low_stable": t(a["low_stable"][None]),
            "high": t(a["high"][None]),
        }


# --------------------------------------------------------------------------------------------- #
# loss + metrics
# --------------------------------------------------------------------------------------------- #
def gauge_invariant_loss(out, k_true, w_grad=0.5, w_err=0.2, w_center=1e-3, delta=0.5):
    """Loss on k up to one constant per tile.
    - Huber on (k_continuous - k_true) minus its per-tile mean: the absolute cycle number is not
      observable from a tile, so only the shape of k is scored;
    - L1 on neighbour differences of k (sharp, correctly placed cycle jumps);
    - BCE of residue_prob against "this pixel's cycle is wrong" (offset removed) -> a confidence map;
    - a tiny penalty that keeps the per-tile mean of k near 0 (the gauge is otherwise free)."""
    import torch
    import torch.nn.functional as F

    kc = out.k_continuous
    e = kc - k_true
    e_c = e - e.mean(dim=(2, 3), keepdim=True)
    l_amb = F.huber_loss(e_c, torch.zeros_like(e_c), delta=delta)
    dkx = (kc[..., :, 1:] - kc[..., :, :-1]) - (k_true[..., :, 1:] - k_true[..., :, :-1])
    dky = (kc[..., 1:, :] - kc[..., :-1, :]) - (k_true[..., 1:, :] - k_true[..., :-1, :])
    l_grad = dkx.abs().mean() + dky.abs().mean()
    with torch.no_grad():
        err_round = torch.round(e)
        off = err_round.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        wrong = (torch.round(kc) - k_true - off).abs() > 0.5
    rp = out.residue_prob.clamp(1e-4, 1 - 1e-4)
    l_err = F.binary_cross_entropy(rp, wrong.float())
    l_center = kc.mean(dim=(2, 3)).pow(2).mean()
    total = l_amb + w_grad * l_grad + w_err * l_err + w_center * l_center
    return total, {
        "amb": float(l_amb.detach()),
        "grad": float(l_grad.detach()),
        "err": float(l_err.detach()),
    }


def mode_offset(diff):
    d = np.round(diff[np.isfinite(diff)]).astype(np.int64)
    if d.size == 0:
        return 0
    lo = int(d.min())
    return int(np.bincount(d - lo).argmax()) + lo


def tile_metrics(k_pred, k_true, masks):
    """% correct cycles after removing one offset per tile (the most common difference over the tile),
    overall and in each mask. Returns {name: (n_correct, n_pixels)}."""
    off = mode_offset(k_pred - k_true)
    ok = np.abs(np.round(k_pred) - k_true - off) < 0.5
    res = {"all": (int(ok.sum()), int(ok.size))}
    for name, m in masks.items():
        m = m.astype(bool)
        res[name] = (int(ok[m].sum()), int(m.sum()))
    return res


def hybrid_k(k_model, k_snaphu, coh_in, threshold, err_prob=None, err_threshold=0.5):
    """Model where the measured coherence is below `threshold` (and, if given, the model is confident),
    SNAPHU elsewhere; the model's k is first shifted by the most common difference to SNAPHU on the
    pixels SNAPHU keeps."""
    use_model = coh_in < threshold
    if err_prob is not None:
        use_model &= err_prob < err_threshold
    keep = ~use_model
    off = mode_offset((k_snaphu - k_model)[keep]) if keep.any() else 0
    return np.where(use_model, k_model + off, k_snaphu)


# --------------------------------------------------------------------------------------------- #
# SNAPHU through pygeofetch (unchanged pygeofetch)
# --------------------------------------------------------------------------------------------- #
SNAPHU_DEFAULT_NCORRLOOKS = 23.8


def coherence_in_looks(gamma, looks_from, looks_to):
    g = np.clip(np.nan_to_num(gamma), 1e-3, 0.999)
    var = (1 - g**2) / (2 * looks_from * g**2)
    return np.sqrt(1 / (1 + 2 * looks_to * var)).astype(np.float32)


def snaphu_unwrap(wrapped, coherence, amplitude=None, nlooks=20.0, cost="smooth"):
    """SNAPHU via pygeofetch: the snaphu package if installed, else the snaphu executable. pygeofetch's
    executable path does not pass the looks (SNAPHU then assumes 23.8), so the coherence is converted to
    the 23.8-look coherence with the same phase noise -- identical cycles to the package (checked).
    """
    import importlib.util

    from pygeofetch.insar.unwrap import PhaseUnwrapper as _PU

    amp = np.ones_like(wrapped) if amplitude is None else amplitude
    igram = (amp * np.exp(1j * wrapped)).astype(np.complex64)
    corr = np.clip(np.nan_to_num(coherence), 0, 1).astype(np.float32)
    if importlib.util.find_spec("snaphu") is None:
        corr = np.where(
            corr > 0, coherence_in_looks(corr, nlooks, SNAPHU_DEFAULT_NCORRLOOKS), 0
        ).astype(np.float32)
    unw, cc = _PU(cost_mode=cost, init_method="mcf").unwrap(igram, corr, nlooks=nlooks)
    return np.asarray(unw, np.float64), np.asarray(cc)


# --------------------------------------------------------------------------------------------- #
# calibration against real products
# --------------------------------------------------------------------------------------------- #
CAL_WINDOWS = (3, 5, 9)
CAL_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def texture_stats(wrapped, valid=None, looks=20):
    """Quantiles of the measured coherence at three window sizes: the level says how noisy the phase
    is, the change with window size says how spatially correlated the noise is (filtering)."""
    v = np.ones(wrapped.shape, bool) if valid is None else valid
    inner = v.copy()
    inner[:8], inner[-8:], inner[:, :8], inner[:, -8:] = False, False, False, False
    out = []
    for w in CAL_WINDOWS:
        c = input_coherence(wrapped, w, looks, v)[inner]
        out.extend(np.quantile(c, CAL_QUANTILES))
    return np.array(out)


def calibrate(
    real_wrapped,
    cfg: SimConfig,
    alphas=(None, 0.3, 0.5, 0.7, 0.9),
    gains=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0),
    n_tiles=24,
    seed=999_000,
    verbose=True,
):
    """Pick the Goldstein strength and the coherence gain whose simulated phase texture matches the real
    products best (squared difference of `texture_stats`). `real_wrapped`: list of (wrapped, valid).
    """
    target = np.mean([texture_stats(w, v, cfg.looks) for w, v in real_wrapped], axis=0)
    best = None
    rows = []
    for a in alphas:
        for g in gains:
            c = SimConfig(**{**cfg.as_dict(), "goldstein_alpha": a, "coherence_gain": g})
            stats = np.mean(
                [
                    texture_stats(simulate_tile(c, seed + i)[0]["wrapped"], None, cfg.looks)
                    for i in range(n_tiles)
                ],
                axis=0,
            )
            err = float(np.sqrt(np.mean((stats - target) ** 2)))
            rows.append({"goldstein_alpha": a, "coherence_gain": g, "rms_quantile_error": err})
            if best is None or err < best[0]:
                best = (err, a, g)
            if verbose:
                print(f"  alpha={a}, gain={g}: rms quantile error {err:.3f}", flush=True)
    return {
        "goldstein_alpha": best[1],
        "coherence_gain": best[2],
        "rms_quantile_error": best[0],
        "target_stats": target.tolist(),
        "grid": rows,
    }


# --------------------------------------------------------------------------------------------- #
# real patterns
# --------------------------------------------------------------------------------------------- #
def real_wrapped_from_pyunwrap_inputs(input_dir):
    """(wrapped, valid) of every pair crop written by the evaluation notebook (inputs/<pair>/)."""
    import rasterio

    out = []
    for d in sorted(Path(input_dir).glob("*/")):
        if (d / "wrapped.tif").exists() and (d / "extra.npz").exists():
            with rasterio.open(d / "wrapped.tif") as src:
                w = src.read(1).astype(np.float64)
            out.append((w, np.load(d / "extra.npz")["valid"].astype(bool)))
    return out


def patterns_from_pyunwrap_inputs(input_dir, min_size=256):
    """(coherence, amplitude) patterns from the evaluation notebook's per-pair crops
    (results/pyunwrap/inputs/<pair>/extra.npz + amplitude.tif). The coherence is HyP3's corr layer:
    biased high by filtering, but its spatial STRUCTURE is real -- `rescale_pattern` re-draws the level.
    """
    import rasterio

    out = []
    for d in sorted(Path(input_dir).glob("*/")):
        if not (d / "extra.npz").exists() or not (d / "amplitude.tif").exists():
            continue
        ex = np.load(d / "extra.npz")
        c = np.where(ex["valid"], ex["coh_product"], np.nan)
        with rasterio.open(d / "amplitude.tif") as src:
            a = src.read(1).astype(np.float64)
        if min(c.shape) >= min_size and np.isfinite(c).mean() > 0.95:
            c = np.where(np.isfinite(c), c, np.nanmedian(c))
            out.append((c.astype(np.float32), a.astype(np.float32)))
    return out


# ============================================================================================= #
# REAL DATA: windows from HyP3 products outside the test area, real noise, triplet fine-tuning
# ============================================================================================= #
import re as _re

_DATE_RE = _re.compile(r"_(\d{8})_(\d{8})_")
HYP3_LAYERS = {
    "wrapped": "wrapped_phase",
    "corr": "corr",
    "amp": "amp",
    "unw": "unw_phase",
    "cc": "conncomp",
}


def hyp3_products(hyp3_dir, prefix=""):
    """HyP3 interferogram products under `hyp3_dir` (folders starting with `prefix`), sorted by dates."""
    from datetime import datetime

    out = []
    for folder in sorted(Path(hyp3_dir).glob(f"{prefix}*")):
        if not folder.is_dir():
            continue
        files = {}
        for key, suf in HYP3_LAYERS.items():
            f = sorted(folder.rglob(f"*_{suf}.tif"))
            files[key] = f[0] if f else None
        if files["wrapped"] is None:
            continue
        m = _DATE_RE.search(files["wrapped"].name)
        if not m:
            continue
        d1, d2 = (datetime.strptime(x, "%Y%m%d").date() for x in m.groups())
        out.append({"folder": folder, "d1": d1, "d2": d2, "files": files})
    return sorted(out, key=lambda p: (p["d1"], p["d2"]))


def triplets_of(pairs):
    """Index triplets (ab, bc, ac) among a list of (d1, d2) pairs."""
    idx = {p: i for i, p in enumerate(pairs)}
    return [
        (idx[(a, b)], idx[(b, c)], idx[(a, c)])
        for (a, b) in pairs
        for (b2, c) in pairs
        if b2 == b and (a, c) in idx
    ]


def _bbox_to_crs(bbox_lonlat, crs, margin_deg):
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lo, la, hi, ha = bbox_lonlat
    xs, ys = t.transform(
        [lo - margin_deg, hi + margin_deg, lo - margin_deg, hi + margin_deg],
        [la - margin_deg, la - margin_deg, ha + margin_deg, ha + margin_deg],
    )
    return min(xs), min(ys), max(xs), max(ys)


def extract_real_windows(
    products,
    out_dir,
    exclude_bbox_lonlat,
    margin_deg=0.02,
    size=256,
    max_windows=120,
    min_valid=0.9,
    seed=0,
    verbose=True,
    include_bounds_crs=None,
):
    """Cut `size` x `size` windows, common to ALL products, that do not touch the test area (bbox + margin).
    One .npz per window: wrapped phase (int16, all pairs), log amplitude (float16), the k of HyP3's own SNAPHU
    (int8; -128 where it is unreliable), the pair dates and the window bounds. Resumable.
    exclude_bbox_lonlat=None: no area is excluded (a whole held-out site).
    include_bounds_crs=(left, bottom, right, top) in the products' CRS: windows only INSIDE it, tiled from its
    corner (e.g. the paper's test area, which the training windows were kept out of)."""
    import json

    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = sorted(out_dir.glob("win_*.npz"))
    if (out_dir / "windows.json").exists():
        return done, json.loads((out_dir / "windows.json").read_text())
    srcs = [rasterio.open(p["files"]["wrapped"]) for p in products]
    crs = srcs[0].crs
    res = abs(srcs[0].transform.a)
    left = max(s.bounds.left for s in srcs)
    right = min(s.bounds.right for s in srcs)
    bottom = max(s.bounds.bottom for s in srcs)
    top = min(s.bounds.top for s in srcs)
    if include_bounds_crs is not None:
        left, bottom = max(left, include_bounds_crs[0]), max(bottom, include_bounds_crs[1])
        right, top = min(right, include_bounds_crs[2]), min(top, include_bounds_crs[3])
    # snap to the first product's pixel grid
    t0 = srcs[0].transform
    left = t0.c + math.ceil((left - t0.c) / res) * res
    top = t0.f - math.ceil((t0.f - top) / res) * res
    ex = (
        _bbox_to_crs(exclude_bbox_lonlat, crs, margin_deg)
        if exclude_bbox_lonlat is not None
        else None
    )
    w_m = size * res
    cands = []
    y = top
    while y - w_m >= bottom:
        x = left
        while x + w_m <= right:
            touches = ex is not None and not (
                x + w_m <= ex[0] or x >= ex[2] or y - w_m >= ex[3] or y <= ex[1]
            )
            if not touches:
                cands.append((x, y))
            x += w_m
        y -= w_m
    rng = np.random.default_rng(seed)
    rng.shuffle(cands)
    pairs = [(p["d1"].isoformat(), p["d2"].isoformat()) for p in products]
    kept = []
    for x, y in cands:
        if len(kept) >= max_windows:
            break
        tr = from_origin(x, y, res, res)

        def read(path, resampling=Resampling.nearest, dtype="float32", tr=tr):
            with (
                rasterio.open(path) as s,
                WarpedVRT(
                    s,
                    crs=crs,
                    transform=tr,
                    width=size,
                    height=size,
                    resampling=resampling,
                    nodata=np.nan if dtype == "float32" else 0,
                ) as v,
            ):
                return v.read(1).astype(dtype)

        psi, amp, kh, ok = [], [], [], True
        for p in products:
            w = read(p["files"]["wrapped"])
            valid = np.isfinite(w) & (w != 0)
            if valid.mean() < min_valid:
                ok = False
                break
            a = read(p["files"]["amp"]) if p["files"]["amp"] else np.ones_like(w)
            a = np.where(np.isfinite(a) & (a > 0), a, np.nan)
            a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 1.0)
            k = np.full(w.shape, -128, np.int8)
            if p["files"]["unw"] is not None:
                u = read(p["files"]["unw"])
                cc = read(p["files"]["cc"]) if p["files"]["cc"] else np.ones_like(u)
                r = (u - np.nan_to_num(w)) / (2 * np.pi)
                kk = np.round(r)
                good = (
                    valid
                    & np.isfinite(u)
                    & (np.nan_to_num(cc) > 0)
                    & (np.abs(r - kk) < 0.25)
                    & (np.abs(kk) < 120)
                )
                k = np.where(good, kk, -128).astype(np.int8)
            psi.append(np.round(np.where(valid, w, 0.0) / np.pi * 32767).astype(np.int16))
            amp.append(np.log(a).astype(np.float16))
            kh.append(k)
        if not ok:
            continue
        f = out_dir / f"win_{len(kept):04d}.npz"
        np.savez_compressed(
            f,
            psi=np.stack(psi),
            logamp=np.stack(amp),
            k_hyp3=np.stack(kh),
            pairs=np.array(pairs),
            bounds=np.array([x, y - w_m, x + w_m, y]),
        )
        kept.append(f)
        if verbose and len(kept) % 10 == 0:
            print(f"  real windows: {len(kept)}", flush=True)
    # every product's grid (headers), for the alignment check once the products are deleted
    grids = [
        {
            "pair": f"{a}_{b}",
            "crs": str(s.crs),
            "a": s.transform.a,
            "e": s.transform.e,
            "c": s.transform.c,
            "f": s.transform.f,
            "b": s.transform.b,
            "d": s.transform.d,
            "area_or_point": s.tags().get("AREA_OR_POINT", ""),
        }
        for (a, b), s in zip(pairs, srcs)
    ]
    for s in srcs:
        s.close()
    meta = {
        "grids": grids,
        "crs": str(crs),
        "pixel_m": res,
        "size": size,
        "candidates_outside_test_area": len(cands),
        "kept": len(kept),
        "exclude_bounds_crs": ex,
        "pairs": pairs,
        "common_bounds": [left, bottom, right, top],
        "include_bounds_crs": list(include_bounds_crs) if include_bounds_crs is not None else None,
    }
    (out_dir / "windows.json").write_text(json.dumps(meta, indent=1))
    return kept, meta


def load_window(path):
    """A real window as a dict. "valid" (H, W) marks pixels with data in every pair: stored by newer windows
    (local stacks), otherwise derived as NOT (phase == 0 and amplitude == 0 in every pair), the no-data fill
    of a resampled stack. Without it no-data holes read as constant phase, i.e. coherence 1."""
    z = np.load(path)
    psi = z["psi"].astype(np.float64) / 32767 * np.pi
    pairs = [tuple(p) for p in z["pairs"].tolist()]
    if "valid" in z.files:
        valid = z["valid"].astype(bool)
    else:
        valid = ~((z["psi"] == 0).all(0) & (z["logamp"] == 0).all(0))
    return {
        "psi": psi,
        "logamp": z["logamp"].astype(np.float64),
        "k_hyp3": z["k_hyp3"],
        "pairs": pairs,
        "bounds": z["bounds"],
        "valid": valid,
    }


def real_noise(psi, sigma=2.0):
    """The phase minus its local complex mean: real noise (and sub-window detail) with no unwrapping needed."""
    z = np.exp(1j * psi)
    lp = gaussian_filter(z.real, sigma) + 1j * gaussian_filter(z.imag, sigma)
    return np.angle(z * np.conj(lp))


def build_noise_bank(window_paths, out_path, n_max=2000, sigma=2.0, seed=0):
    """(N, 2, H, W) float16 .npy: real noise and log amplitude patches from the real windows."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    rng = np.random.default_rng(seed)
    items = [
        (i, j) for i, p in enumerate(window_paths) for j in range(len(load_window(p)["pairs"]))
    ]
    rng.shuffle(items)
    items = items[:n_max]
    first = load_window(window_paths[0])
    h, w = first["psi"].shape[1:]
    tmp = out_path.with_suffix(".partial.npy")
    bank = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(items), 2, h, w))
    cache = {}
    for n, (i, j) in enumerate(sorted(items)):
        if i not in cache:
            cache.clear()
            cache[i] = load_window(window_paths[i])
        win = cache[i]
        bank[n, 0] = real_noise(win["psi"][j], sigma).astype(np.float16)
        bank[n, 1] = win["logamp"][j].astype(np.float16)
    bank.flush()
    del bank
    tmp.replace(out_path)
    return out_path


class RealTripletDataset:
    """Real triplets (ab, bc, ac) of one window: model inputs for the three pairs, their wrapped phases and
    HyP3-SNAPHU anchors (k where SNAPHU is reliable and the measured coherence is high, NaN elsewhere).
    """

    def __init__(
        self,
        window_paths,
        looks=20,
        coherence_window=5,
        anchor_min_coherence=0.4,
        augment=True,
        seed=0,
        length=None,
    ):
        self.paths = [str(p) for p in window_paths]
        self.looks, self.cw, self.amin, self.augment = (
            looks,
            coherence_window,
            anchor_min_coherence,
            augment,
        )
        self._rng = np.random.default_rng(seed)
        self.length = length or 50 * len(self.paths)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        import torch

        win = load_window(self.paths[i % len(self.paths)])
        trips = triplets_of(win["pairs"])
        t = trips[int(self._rng.integers(0, len(trips)))]
        psi = win["psi"][list(t)]
        amp = np.stack([normalize_amplitude(np.exp(win["logamp"][j])) for j in t])
        coh = np.stack([input_coherence(psi[q], self.cw, self.looks) for q in range(3)])
        kh = win["k_hyp3"][list(t)].astype(np.float32)
        anchor = np.where((kh > -128) & (coh >= self.amin), kh, np.nan).astype(np.float32)
        if self.augment:
            k = int(self._rng.integers(0, 4))
            flip = bool(self._rng.integers(0, 2))
            f = lambda a: np.ascontiguousarray(
                (np.rot90(a, k, axes=(-2, -1))[..., ::-1])
                if flip
                else np.rot90(a, k, axes=(-2, -1))
            )
            psi, amp, coh, anchor = f(psi), f(amp), f(coh), f(anchor)
        x = np.stack([psi / np.pi, coh, amp], axis=1).astype(
            np.float32
        )  # (3 pairs, 3 channels, H, W)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "psi": torch.from_numpy(np.ascontiguousarray(psi.astype(np.float32))),
            "anchor": torch.from_numpy(np.ascontiguousarray(anchor)),
        }


def _gauss_kernel(sigma, device, dtype=None):
    import torch

    r = math.ceil(3 * sigma)
    x = torch.arange(-r, r + 1, device=device, dtype=dtype or torch.float32)
    g = torch.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def closure_loss(kc, psi, sigma=2.0, delta=0.5, integer=False, deadzone=0.0):
    """Cycle consistency on real triplets. kc, psi: (B, 3, H, W) for pairs (ab, bc, ac). The unwrapped closure
    u_ab + u_bc - u_ac of the signal is ~0; noise does not close but averages out, so the closure is smoothed
    (Gaussian sigma px) and, after removing its per-tile median (each pair has its own constant), scored in cycles.

    integer=True scores the closure of the ROUNDED cycles (straight-through: the gradient still reaches kc).
    Without it the loss is computed on the continuous kc, and a real interferogram's small non-zero closure
    phase (soil moisture, noise) can be cancelled by pushing kc off integers; after rounding those pixels flip
    to a wrong cycle, so the loss falls while the real closure gets worse (the failure of the paper's v2).
    deadzone (cycles): closure residuals below it are not penalised, so only whole-cycle misclosures count.
    """
    import torch
    import torch.nn.functional as F

    if integer:
        kc = kc + (torch.round(kc) - kc).detach()
    u = psi + 2 * math.pi * kc
    c = (u[:, 0] + u[:, 1] - u[:, 2]).unsqueeze(1)
    g = _gauss_kernel(sigma, c.device, c.dtype)
    r = g.numel() // 2
    c = F.conv2d(F.pad(c, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    c = F.conv2d(F.pad(c, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
    c = c - c.flatten(1).median(dim=1).values.detach().view(-1, 1, 1, 1)
    c = c / (2 * math.pi)
    if deadzone > 0:
        c = torch.sign(c) * F.relu(c.abs() - deadzone)
    return F.huber_loss(c, torch.zeros_like(c), delta=delta)


def anchor_loss(kc, anchor, delta=0.5):
    """Centred Huber between k and HyP3-SNAPHU's k where that is reliable (NaN = no anchor)."""
    import torch
    import torch.nn.functional as F

    m = torch.isfinite(anchor)
    if not m.any():
        return kc.sum() * 0.0
    a = torch.nan_to_num(anchor)
    e = (kc - a) * m
    n = m.flatten(2).sum(-1).clamp(min=1).unsqueeze(-1).unsqueeze(-1)
    e_c = (e - (e.flatten(2).sum(-1).unsqueeze(-1).unsqueeze(-1) / n)) * m
    return F.huber_loss(e_c[m], torch.zeros_like(e_c[m]), delta=delta)


def block_mean(a, b=3):
    h, w = (a.shape[-2] // b) * b, (a.shape[-1] // b) * b
    a = a[..., :h, :w]
    return np.nanmean(a.reshape(a.shape[:-2] + (h // b, b, w // b, b)), axis=(-3, -1))


def triplet_planes(
    psi, pairs, valid=None, block=3, min_resultant=0.15, min_gain=0.1, pad=512, refine=10
):
    """Per triplet (in `triplets_of(pairs)` order) the planar ramp of its WRAPPED closure phase on the block grid,
    or None. Data only (psi), so it is the same for every unwrapper: removing it from the unwrapped closure
    C = Xi + 2 pi N never changes N, it only stops a pair-wise ramp from the processing (which no closure
    cancels) being counted as misclosures.

    The ramp is the peak of the 2-D spectrum of the block phasors exp(i Xi) (zero-padded to `pad`), refined on a
    `refine`-times finer grid around it. It is kept only if it explains the closure: resultant after removal
    `|mean exp(i (Xi - ramp))|` >= `min_resultant` and at least `min_gain` above the resultant without it (pure
    noise peaks at ~3/sqrt(blocks) ~ 0.04 for a 256 px window, and a closure that is already flat gains ~0).
    Returns (planes, info): planes[t] is an (H/block, W/block) array in radians (zero at the block-grid origin;
    the metric removes the constant anyway) or None; info[t] = {"cycles x", "cycles y", "resultant", "gain"}.
    """
    wrap = lambda a_: np.angle(np.exp(1j * a_))
    v = np.ones(psi.shape[-2:], bool) if valid is None else valid
    h, w = (psi.shape[-2] // block) * block, (psi.shape[-1] // block) * block
    csum = (
        lambda z: z[..., :h, :w]
        .reshape(z.shape[:-2] + (h // block, block, w // block, block))
        .sum(axis=(-3, -1))
    )
    vb = csum(v.astype(np.float64)) > 0
    Hb, Wb = vb.shape
    yy, xx = np.mgrid[:Hb, :Wb]
    planes, info = [], []
    for a, b, c in triplets_of(pairs):
        zb = csum(np.where(v, np.exp(1j * wrap(psi[a] + psi[b] - psi[c])), 0))
        z = np.where(vb, zb / np.maximum(np.abs(zb), 1e-12), 0)
        n = max(int(vb.sum()), 1)
        r0 = abs(z.sum()) / n
        F = np.abs(np.fft.fft2(z, s=(pad, pad)))
        iy, ix = np.unravel_index(F.argmax(), F.shape)
        fy = (iy if iy < pad // 2 else iy - pad) * 2 * np.pi / pad
        fx = (ix if ix < pad // 2 else ix - pad) * 2 * np.pi / pad
        d = 2 * np.pi / pad
        offs = np.linspace(-d, d, 2 * refine + 1)
        zf, ys, xs = z[vb], yy[vb], xx[vb]
        best = (-1.0, fx, fy)
        for oy in offs:
            ey = np.exp(-1j * (fy + oy) * ys)
            for ox in offs:
                r = abs(np.sum(zf * ey * np.exp(-1j * (fx + ox) * xs))) / n
                if r > best[0]:
                    best = (r, fx + ox, fy + oy)
        r1, kx, ky = best
        keep = (r1 >= min_resultant) and (r1 - r0 >= min_gain)
        planes.append(kx * xx + ky * yy if keep else None)
        info.append(
            {
                "cycles x": kx * Wb / (2 * np.pi),
                "cycles y": ky * Hb / (2 * np.pi),
                "resultant": r1,
                "gain": r1 - r0,
                "removed": bool(keep),
            }
        )
    return planes, info


def window_closure_errors(k_by_pair, psi, pairs, valid=None, block=3, planes=None):
    """% of 3x3 blocks (120 m at 40 m pixels) whose unwrapped triplet closure exceeds pi, after removing each
    triplet's median (per-pair constants) and, if `planes` (from `triplet_planes`) is given, its planar ramp.
    k_by_pair: (P, H, W), NaN where a method gives no value."""
    u = psi + 2 * np.pi * k_by_pair
    if valid is not None:
        u = np.where(valid, u, np.nan)
    ub = block_mean(u, block)
    bad = tot = 0
    for t, (a, b, c) in enumerate(triplets_of(pairs)):
        cl = ub[a] + ub[b] - ub[c]
        if planes is not None and planes[t] is not None:
            cl = cl - planes[t]
        ok = np.isfinite(cl)
        if ok.sum() < 10:
            continue
        cl = cl - np.median(cl[ok])
        bad += int((np.abs(cl[ok]) > np.pi).sum())
        tot += int(ok.sum())
    return 100.0 * bad / max(tot, 1), tot


def local_fringe_rate(psi, sigma=3.0):
    """Smoothed magnitude of the wrapped-phase gradient (rad per pixel)."""
    z = np.exp(1j * psi)
    gx = np.zeros_like(psi)
    gy = np.zeros_like(psi)
    gx[:, 1:] = np.angle(z[:, 1:] * np.conj(z[:, :-1]))
    gy[1:, :] = np.angle(z[1:, :] * np.conj(z[:-1, :]))
    zx = gaussian_filter(np.cos(gx), sigma) + 1j * gaussian_filter(np.sin(gx), sigma)
    zy = gaussian_filter(np.cos(gy), sigma) + 1j * gaussian_filter(np.sin(gy), sigma)
    return np.hypot(np.angle(zx), np.angle(zy))


def apply_hybrid(rule, k_model, k_snaphu, coh_in, wrapped=None, err_prob=None, conncomp=None):
    """The hybrid rules compared in training. `rule` = {"rule": ..., "threshold": ..., "fringe": ...}."""
    name, t = rule["rule"], rule.get("threshold")
    if name == "coherence":
        return hybrid_k(k_model, k_snaphu, coh_in, t)
    if name == "coherence + confidence":
        return hybrid_k(k_model, k_snaphu, coh_in, t, err_prob=err_prob, err_threshold=0.5)
    if name == "coherence + low fringe rate":
        use = (coh_in < t) & (local_fringe_rate(wrapped) < rule["fringe"])
    elif name == "SNAPHU gave up":
        use = conncomp == 0
    else:
        raise ValueError(name)
    keep = ~use
    off = mode_offset((k_snaphu - k_model)[keep]) if keep.any() else 0
    return np.where(use, k_model + off, k_snaphu)


# ============================================================================================= #
# RESCUE: whole coherent regions that SNAPHU unwrapped one or two cycles off
# ============================================================================================= #
def reference_mask(coh, coh_min=0.35):
    """Default reference area: the largest connected coherent region (on real data, pass a stable area instead)."""
    from scipy.ndimage import label

    lab, n = label(coh >= coh_min)
    if n == 0:
        return np.ones(coh.shape, bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == np.argmax(sizes)


def slip_proposals(
    k_model,
    k_snaphu,
    coh,
    coh_min=0.35,
    min_pixels=150,
    max_shift=2,
    err_prob=None,
    err_max=0.5,
    ref_mask=None,
):
    """Regions where the network, aligned to SNAPHU on coherent ground, differs from SNAPHU by a constant
    whole number of cycles (|shift| <= max_shift) over a connected, coherent area of at least `min_pixels`.
    These are candidate cycle slips of SNAPHU (an island unwrapped with the wrong offset) -- or region errors
    of the network, which is why `closure_verified_rescue` checks them on a stack."""
    from scipy.ndimage import label

    good = coh >= coh_min
    ref = reference_mask(coh, coh_min) if ref_mask is None else ref_mask
    off = mode_offset((k_snaphu - k_model)[ref]) if ref.any() else 0
    d = np.round(k_model + off - k_snaphu)
    d[ref] = 0  # the reference area defines the gauge: never shifted
    props = []
    for v in range(-max_shift, max_shift + 1):
        if v == 0:
            continue
        lab, nlab = label((d == v) & good)
        if nlab == 0:
            continue
        sizes = np.bincount(lab.ravel())
        for r in np.nonzero(sizes >= min_pixels)[0]:
            if r == 0:
                continue
            m = lab == r
            if err_prob is not None and float(np.mean(err_prob[m])) > err_max:
                continue
            props.append(
                {
                    "mask": m,
                    "shift": int(v),
                    "pixels": int(sizes[r]),
                    "coherence": float(np.median(coh[m])),
                }
            )
    return sorted(props, key=lambda p: -p["pixels"]), off


def _closure_misfit(K, psi, coh, trips, p, mask, sigma=1.5, coh_min=0.35, ref_mask=None):
    """Number of pixels inside `mask` where a triplet containing pair p miscloses by more than half a cycle.
    Each interferogram is referenced to the reference area before the closure is formed."""
    bad = 0
    for t in trips:
        if p not in t:
            continue
        u = psi[list(t)] + 2 * np.pi * K[list(t)]
        ref = (
            ref_mask
            if ref_mask is not None
            else reference_mask(np.min(coh[list(t)], axis=0), coh_min)
        )
        u = u - np.array([np.median(x[ref]) for x in u])[:, None, None]
        c = u[0] + u[1] - u[2]
        cs = gaussian_filter(c, sigma)
        ok = np.min(coh[list(t)], axis=0) >= coh_min
        bad += int(np.sum((np.abs(cs) > np.pi) & mask & ok))
    return bad


def closure_verified_rescue(
    K_snaphu, K_model, psi, coh, pairs, passes=2, min_gain=0.5, ref_mask=None, **prop_kw
):
    """Stack version: a proposed region shift for one interferogram is accepted only if it removes at least
    `min_gain` (share) of the triplet misclosures inside the region. Returns the corrected cycle maps and a log.
    """
    K = K_snaphu.astype(np.float64).copy()
    trips = triplets_of(pairs)
    log = []
    for _ in range(passes):
        changed = False
        for p in range(len(pairs)):
            props, _ = slip_proposals(K_model[p], K[p], coh[p], ref_mask=ref_mask, **prop_kw)
            for pr in props:
                before = _closure_misfit(K, psi, coh, trips, p, pr["mask"], ref_mask=ref_mask)
                if before == 0:
                    log.append(
                        {
                            "pair": p,
                            "shift": pr["shift"],
                            "pixels": pr["pixels"],
                            "before": 0,
                            "after": 0,
                            "accepted": False,
                        }
                    )
                    continue
                K2 = K.copy()
                K2[p][pr["mask"]] += pr["shift"]
                after = _closure_misfit(K2, psi, coh, trips, p, pr["mask"], ref_mask=ref_mask)
                ok = after <= (1 - min_gain) * before
                log.append(
                    {
                        "pair": p,
                        "shift": pr["shift"],
                        "pixels": pr["pixels"],
                        "before": before,
                        "after": after,
                        "accepted": bool(ok),
                    }
                )
                if ok:
                    K = K2
                    changed = True
        if not changed:
            break
    return K, log


def rescue_single(k_snaphu, k_model, coh, err_prob=None, ref_mask=None, **prop_kw):
    """Single interferogram (no triplets): accept the network's region shifts where it is confident."""
    props, _ = slip_proposals(
        k_model, k_snaphu, coh, err_prob=err_prob, ref_mask=ref_mask, **prop_kw
    )
    k = k_snaphu.astype(np.float64).copy()
    for pr in props:
        k[pr["mask"]] += pr["shift"]
    return k, props


def island_proposals(coh, coh_min=0.35, min_pixels=150, max_shift=2, ref_mask=None):
    """Network-free proposals: every coherent island except the reference one, shifted by +-1..max_shift cycles."""
    from scipy.ndimage import label

    lab, n = label(coh >= coh_min)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    if n < 2:
        return []
    keep = np.argmax(sizes) if ref_mask is None else np.bincount(lab[ref_mask]).argmax()
    out = []
    for r in np.nonzero(sizes >= min_pixels)[0]:
        if r == keep:
            continue
        m = lab == r
        for v in [s for k in range(1, max_shift + 1) for s in (k, -k)]:
            out.append(
                {
                    "mask": m,
                    "shift": v,
                    "pixels": int(sizes[r]),
                    "coherence": float(np.median(coh[m])),
                }
            )
    return out


def closure_only_rescue(K_snaphu, psi, coh, pairs, passes=2, min_gain=0.5, ref_mask=None, **kw):
    """Control without any network: try shifting each coherent island by +-1, +-2 cycles and keep the shift
    that removes the most triplet misclosures inside it (at least `min_gain` of them)."""
    K = K_snaphu.astype(np.float64).copy()
    trips = triplets_of(pairs)
    log = []
    for _ in range(passes):
        changed = False
        for p in range(len(pairs)):
            props = island_proposals(coh[p], ref_mask=ref_mask, **kw)
            by_region = {}
            for pr in props:
                by_region.setdefault(id(pr["mask"]), []).append(pr)
            for cands in by_region.values():
                m = cands[0]["mask"]
                before = _closure_misfit(K, psi, coh, trips, p, m, ref_mask=ref_mask)
                if before == 0:
                    continue
                best = None
                for pr in cands:
                    K2 = K.copy()
                    K2[p][m] += pr["shift"]
                    after = _closure_misfit(K2, psi, coh, trips, p, m, ref_mask=ref_mask)
                    if best is None or after < best[0]:
                        best = (after, pr["shift"], K2)
                ok = best[0] <= (1 - min_gain) * before
                log.append(
                    {
                        "pair": p,
                        "shift": best[1],
                        "pixels": cands[0]["pixels"],
                        "before": before,
                        "after": best[0],
                        "accepted": bool(ok),
                    }
                )
                if ok:
                    K = best[2]
                    changed = True
        if not changed:
            break
    return K, log


# ---------------------------------------------------------------------------------------------------------
# Island-wise rescue: closure decides what it can see, the network decides what closure cannot see
# ---------------------------------------------------------------------------------------------------------
def stack_islands(coh, coh_min=0.35, min_pixels=150, ref_mask=None, smooth=1.0):
    """Coherent islands of a stack: connected regions where the median coherence over all pairs is >= coh_min.
    Returns (labels, ids of islands to test, id of the reference island)."""
    from scipy.ndimage import label

    med = gaussian_filter(np.median(coh, axis=0), smooth) if smooth else np.median(coh, axis=0)
    lab, n = label(med >= coh_min)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    hits = (
        np.bincount(lab[ref_mask], minlength=n + 1)[1:]
        if ref_mask is not None and n
        else np.zeros(0)
    )
    ref = (
        int(hits.argmax() + 1) if hits.size and hits.max() > 0 else int(np.argmax(sizes))
    )  # reference area off every island: largest island
    ids = [i for i in range(1, n + 1) if i != ref and sizes[i] >= min_pixels]
    return lab, ids, ref


def _island_offsets(K, psi, mask, ref):
    """Unwrapped phase of an island relative to the reference island, per pair (radians)."""
    u = psi + 2 * np.pi * K
    return np.array([np.median(x[mask]) - np.median(x[ref]) for x in u])


def _solve_island(r, trips_idx, prior, max_shift=2, w_prior=1.0):
    """Integer shifts x (one per pair) with closure r_t + x_a + x_b - x_c = 0 for every triplet, closest (L1) to prior."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    P = len(prior)
    # variables: x (P, integer), t (P, >= |x - prior|), s (P, >= |x|)
    c = np.r_[np.zeros(P), w_prior * np.ones(P), 1e-3 * np.ones(P)]
    A, lo, hi = [], [], []
    for j, (a, b, cc) in enumerate(trips_idx):
        row = np.zeros(3 * P)
        row[a] += 1
        row[b] += 1
        row[cc] -= 1
        A.append(row)
        lo.append(-r[j])
        hi.append(-r[j])
    for p in range(P):
        for sgn in (1, -1):
            row = np.zeros(3 * P)
            row[p] = sgn
            row[P + p] = -1
            A.append(row)
            lo.append(-np.inf)
            hi.append(sgn * prior[p])
            row = np.zeros(3 * P)
            row[p] = sgn
            row[2 * P + p] = -1
            A.append(row)
            lo.append(-np.inf)
            hi.append(0)
    res = milp(
        c,
        constraints=LinearConstraint(np.array(A), lo, hi),
        integrality=np.r_[np.ones(P), np.zeros(2 * P)],
        bounds=Bounds(
            np.r_[-max_shift * np.ones(P), np.zeros(2 * P)],
            np.r_[max_shift * np.ones(P), np.full(2 * P, np.inf)],
        ),
    )
    return None if res.x is None else np.round(res.x[:P]).astype(int)


def closure_island_rescue(
    K_snaphu,
    psi,
    coh,
    pairs,
    K_model=None,
    coh_min=0.35,
    min_pixels=150,
    max_shift=2,
    ref_mask=None,
    min_agree=0.6,
    network=True,
    closure_blind=False,
):
    """Fix SNAPHU's whole-cycle slips of coherent islands across a stack of interferograms.

    For every coherent island (not the reference one):
      r_t   : integer closure of the island relative to the reference, per triplet (SNAPHU)
      prior : the network's integer offset of the island relative to SNAPHU, per pair (0 without a network)
      x     : integer shifts per pair that close every triplet, closest to the prior (small MILP)
    Closure alone can fix what is inconsistent between pairs; errors of the form x_ab = m_b - m_a (one date off)
    leave closure unchanged, and only the network can choose among those. Islands whose closure is not clearly
    an integer number of cycles, or whose network offset is not clear, are left alone."""
    K = np.array(K_snaphu, copy=True)
    P = len(pairs)
    trips_idx = triplets_of([tuple(q) for q in pairs])
    lab, ids, ref_id = stack_islands(coh, coh_min, min_pixels, ref_mask)
    use_given = ref_mask is not None and np.any(lab[ref_mask] == ref_id)
    ref = (ref_mask & (lab == ref_id)) if use_given else (lab == ref_id)
    log = []
    for i in ids:
        m = lab == i
        off = _island_offsets(K, psi, m, ref)  # radians, per pair
        r = np.array([(off[a] + off[b] - off[c]) / (2 * np.pi) for a, b, c in trips_idx])
        r_int = np.round(r)
        clear = np.all(np.abs(r - r_int) < 0.25)
        prior = np.zeros(P, int)
        agree = np.ones(P)
        if network and K_model is not None:
            for p in range(P):
                ok = coh[p] >= coh_min
                o = mode_offset((K[p] - K_model[p])[ref & ok]) if (ref & ok).any() else 0
                d = np.round(K_model[p] + o - K[p])[m]
                vals, cnt = np.unique(d, return_counts=True)
                prior[p] = int(vals[np.argmax(cnt)])
                agree[p] = cnt.max() / cnt.sum()
        if not clear:
            log.append(
                {
                    "island": i,
                    "pixels": int(m.sum()),
                    "r": r.round(2).tolist(),
                    "prior": prior.tolist(),
                    "x": None,
                    "reason": "closure not integer",
                }
            )
            continue
        prior = np.where(agree >= min_agree, prior, 0)
        closes = lambda v, r_int=r_int: all(
            r_int[j] + v[a] + v[b] - v[c] == 0 for j, (a, b, c) in enumerate(trips_idx)
        )
        x_min = _solve_island(r_int, trips_idx, np.zeros(P, int), max_shift)  # closure alone
        violated = bool(np.any(r_int != 0))  # closure proves that SNAPHU is wrong on this island
        if not (network and K_model is not None):
            x, why = (
                (x_min, "closure alone") if violated else (np.zeros(P, int), "closure consistent")
            )
        elif not violated and not closure_blind:
            x, why = np.zeros(P, int), "closure consistent: SNAPHU kept"
        elif closes(prior):
            x, why = prior, ("network, closes every triplet" if any(prior) else "nothing to fix")
        else:
            x_net = _solve_island(r_int, trips_idx, prior, max_shift) if violated else None
            # the network may choose among closure-consistent fixes only if at most one of its pairs must change
            x, why = (
                (x_net, "closure + network")
                if x_net is not None and np.sum(x_net != prior) <= 1
                else (np.zeros(P, int), "network and closure disagree: SNAPHU kept")
            )
        if x is None:
            log.append(
                {
                    "island": i,
                    "pixels": int(m.sum()),
                    "r": r_int.tolist(),
                    "prior": prior.tolist(),
                    "x": None,
                    "reason": "infeasible",
                }
            )
            continue
        for p in range(P):
            if x[p]:
                K[p][m] += x[p]
        log.append(
            {
                "island": i,
                "pixels": int(m.sum()),
                "r": r_int.astype(int).tolist(),
                "prior": prior.tolist(),
                "agree": agree.round(2).tolist(),
                "x": np.asarray(x).tolist(),
                "reason": why,
            }
        )
    return K, log
