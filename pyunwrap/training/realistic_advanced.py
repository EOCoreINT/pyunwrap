"""Advanced training for the real-data models (v1: simulation only, v2: simulation + real data).

This builds on :mod:`pyunwrap.realistic` (the simulator, gauge-invariant loss, real windows and
closure tools used for the paper's models v1 and v2) and adds the parts the paper found missing:

Exact-label augmentation (``AugmentConfig``, ``AdvancedTileDataset``)
    Every change is applied to the true phase and to the observed phase together, so the label
    ``k = round((phi - psi) / 2 pi)`` stays exact and the noise is kept:

    * dihedral rotations / flips and conjugation (psi -> -psi, k -> -k);
    * a random global phase offset: the network must not use the absolute phase level;
    * an extra linear ramp of up to ``max_extra_cycles`` fringes across the tile: more dense-fringe
      examples, the regime where the paper's models lost to SNAPHU (three or more cycles per tile);
    * the coherence channel is measured again from the new phase, as at inference.

Real data in the simulated stream (v2)
    * real-noise transplant on the fly (the paper's v2 baked it into the dataset);
    * real-signal transplant (new): the signal of a real interferogram outside the test area, taken
      from HyP3's SNAPHU result where it is reliable and smoothed, plus new noise. The label is exact
      relative to that signal, and the network sees real atmosphere and real deformation shapes.

Loss (``advanced_loss``)
    The paper's gauge-invariant loss plus a region term: the centred cycle error averaged over 8- and
    32-pixel blocks. Pixel noise averages out in a block, a region one cycle off does not, so the term
    targets the region errors that dominated on real data.

Training (``train``)
    AdamW, warm-up + cosine, bf16 autocast, gradient clipping, an EMA of the weights (used for
    validation, selection and export), optional real-triplet losses (closure, SNAPHU anchor and
    dihedral self-consistency), resumable from ``last.pt``.

Evaluation
    SNAPHU / network / network + test-time augmentation / hybrid on simulated tiles with bootstrap
    intervals, and triplet closure on held-out real windows.
"""

from __future__ import annotations

import itertools
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from pyunwrap import realistic as ri

STRATA = ("all", "low_moving", "low_stable", "high")


# --------------------------------------------------------------------------------------------- #
# augmentation + dataset
# --------------------------------------------------------------------------------------------- #
@dataclass
class AugmentConfig:
    dihedral: bool = True
    p_conjugate: float = 0.5  # psi -> -psi, phi -> -phi (k -> -k)
    phase_offset: bool = True  # random global offset in [-pi, pi)
    p_extra_ramp: float = 0.5  # add a linear ramp ...
    max_extra_cycles: float = 3.0  # ... of up to this many fringes across the tile
    p_real_noise: float = 0.0  # v2: replace the noise by real noise from `noise_bank`
    p_real_signal: float = 0.0  # v2: replace the signal by a real one from `signal_bank`
    p_real_signal_real_noise: float = (
        0.5  # of the real-signal tiles: real noise (else simulated speckle)
    )
    noise_bank: str | None = (
        None  # .npy from ri.build_noise_bank: (N, 2, H, W) noise, log amplitude
    )
    signal_bank: str | None = None  # .npy from build_signal_bank: (N, H, W) real signal (rad)
    looks: int = 20
    coherence_window: int = 5
    low_coherence: float = 0.3
    moving_rad: float = 1.0
    stable_rad: float = 0.3

    def as_dict(self):
        return asdict(self)


_BANKS: dict = {}


def _bank(path):
    if path not in _BANKS:
        _BANKS[path] = np.load(path, mmap_mode="r")
    return _BANKS[path]


def _dihedral(a, k, flip):
    v = np.rot90(a, k, axes=(-2, -1))
    return np.ascontiguousarray(v[..., ::-1] if flip else v)


def _undihedral(a, k, flip):
    v = a[..., ::-1] if flip else a
    return np.ascontiguousarray(np.rot90(v, -k, axes=(-2, -1)))


def augment_tile(a: dict, aug: AugmentConfig, rng: np.random.Generator):
    """Augment one tile (dict of the arrays of `ri.FLOAT_KEYS + ri.MASK_KEYS`) with exact labels.
    Returns (wrapped, true_unwrapped, coherence, amplitude, masks dict, source str)."""
    psi = a["wrapped"].astype(np.float64)
    phi = a["true_unwrapped"].astype(np.float64)
    coh, amp = a["coherence"], a["amplitude"]
    masks = {k: a[k] for k in ri.MASK_KEYS}
    changed, source = False, "sim"
    n = psi.shape[-1]

    u = rng.random()
    if aug.signal_bank and u < aug.p_real_signal:
        # real signal + new noise: real noise from the bank or simulated speckle at this tile's coherence
        sb = _bank(aug.signal_bank)
        s = np.asarray(sb[int(rng.integers(0, sb.shape[0]))], np.float64)
        s = _dihedral(s, int(rng.integers(0, 4)), bool(rng.integers(0, 2)))
        phi = s - np.median(s)
        if aug.noise_bank and rng.random() < aug.p_real_signal_real_noise:
            nb = _bank(aug.noise_bank)
            j = int(rng.integers(0, nb.shape[0]))
            k, fl = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
            noise = _dihedral(np.asarray(nb[j, 0], np.float64), k, fl)
            amp = ri.normalize_amplitude(np.exp(_dihedral(np.asarray(nb[j, 1], np.float64), k, fl)))
            psi = ri.wrap(phi + noise)
            gamma = ri.input_coherence(noise, 9, aug.looks)
            source = "real signal + real noise"
        else:
            gamma = np.clip(a["true_coherence"], 0, 0.98)
            psi = np.angle(ri.multilook_interferogram(phi, gamma, 1.0, aug.looks, rng)).astype(
                np.float64
            )
            source = "real signal + simulated noise"
        low = gamma < aug.low_coherence
        # the motion of a real signal is not separable from its atmosphere: low coherence counts as "moving"
        masks = {
            "low_moving": low.astype(np.uint8),
            "low_stable": np.zeros_like(low, np.uint8),
            "high": (gamma >= 0.5).astype(np.uint8),
        }
        changed = True
    elif aug.noise_bank and u < aug.p_real_signal + aug.p_real_noise:
        nb = _bank(aug.noise_bank)
        j = int(rng.integers(0, nb.shape[0]))
        k, fl = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
        noise = _dihedral(np.asarray(nb[j, 0], np.float64), k, fl)
        amp = ri.normalize_amplitude(np.exp(_dihedral(np.asarray(nb[j, 1], np.float64), k, fl)))
        psi = ri.wrap(phi + noise)
        gamma = ri.input_coherence(noise, 9, aug.looks)
        low = gamma < aug.low_coherence
        d = np.abs(a["defo_phase"])
        masks = {
            "low_moving": (low & (d > aug.moving_rad)).astype(np.uint8),
            "low_stable": (low & (d < aug.stable_rad)).astype(np.uint8),
            "high": (gamma >= 0.5).astype(np.uint8),
        }
        changed, source = True, "real noise"

    add = 0.0
    if aug.phase_offset:
        add = add + rng.uniform(-np.pi, np.pi)
    if aug.max_extra_cycles > 0 and rng.random() < aug.p_extra_ramp:
        cyc = rng.uniform(0, aug.max_extra_cycles)
        th = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:n, 0:n] / n
        ramp = 2 * np.pi * cyc * (np.cos(th) * (xx - 0.5) + np.sin(th) * (yy - 0.5))
        add = add + ramp
        changed = True
    if not np.isscalar(add) or add != 0.0:
        psi = ri.wrap(psi + add)
        phi = phi + add
    if aug.p_conjugate > 0 and rng.random() < aug.p_conjugate:
        psi, phi = -psi, -phi  # coherence is symmetric; no re-measure needed
    if changed:
        coh = ri.input_coherence(psi, aug.coherence_window, aug.looks)

    if aug.dihedral:
        k, fl = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
        psi, phi, coh, amp = (_dihedral(v, k, fl) for v in (psi, phi, coh, amp))
        masks = {m: _dihedral(v, k, fl) for m, v in masks.items()}
    return psi, phi, coh, amp, masks, source


class AdvancedTileDataset:
    """torch Dataset over a file from `ri.write_dataset`, with `augment_tile` on request."""

    def __init__(self, path, aug: AugmentConfig | None = None, seed=0, deterministic=False):
        """deterministic=True: tile i is always augmented the same way (seed + i), for fixed
        validation / test sets with real noise."""
        import h5py

        self.path, self.aug, self.seed, self.deterministic = (
            str(path),
            aug,
            int(seed),
            deterministic,
        )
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
        a = {k: np.asarray(self._f[k][i]) for k in ri.FLOAT_KEYS + ri.MASK_KEYS}
        if self.aug is not None:
            rng = np.random.default_rng(self.seed + int(i)) if self.deterministic else self._rng
            psi, phi, coh, amp, masks, _ = augment_tile(a, self.aug, rng)
        else:
            psi, phi, coh, amp = a["wrapped"], a["true_unwrapped"], a["coherence"], a["amplitude"]
            masks = {k: a[k] for k in ri.MASK_KEYS}
        psi32 = psi.astype(np.float32)
        x = np.stack([psi32 / np.pi, coh, amp]).astype(np.float32)
        kt = ri.true_k(phi.astype(np.float64), psi32.astype(np.float64)).astype(np.float32)
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
        return {"x": t(x), "k_true": t(kt[None]), **{m: t(masks[m][None]) for m in ri.MASK_KEYS}}


def worker_init(worker_id):
    """DataLoader worker_init_fn (importable, so 'forkserver' workers can find it)."""
    import torch

    info = torch.utils.data.get_worker_info()
    info.dataset._rng = np.random.default_rng(info.seed % 2**32)


# --------------------------------------------------------------------------------------------- #
# real windows: split, signal bank
# --------------------------------------------------------------------------------------------- #
PAPER_HELDOUT_WINDOWS = ("win_0001", "win_0009")  # the two held-out windows of the paper's model v2


def split_windows(window_dir, val_share=0.2, val_names=PAPER_HELDOUT_WINDOWS):
    """Training / held-out real windows. By default the paper's held-out pair (two of the three
    east-most windows, which tie on their west edge); with val_names=None the east-most `val_share`
    (at least 2), ties broken by name."""
    windows = sorted(Path(window_dir).glob("win_*.npz"))
    if val_names:
        val = [w for w in windows if w.stem in val_names]
        if len(val) == len(val_names):
            return [w for w in windows if w.stem not in val_names], val
    xs = np.array([np.load(w)["bounds"][0] for w in windows])
    order = np.argsort(xs, kind="stable")
    n_val = max(2, round(val_share * len(windows)))
    return [windows[i] for i in order[:-n_val]], [windows[i] for i in order[-n_val:]]


def _masked_smooth(u, valid, sigma):
    w = gaussian_filter(valid.astype(np.float64), sigma)
    s = gaussian_filter(np.where(valid, u, 0.0), sigma)
    return s / np.maximum(w, 1e-6), w


def real_signal(psi, k_hyp3, min_reliable=0.8, sigma=2.0):
    """Smoothed real signal of one pair from HyP3's SNAPHU cycles where they are reliable; gaps are
    filled by wider masked smoothing. None if too little of the pair is reliable."""
    valid = k_hyp3 > -128
    if valid.mean() < min_reliable:
        return None
    u = psi + 2 * np.pi * k_hyp3.astype(np.float64)
    s, w = _masked_smooth(u, valid, sigma)
    for wide in (6.0, 16.0, 48.0):
        hole = w < 0.2
        if not hole.any():
            break
        s2, w2 = _masked_smooth(u, valid, wide)
        s = np.where(hole, s2, s)
        w = np.where(hole, w2, w)
    return s.astype(np.float32)


def build_signal_bank(window_paths, out_path, min_reliable=0.8, sigma=2.0):
    """(N, H, W) float32 .npy of real signals from the TRAINING windows (never the held-out ones)."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    sigs = []
    for p in window_paths:
        win = ri.load_window(p)
        for j in range(len(win["pairs"])):
            s = real_signal(win["psi"][j], win["k_hyp3"][j], min_reliable, sigma)
            if s is not None:
                sigs.append(s)
    if not sigs:
        raise RuntimeError("no pair of the training windows is reliable enough for the signal bank")
    tmp = out_path.with_suffix(".partial.npy")
    np.save(tmp, np.stack(sigs))
    tmp.replace(out_path)
    return out_path


# --------------------------------------------------------------------------------------------- #
# loss
# --------------------------------------------------------------------------------------------- #
def region_loss(kc, k_true, scales=(8, 32), delta=0.5):
    """Huber on the centred cycle error averaged over blocks: pixel noise cancels, region offsets do not."""
    import torch
    import torch.nn.functional as F

    e = kc - k_true
    e = e - e.mean(dim=(2, 3), keepdim=True)
    out = 0.0
    for s in scales:
        if min(e.shape[-2:]) >= s:
            p = F.avg_pool2d(e, s)
            out = out + F.huber_loss(p, torch.zeros_like(p), delta=delta)
    return out / max(1, len(scales))


def advanced_loss(out, k_true, w_region=0.5, **kw):
    total, parts = ri.gauge_invariant_loss(out, k_true, **kw)
    if w_region:
        lr = region_loss(out.k_continuous, k_true)
        total = total + w_region * lr
        parts["region"] = float(lr.detach())
    return total, parts


def consistency_loss(model, x, kc, delta=0.5):
    """Self-consistency on unlabeled (real) tiles: the network on a rotated / flipped / conjugated copy,
    mapped back, must give the same cycles up to one constant per tile."""
    import torch
    import torch.nn.functional as F

    k = int(torch.randint(0, 4, (1,)))
    flip = bool(torch.randint(0, 2, (1,)))
    conj = bool(torch.randint(0, 2, (1,)))
    x2 = torch.rot90(x, k, dims=(-2, -1))
    if flip:
        x2 = torch.flip(x2, dims=(-1,))
    if conj:
        x2 = torch.cat([-x2[:, :1], x2[:, 1:]], 1)
    k2 = model(x2).k_continuous.float()
    if conj:
        k2 = -k2
    if flip:
        k2 = torch.flip(k2, dims=(-1,))
    k2 = torch.rot90(k2, -k, dims=(-2, -1))
    d = k2 - kc
    d = d - d.mean(dim=(2, 3), keepdim=True)
    return F.huber_loss(d, torch.zeros_like(d), delta=delta)


class _Out:
    def __init__(self, o):
        self.k_continuous = o.k_continuous.float()
        self.residue_prob = o.residue_prob.float()


# --------------------------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------------------------- #
def _amp_ctx(device):
    import torch

    use = str(device).startswith("cuda")
    dt = torch.bfloat16 if use and torch.cuda.is_bf16_supported() else torch.float16
    return use, dt


TILE, TILE_OVERLAP, STITCH_COHERENCE = 256, 64, 0.15


def _tile_starts(n, t, stride):
    if n <= t:
        return [0]
    s = list(range(0, n - t + 1, stride))
    return s if s[-1] == n - t else s + [n - t]


def join_tiles(kt, boxes, tile, good, seen):
    """Whole-cycle offset of every tile, and the number of tiles that cannot be joined to the largest group.

    kt: k of each tile; boxes: their (row, column) starts; good: coherent cells; seen: cells with data. Two tiles are
    compared by the most common difference on their shared coherent cells. The largest overlaps are joined first,
    anywhere in the scene, so an empty or noisy corner does not matter. Overlaps with few coherent cells are used
    last, on their cells with data, never on no data: the network's k means nothing there. Tiles without any data
    are left out."""
    edges = []
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            (r1, c1), (r2, c2) = boxes[a], boxes[b]
            y0, y1, x0, x1 = max(r1, r2), min(r1, r2) + tile, max(c1, c2), min(c1, c2) + tile
            if y1 <= y0 or x1 <= x0:
                continue
            ok = good[y0:y1, x0:x1]
            coherent = bool(ok.sum() > 200)
            if not coherent:
                ok = seen[y0:y1, x0:x1]
                if ok.sum() < 16:
                    continue
            d = (
                kt[a][y0 - r1 : y1 - r1, x0 - c1 : x1 - c1]
                - kt[b][y0 - r2 : y1 - r2, x0 - c2 : x1 - c2]
            )[ok]
            edges.append((coherent, int(ok.sum()), a, b, ri.mode_offset(d)))
    edges.sort(reverse=True)
    used = [t for t, (r, c) in enumerate(boxes) if seen[r : r + tile, c : c + tile].any()]
    group, members, offset = {t: t for t in used}, {t: [t] for t in used}, dict.fromkeys(used, 0)
    for _, _, a, b, d in edges:
        ga, gb = group[a], group[b]
        if ga != gb:
            shift = offset[a] + d - offset[b]
            for t in members.pop(gb):
                group[t] = ga
                offset[t] += shift
                members[ga].append(t)
    return offset, len(used) - max((len(m) for m in members.values()), default=0)


def predict_k_tiled(
    model,
    x,
    device,
    batch=16,
    tta=False,
    return_votes=False,
    tile=TILE,
    overlap=TILE_OVERLAP,
    stitch_coherence=STITCH_COHERENCE,
):
    """`predict_k` for scenes larger than the training windows: each scene is cut into overlapping tile x tile
    windows (the size the network was trained on), and the tiles are stitched to EACH OTHER, with no classical
    unwrapper: a tile's offset is the most common cycle difference with an already placed neighbour on their
    shared cells of measured coherence >= stitch_coherence (channel 1 of x; 0 = no data); the largest shared areas
    are joined first, wherever they are (see `join_tiles`). Every pixel takes k, p (and votes) from the tile whose centre is
    nearest. Run whole, a larger scene can get a one cycle step across it (on Vienna, 372 x 495 cells: up to 38 %
    of cells one cycle off, failing closure three times as often as SNAPHU; tiled: fewer failures than SNAPHU).
    As with any unwrapping, the result is defined up to one constant per scene."""
    N, _, H, W = x.shape
    stride = tile - overlap
    Hq, Wq = max(H, tile), max(W, tile)
    boxes = [(r, c) for r in _tile_starts(H, tile, stride) for c in _tile_starts(W, tile, stride)]
    K, Pm, Vm = (
        np.full((N, H, W), np.nan, np.float64),
        np.zeros((N, H, W), np.float32),
        np.ones((N, H, W), np.float32),
    )
    rr, cc = np.mgrid[0:H, 0:W]
    for n in range(N):
        xq = np.zeros((3, Hq, Wq), np.float32)
        xq[:, :H, :W] = x[n]
        good = np.zeros((Hq, Wq), bool)
        good[:H, :W] = x[n, 1] >= stitch_coherence
        seen = np.zeros((Hq, Wq), bool)
        seen[:H, :W] = x[n, 1] > 0  # the measured coherence is 0 on no data, and only there
        out = predict_k(
            model,
            np.stack([xq[:, r : r + tile, c : c + tile] for r, c in boxes]),
            device,
            batch,
            tta,
            return_votes=True,
            tile=None,
        )
        kt, pt, vt = out
        off, apart = join_tiles(kt, boxes, tile, good, seen)
        if apart:
            warnings.warn(
                f"{apart} of {len(boxes)} tiles do not overlap the rest of the scene on valid pixels: their "
                "cycles can differ from it by a constant",
                stacklevel=2,
            )
        best = np.full((H, W), np.inf)
        for t, (r, c) in enumerate(boxes):
            h, w = min(tile, H - r), min(tile, W - c)
            sl = (slice(r, r + h), slice(c, c + w))
            dist = np.maximum(np.abs(rr[sl] - (r + h / 2)), np.abs(cc[sl] - (c + w / 2)))
            u = dist < best[sl]
            K[n][sl] = np.where(u, kt[t][:h, :w] + off.get(t, 0), K[n][sl])
            Pm[n][sl] = np.where(u, pt[t][:h, :w], Pm[n][sl])
            Vm[n][sl] = np.where(u, vt[t][:h, :w], Vm[n][sl])
            best[sl] = np.where(u, dist, best[sl])
    return (K, Pm, Vm) if return_votes else (K, Pm)


def predict_k(model, x, device, batch=16, tta=False, return_votes=False, tile=TILE):
    """Rounded k and error probability for inputs x (N, 3, H, W) float32.
    tta=True: 8 dihedral views x {plain, conjugate}; each view's k is mapped back, aligned to the first
    view by its most common difference, and the per-pixel median is taken.
    return_votes=True adds a third array: the share of views whose aligned k equals the final k (1 without TTA).
    Inputs larger than `tile` in either direction go through `predict_k_tiled` (overlapping training size
    windows, stitched to each other); tile=None runs any input whole."""
    if tile and (x.shape[-2] > tile or x.shape[-1] > tile):
        return predict_k_tiled(model, x, device, batch, tta, return_votes, tile=tile)
    import torch

    use_amp, amp_dtype = _amp_ctx(device)
    model.eval()
    views = (
        [(0, False, False)]
        if not tta
        else [(k, f, c) for c in (False, True) for f in (False, True) for k in range(4)]
    )
    ks_all, ps_all, vs_all = [], [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i : i + batch])).to(device)
            kv, pv = [], []
            for k, f, c in views:
                xv = torch.rot90(xb, k, dims=(-2, -1))
                if f:
                    xv = torch.flip(xv, dims=(-1,))
                if c:
                    xv = torch.cat([-xv[:, :1], xv[:, 1:]], 1)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    o = model(xv)
                kk, pp = o.k_continuous.float(), o.residue_prob.float()
                if c:
                    kk = -kk
                if f:
                    kk, pp = torch.flip(kk, dims=(-1,)), torch.flip(pp, dims=(-1,))
                kk, pp = torch.rot90(kk, -k, dims=(-2, -1)), torch.rot90(pp, -k, dims=(-2, -1))
                kv.append(torch.round(kk).cpu().numpy()[:, 0])
                pv.append(pp.cpu().numpy()[:, 0])
            kv = np.stack(kv)  # (V, B, H, W)
            if len(views) > 1:
                for b in range(kv.shape[1]):
                    for v in range(1, kv.shape[0]):
                        kv[v, b] += ri.mode_offset(kv[0, b] - kv[v, b])
                kb = np.round(np.median(kv, axis=0))
            else:
                kb = kv[0]
            ks_all.append(kb)
            ps_all.append(np.mean(pv, axis=0))
            vs_all.append(np.mean(kv == kb[None], axis=0))
    k, p = np.concatenate(ks_all).astype(np.float64), np.concatenate(ps_all)
    return (k, p, np.concatenate(vs_all).astype(np.float32)) if return_votes else (k, p)


def tiles_to_x(tiles):
    return np.stack([tiles["wrapped"] / np.pi, tiles["coherence"], tiles["amplitude"]], 1).astype(
        np.float32
    )


def window_to_x(win, looks=20, coherence_window=5):
    """Network input (P, 3, H, W): psi / pi, measured coherence (0 on no-data, see `ri.load_window`), amplitude."""
    P = len(win["pairs"])
    valid = win.get("valid")
    return np.stack(
        [
            np.stack(
                [
                    win["psi"][j] / np.pi,
                    ri.input_coherence(win["psi"][j], coherence_window, looks, valid),
                    ri.normalize_amplitude(np.exp(win["logamp"][j])),
                ]
            )
            for j in range(P)
        ]
    ).astype(np.float32)


# --------------------------------------------------------------------------------------------- #
# validation + training
# --------------------------------------------------------------------------------------------- #
def validate(model, dl, device, max_batches=None):
    """% correct cycles (one offset per tile removed) in the four strata, on a DataLoader."""
    import torch

    use_amp, amp_dtype = _amp_ctx(device)
    model.eval()
    acc = {s: [0, 0] for s in STRATA}
    with torch.no_grad():
        for bi, b in enumerate(dl):
            if max_batches and bi >= max_batches:
                break
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                o = model(b["x"].to(device))
            kh = torch.round(o.k_continuous.float()).cpu().numpy()[:, 0]
            for i in range(kh.shape[0]):
                r = ri.tile_metrics(
                    kh[i], b["k_true"][i, 0].numpy(), {s: b[s][i, 0].numpy() for s in STRATA[1:]}
                )
                for s, (c, n) in r.items():
                    acc[s][0] += c
                    acc[s][1] += n
    return {f"val_{s}": 100 * c / max(n, 1) for s, (c, n) in acc.items()}


def make_ema(model, decay=0.999):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)


@dataclass
class TrainConfig:
    epochs: int = 60
    lr: float = 3e-4
    warmup_epochs: float = 2.0
    lr_floor: float = 0.05
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    w_region: float = 0.5
    steps_per_epoch: int | None = None  # None = one pass over the simulated loader
    val_max_batches: int | None = None
    # real triplets (v2)
    w_closure: float = 0.0
    w_anchor: float = 0.0
    w_consistency: float = 0.0
    real_ramp_epochs: float = 3.0  # real-loss weights ramp linearly from 0 over this many epochs
    closure_integer: bool = (
        False  # closure on rounded k (straight-through); False = the paper's v2 loss
    )
    closure_deadzone: float = 0.0  # closure residuals below this many cycles are not penalised
    w_integer: float = 0.0  # (k - round(k))^2 on real tiles: keeps k on integers
    # selection
    min_val_high: float = 99.5  # an epoch is eligible only if coherent ground stays this good
    sim_floor_low_moving: float | None = (
        None  # v2: eligible only if sim low+moving stays at least this good
    )

    def as_dict(self):
        return asdict(self)


def _forever(dl):
    while True:
        yield from dl


def train(
    model,
    sim_dl,
    val_dl,
    cfg: TrainConfig,
    ckpt_dir,
    device,
    real_dl=None,
    real_eval=None,
    extra_state=None,
    log=print,
):
    """Train with EMA, select the best EMA checkpoint, resume from `ckpt_dir/last.pt`.

    Selection: without `real_eval`, the highest simulated low+moving accuracy among eligible epochs;
    with `real_eval` (a function model -> closure error %), the lowest held-out real closure among
    eligible epochs. Returns the history (list of dicts)."""
    import torch

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_amp, amp_dtype = _amp_ctx(device)
    ema = make_ema(model, cfg.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    spe = cfg.steps_per_epoch or len(sim_dl)
    total, warm = cfg.epochs * spe, max(1, int(cfg.warmup_epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else cfg.lr_floor
            + (1 - cfg.lr_floor) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    hist, best, start = [], None, 1
    last = ckpt_dir / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        ema.load_state_dict(st["ema_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        sched.load_state_dict(st["scheduler_state_dict"])
        hist, best, start = st["history"], st["best"], st["epoch"] + 1
        log(f"resumed after epoch {st['epoch']}")
    sim_it = _forever(sim_dl)
    real_it = _forever(real_dl) if real_dl is not None else None
    step = (start - 1) * spe
    for epoch in range(start, cfg.epochs + 1):
        t0, run = time.time(), []
        model.train()
        for _ in range(spe):
            b = next(sim_it)
            x, kt = b["x"].to(device, non_blocking=True), b["k_true"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                o = model(x)
            loss, parts = advanced_loss(_Out(o), kt, w_region=cfg.w_region)
            parts = {"sim": float(loss.detach()), **parts}
            if real_it is not None:
                ramp = min(1.0, step / max(1.0, cfg.real_ramp_epochs * spe))
                br = next(real_it)
                xr = br["x"].to(device).flatten(0, 1)  # (B*3, 3, H, W)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    orr = model(xr)
                kcr = orr.k_continuous.float()
                kc3 = kcr.view(-1, 3, *xr.shape[-2:])
                l_real = 0.0
                if cfg.w_closure:
                    lc = ri.closure_loss(
                        kc3,
                        br["psi"].to(device),
                        integer=cfg.closure_integer,
                        deadzone=cfg.closure_deadzone,
                    )
                    l_real = l_real + cfg.w_closure * lc
                    parts["closure"] = float(lc.detach())
                if cfg.w_integer:
                    li = ((kcr - torch.round(kcr)) ** 2).mean()
                    l_real = l_real + cfg.w_integer * li
                    parts["integer"] = float(li.detach())
                if cfg.w_anchor:
                    la = ri.anchor_loss(kc3, br["anchor"].to(device))
                    l_real = l_real + cfg.w_anchor * la
                    parts["anchor"] = float(la.detach())
                if cfg.w_consistency:
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lk = consistency_loss(model, xr, kcr)
                    l_real = l_real + cfg.w_consistency * lk
                    parts["consistency"] = float(lk.detach())
                loss = loss + ramp * l_real
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            run.append(parts)
            step += 1
        v = validate(ema.module, val_dl, device, cfg.val_max_batches)
        rec = {
            "epoch": epoch,
            **{f"loss_{k}": float(np.mean([r[k] for r in run if k in r])) for k in run[0]},
            **v,
            "lr": float(sched.get_last_lr()[0]),
            "minutes": (time.time() - t0) / 60,
        }
        if real_eval is not None:
            rec["real_closure_pct"] = float(real_eval(ema.module))
        eligible = rec["val_high"] >= cfg.min_val_high and (
            cfg.sim_floor_low_moving is None or rec["val_low_moving"] >= cfg.sim_floor_low_moving
        )
        key = -rec["real_closure_pct"] if real_eval is not None else rec["val_low_moving"]
        is_best = eligible and (best is None or key > best["key"])
        if is_best:
            best = {"key": key, "epoch": epoch}
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": ema.module.state_dict(),
                    "val": v,
                    "real_closure_pct": rec.get("real_closure_pct"),
                    "train_config": cfg.as_dict(),
                    **(extra_state or {}),
                },
                ckpt_dir / "best.pt",
            )
        rec["best"] = is_best
        hist.append(rec)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "history": hist,
                "best": best,
            },
            last,
        )
        real_txt = (
            f" | real closure {rec['real_closure_pct']:.3f}%" if real_eval is not None else ""
        )
        log(
            f"epoch {epoch:3d}/{cfg.epochs} | loss {rec['loss_sim']:.4f} | val low+moving {v['val_low_moving']:.2f} "
            f"low+stable {v['val_low_stable']:.2f} high {v['val_high']:.2f}{real_txt} | {rec['minutes']:.1f} min"
            f"{'  *best*' if is_best else ''}"
        )
    return hist


# --------------------------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------------------------- #
def _quiet():
    """Silence pygeofetch's per-call SNAPHU messages."""
    import contextlib
    import io

    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


def load_tiles(path, idx, aug: AugmentConfig | None = None, seed=0):
    """Tiles as arrays. With `aug`, each tile is augmented deterministically (seed + index), e.g. to put
    held-out real noise on a simulated test set; the label is then rebuilt from the new phases."""
    import h5py

    idx = np.asarray(idx)
    with h5py.File(path, "r") as f:
        t = {k: f[k][idx] for k in ri.FLOAT_KEYS + ri.MASK_KEYS}
    if aug is None:
        return t
    src = []
    for j, i in enumerate(idx):
        a = {k: t[k][j] for k in t}
        psi, phi, coh, amp, masks, s = augment_tile(a, aug, np.random.default_rng(seed + int(i)))
        t["wrapped"][j], t["true_unwrapped"][j], t["coherence"][j], t["amplitude"][j] = (
            psi,
            phi,
            coh,
            amp,
        )
        for m in ri.MASK_KEYS:
            t[m][j] = masks[m]
        src.append(s)
    t["source"] = np.array(src)
    return t


def snaphu_tiles(tiles, idx, cache_dir, looks=20, cost="smooth"):
    """SNAPHU cycles (and connected components) for simulated tiles, cached per tile index."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    ks, ccs = [], []
    for j, i in enumerate(idx):
        f = cache / f"{int(i):06d}.npz"
        if not f.exists():
            with _quiet():
                unw, cc = ri.snaphu_unwrap(
                    tiles["wrapped"][j].astype(np.float64),
                    tiles["coherence"][j],
                    None,
                    float(looks),
                    cost,
                )
            np.savez_compressed(
                f,
                k=np.round((unw - tiles["wrapped"][j]) / (2 * np.pi)).astype(np.int16),
                cc=cc.astype(np.int16),
            )
        z = np.load(f)
        ks.append(z["k"].astype(np.float64))
        ccs.append(z["cc"])
    return np.stack(ks), np.stack(ccs)


def score(k_by_method, tiles):
    """Pooled % correct per stratum, plus per-tile (correct, n) for bootstrapping."""
    kt = ri.true_k(tiles["true_unwrapped"], tiles["wrapped"])
    rows = {}
    for name, K in k_by_method.items():
        acc = {s: [0, 0] for s in STRATA}
        per = []
        for i in range(len(kt)):
            r = ri.tile_metrics(K[i], kt[i], {s: tiles[s][i] for s in STRATA[1:]})
            for s, (c, n) in r.items():
                acc[s][0] += c
                acc[s][1] += n
            per.append(r)
        rows[name] = {**{s: 100 * c / max(n, 1) for s, (c, n) in acc.items()}, "_per_tile": per}
    return rows


def score_table(res):
    import pandas as pd

    return pd.DataFrame({k: {s: v[s] for s in STRATA} for k, v in res.items()}).T


def hybrid_all(rule, km, kp, ks, cc, tiles):
    return np.stack(
        [
            ri.apply_hybrid(
                rule,
                km[i],
                ks[i],
                tiles["coherence"][i],
                wrapped=tiles["wrapped"][i].astype(np.float64),
                err_prob=kp[i],
                conncomp=cc[i],
            )
            for i in range(len(ks))
        ]
    )


HYBRID_RULES = [{"rule": "coherence", "threshold": t} for t in (0.05, 0.1, 0.15, 0.2, 0.3)] + [
    {"rule": "coherence + confidence", "threshold": t} for t in (0.15, 0.3, 0.5)
]


def choose_hybrid(km, kp, ks, cc, tiles, max_high_loss=0.2, rules=HYBRID_RULES):
    """The paper's rule: most correct on low coherence over moving ground, losing at most
    `max_high_loss` points on coherent ground against SNAPHU. Returns (rule, table)."""
    import pandas as pd

    base = score({"SNAPHU": ks}, tiles)["SNAPHU"]
    rows = []
    for rule in rules:
        s = score({"h": hybrid_all(rule, km, kp, ks, cc, tiles)}, tiles)["h"]
        rows.append({"rule": json.dumps(rule), **{k: s[k] for k in STRATA}})
    tab = pd.DataFrame(rows)
    ok = tab[tab.high >= base["high"] - max_high_loss]
    return (
        json.loads(
            (ok if len(ok) else tab).sort_values("low_moving", ascending=False).iloc[0].rule
        ),
        tab,
    )


def bootstrap_gain(res, a, b, n_boot=2000, seed=0):
    """Pooled difference a - b (points) per stratum with a 95% bootstrap interval over tiles."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    out = {}
    for s in STRATA[1:]:
        A = np.array([r[s] for r in res[a]["_per_tile"]], float)
        B = np.array([r[s] for r in res[b]["_per_tile"]], float)
        keep = B[:, 1] > 0
        A, B = A[keep], B[keep]
        if not len(A):
            continue
        d = lambda i, A=A, B=B: 100 * (
            A[i, 0].sum() / A[i, 1].sum() - B[i, 0].sum() / B[i, 1].sum()
        )
        boots = [d(rng.integers(0, len(A), len(A))) for _ in range(n_boot)]
        out[s] = {
            "difference": d(np.arange(len(A))),
            "95% low": np.percentile(boots, 2.5),
            "95% high": np.percentile(boots, 97.5),
            "tiles": int(keep.sum()),
        }
    return pd.DataFrame(out).T


def real_closure(model, window_paths, device, looks=20, coherence_window=5, tta=False, batch=12):
    """% of 120 m blocks with a whole-cycle triplet misclosure, pooled over windows (network alone)."""
    bad = tot = 0
    for w in window_paths:
        win = ri.load_window(w)
        k, _ = predict_k(model, window_to_x(win, looks, coherence_window), device, batch, tta)
        pct, n = ri.window_closure_errors(k, win["psi"], win["pairs"], win.get("valid"))
        bad += pct * n / 100
        tot += n
    return 100 * bad / max(tot, 1)


def snaphu_window(win, coh, cache_dir, stem, looks=20, cost="smooth"):
    """SNAPHU cycles for every pair of a real window (cached; same cache layout as the paper's runs)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    P = len(win["pairs"])
    k_sn = np.empty((P,) + win["psi"].shape[1:])
    cc = np.empty(k_sn.shape, np.int16)
    for j in range(P):
        f = cache / f"{stem}_{j:02d}.npz"
        if not f.exists():
            with _quiet():
                unw, c_ = ri.snaphu_unwrap(win["psi"][j], coh[j], None, float(looks), cost)
            np.savez_compressed(
                f,
                k=np.round((unw - win["psi"][j]) / (2 * np.pi)).astype(np.int16),
                cc=c_.astype(np.int16),
            )
        z = np.load(f)
        k_sn[j] = z["k"]
        cc[j] = z["cc"]
    return k_sn, cc


PLANE = " | plane removed"


def real_window_table(
    models,
    window_paths,
    hybrid_rule,
    device,
    snaphu_cache,
    looks=20,
    coherence_window=5,
    plane=False,
):
    """Closure errors on held-out real windows for HyP3's SNAPHU, SNAPHU on the same input, and each
    model alone and in its hybrid. `models`: {name: (model, tta)} or {name: (model, tta, rule)}; without a
    rule a model uses `hybrid_rule`. With `plane`, every method is also scored with each triplet's planar
    closure ramp removed (`ri.triplet_planes`, data only), as f"{name}{PLANE}"; the per-window table then has
    "triplets with a plane removed" and "triplets". Returns (pooled, per window)."""
    import pandas as pd

    rows = []
    for w in window_paths:
        win = ri.load_window(w)
        x = window_to_x(win, looks, coherence_window)
        coh = x[:, 1]
        k_sn, cc = snaphu_window(win, coh, snaphu_cache, Path(w).stem, looks)
        k_hyp3 = np.where(win["k_hyp3"] > -128, win["k_hyp3"], np.nan).astype(np.float64)
        Ks = {
            "no unwrapping (k = 0)": np.zeros_like(
                k_sn, dtype=np.float64
            ),  # the floor: on pure noise
            "HyP3 SNAPHU (reliable px)": k_hyp3,
            "SNAPHU": k_sn,
        }  # closure rewards doing nothing
        for name, spec in models.items():
            m, tta = spec[0], spec[1]
            rule = spec[2] if len(spec) > 2 else hybrid_rule
            km, kp = predict_k(m, x, device, 12, tta)
            Ks[name] = km
            Ks[f"{name} hybrid"] = np.stack(
                [
                    ri.apply_hybrid(
                        rule,
                        km[j],
                        k_sn[j],
                        coh[j],
                        wrapped=win["psi"][j],
                        err_prob=kp[j],
                        conncomp=cc[j],
                    )
                    for j in range(len(km))
                ]
            )
        row = {"window": Path(w).stem}
        variants = [("", None)]
        if plane:
            planes, info = ri.triplet_planes(win["psi"], win["pairs"], win.get("valid"))
            variants.append((PLANE, planes))
            row["triplets with a plane removed"] = sum(i["removed"] for i in info)
            row["triplets"] = len(info)
        for suffix, pl in variants:
            for name, K in Ks.items():
                pct, n = ri.window_closure_errors(
                    K, win["psi"], win["pairs"], win.get("valid"), planes=pl
                )
                row[name + suffix] = pct
                row[f"{name}{suffix} blocks"] = n
        rows.append(row)
    per = pd.DataFrame(rows)
    names = [
        c
        for c in per.columns
        if c not in ("window", "triplets with a plane removed", "triplets")
        and not c.endswith(" blocks")
    ]
    pooled = pd.Series(
        {
            n: (
                100 * (per[n] * per[f"{n} blocks"] / 100).sum() / per[f"{n} blocks"].sum()
                if per[f"{n} blocks"].sum() > 0
                else np.nan
            )
            for n in names
        }
    )  # NaN: no reference (e.g. no HyP3)
    return pooled, per


def real_agreement_table(
    models, window_paths, device, snaphu_cache, looks=20, coherence_window=5, min_agree=95.0
):
    """Closure is necessary, not sufficient: a consistently wrong unwrapping (e.g. the same missed fringe in
    every pair of a triplet) also closes. This puts closure next to agreement with HyP3's own SNAPHU cycles
    on its reliable pixels (one offset per pair removed), with "no unwrapping" (k = 0) as the floor.

    `models`: {name: (model, tta, ...)}; extra tuple entries (a hybrid rule) are ignored, networks run alone.
    Returns one row per method, pooled over windows: closure %, mean / worst agreement over pairs (%),
    pairs below `min_agree` and the median k range (max - min) per pair."""
    import pandas as pd

    acc = {}
    for w in window_paths:
        win = ri.load_window(w)
        x = window_to_x(win, looks, coherence_window)
        k_sn, _ = snaphu_window(win, x[:, 1], snaphu_cache, Path(w).stem, looks)
        Ks = {"no unwrapping (k = 0)": np.zeros_like(k_sn), "SNAPHU": k_sn}
        for name, spec in models.items():
            Ks[name] = predict_k(spec[0], x, device, 12, spec[1])[0]
        rel = win["k_hyp3"] > -128
        kh = win["k_hyp3"].astype(np.float64)
        for name, K in Ks.items():
            pct, n = ri.window_closure_errors(K, win["psi"], win["pairs"], win.get("valid"))
            a = acc.setdefault(name, {"bad": 0.0, "blocks": 0, "agree": [], "range": []})
            a["bad"] += pct * n / 100
            a["blocks"] += n
            for j in range(len(K)):
                d = (K[j] - kh[j])[rel[j]]
                if d.size:
                    a["agree"].append(100 * np.mean(d - ri.mode_offset(d) == 0))
                a["range"].append(float(np.ptp(K[j])))
    rows = {
        name: {
            "closure errors %": 100 * a["bad"] / max(1, a["blocks"]),
            "agree with HyP3 %": float(np.mean(a["agree"])) if a["agree"] else np.nan,
            "worst pair %": float(np.min(a["agree"])) if a["agree"] else np.nan,
            f"pairs < {min_agree:g}%": int(np.sum(np.array(a["agree"]) < min_agree)),
            "pairs": len(a["agree"]),
            "median k range": float(np.median(a["range"])),
        }
        for name, a in acc.items()
    }
    return pd.DataFrame(rows).T


COHERENCE_BINS = (0.0, 0.2, 0.3, 0.4, 0.6, 1.01)


def closure_maps(k_by_pair, psi, pairs, block=3, valid=None, planes=None):
    """[((a, b, c), closure)] per triplet: block-mean (120 m) closure in radians after removing the triplet's
    median, exactly as `ri.window_closure_errors` counts it (|closure| > pi = a whole-cycle misclosure).
    `valid` (H, W): pixels outside it are ignored (blocks with none left are NaN). `planes`: per-triplet ramps
    from `ri.triplet_planes` to remove as well (None entries: none)."""
    u = psi + 2 * np.pi * k_by_pair
    if valid is not None:
        u = np.where(valid, u, np.nan)
    ub = ri.block_mean(u, block)
    out = []
    for t, (a, b, c) in enumerate(ri.triplets_of(pairs)):
        cl = ub[a] + ub[b] - ub[c]
        if planes is not None and planes[t] is not None:
            cl = cl - planes[t]
        ok = np.isfinite(cl)
        out.append(((a, b, c), cl - np.median(cl[ok]) if ok.sum() >= 10 else cl * np.nan))
    return out


def _real_cycles(models, win, x, device, snaphu_cache, stem, looks):
    k_sn, _ = snaphu_window(win, x[:, 1], snaphu_cache, stem, looks)
    rel = win["k_hyp3"] > -128
    K = {
        "no unwrapping (k = 0)": np.zeros_like(k_sn, dtype=np.float64),
        "SNAPHU": k_sn.astype(np.float64),
        "HyP3 SNAPHU (reliable px)": np.where(rel, win["k_hyp3"], np.nan).astype(np.float64),
    }
    for name, spec in models.items():
        K[name] = predict_k(spec[0], x, device, 12, spec[1])[0].astype(np.float64)
    return K, rel


def real_closure_breakdown(
    models,
    main,
    window_paths,
    device,
    snaphu_cache,
    looks=20,
    coherence_window=5,
    bins=COHERENCE_BINS,
    plane=False,
):
    """Where on real data do closure errors happen, and where do `main` (a key of `models`, network alone)
    and SNAPHU differ?

    Returns (by_coherence, disagreement):
    * by_coherence: closure errors % of 120 m blocks per method, binned by the lowest block coherence of the
      triplet's three pairs, with the block count;
    * disagreement: pixels (binned by their coherence) where `main` and SNAPHU give different cycles after one
      offset per pair, and, on HyP3's reliable pixels, which of the two matches HyP3 (itself SNAPHU, so biased
      towards SNAPHU).
    With `plane`, by_coherence also has every method with each triplet's planar closure ramp removed, as
    f"{name}{PLANE}" (see `real_window_table`)."""
    import pandas as pd

    lab = [f"{lo:.1f}-{min(hi, 1.0):.1f}" for lo, hi in itertools.pairwise(bins)]
    rc, rd = [], []
    for w in window_paths:
        win = ri.load_window(w)
        x = window_to_x(win, looks, coherence_window)
        coh = x[:, 1]
        K, rel = _real_cycles(models, win, x, device, snaphu_cache, Path(w).stem, looks)
        cb = ri.block_mean(coh, 3)
        variants = [("", None)]
        if plane:
            variants.append(
                (PLANE, ri.triplet_planes(win["psi"], win["pairs"], win.get("valid"))[0])
            )
        for suffix, pl in variants:
            for name, k in K.items():
                for (a, b, c), cl in closure_maps(
                    k, win["psi"], win["pairs"], valid=win.get("valid"), planes=pl
                ):
                    cmin = np.minimum(np.minimum(cb[a], cb[b]), cb[c])
                    ok = np.isfinite(cl)
                    for i, (lo, hi) in enumerate(itertools.pairwise(bins)):
                        m = ok & (cmin >= lo) & (cmin < hi)
                        rc.append(
                            {
                                "method": name + suffix,
                                "lowest coherence": lab[i],
                                "bad": int((np.abs(cl[m]) > np.pi).sum()),
                                "n": int(m.sum()),
                            }
                        )
        kn, ks, kh = K[main], K["SNAPHU"], K["HyP3 SNAPHU (reliable px)"]
        for j in range(len(ks)):
            d = kn[j] - ks[j]
            dis = (d - ri.mode_offset(d)) != 0
            r = rel[j]
            dn = kn[j] - kh[j]
            dn = dn - ri.mode_offset(dn[r])
            ds = ks[j] - kh[j]
            ds = ds - ri.mode_offset(ds[r])
            for i, (lo, hi) in enumerate(itertools.pairwise(bins)):
                m = (coh[j] >= lo) & (coh[j] < hi) & win["valid"]
                q = dis & m & r
                rd.append(
                    {
                        "coherence": lab[i],
                        "pixels": int(m.sum()),
                        "differ": int((dis & m).sum()),
                        "differ, HyP3 reliable": int(q.sum()),
                        f"{main} = HyP3": int((q & (dn == 0)).sum()),
                        "SNAPHU = HyP3": int((q & (ds == 0)).sum()),
                    }
                )
    c = pd.DataFrame(rc).groupby(["lowest coherence", "method"])[["bad", "n"]].sum()
    order = [m + sfx for sfx in ("", PLANE) for m in K if m + sfx in c.index.get_level_values(1)]
    by = (100 * c.bad / c.n.where(c.n > 0)).unstack()[order]
    by["blocks"] = c.n.unstack()["SNAPHU"]
    dis = pd.DataFrame(rd).groupby("coherence").sum()
    dis.insert(2, "differ %", 100 * dis["differ"] / dis["pixels"].where(dis["pixels"] > 0))
    return by, dis


def plot_worst_triplet(
    models, main, window_path, device, snaphu_cache, looks=20, coherence_window=5
):
    """Figures for SNAPHU's worst triplet in one real window: (inputs, closure).
    inputs: per pair ψ, measured coherence, SNAPHU k, `main` k (aligned to SNAPHU by one offset) and their
    difference. closure: the triplet's 120 m closure for SNAPHU, HyP3, and every model alone."""
    import matplotlib.pyplot as plt

    win = ri.load_window(window_path)
    x = window_to_x(win, looks, coherence_window)
    coh = x[:, 1]
    K, _ = _real_cycles(models, win, x, device, snaphu_cache, Path(window_path).stem, looks)
    t, _ = max(
        closure_maps(K["SNAPHU"], win["psi"], win["pairs"], valid=win.get("valid")),
        key=lambda m: np.nansum(np.abs(m[1]) > np.pi),
    )
    P = win["pairs"]
    f1, ax = plt.subplots(3, 5, figsize=(21, 13), constrained_layout=True)
    for r, j in enumerate(t):
        ks = K["SNAPHU"][j] - ri.mode_offset(K["SNAPHU"][j])
        kn = K[main][j] - ri.mode_offset(K[main][j] - ks)
        vmin, vmax = np.percentile(ks, 0.5) - 0.5, np.percentile(ks, 99.5) + 0.5
        ax[r, 0].imshow(win["psi"][j], cmap="twilight", vmin=-np.pi, vmax=np.pi)
        ax[r, 0].set_title(f"ψ  {P[j][0]} → {P[j][1]}", fontsize=10)
        ax[r, 1].imshow(coh[j], cmap="gray", vmin=0, vmax=1)
        ax[r, 1].set_title(f"measured coherence (median {np.median(coh[j]):.2f})", fontsize=10)
        ax[r, 2].imshow(ks, cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax[r, 2].set_title("SNAPHU cycles k", fontsize=10)
        ax[r, 3].imshow(kn, cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax[r, 3].set_title(f"{main} cycles k (network alone)", fontsize=10)
        ax[r, 4].imshow(kn - ks, cmap="PiYG", vmin=-2, vmax=2, interpolation="nearest")
        ax[r, 4].set_title(
            f"{main} − SNAPHU: {100 * np.mean(kn != ks):.2f}% px differ", fontsize=10
        )
    for a_ in ax.ravel():
        a_.set_xticks([])
        a_.set_yticks([])
    a, b, c = t
    f1.suptitle(
        f"{Path(window_path).stem} (held out), SNAPHU's worst triplet: {P[a][0]}→{P[a][1]} + {P[b][0]}→{P[b][1]} − {P[c][0]}→{P[c][1]}",
        fontsize=12,
    )
    show = ["SNAPHU", "HyP3 SNAPHU (reliable px)"] + list(models)
    f2, ax = plt.subplots(1, len(show), figsize=(4.6 * len(show), 5), constrained_layout=True)
    for i, name in enumerate(show):
        cl = dict(closure_maps(K[name], win["psi"], win["pairs"], valid=win.get("valid")))[t]
        ok = np.isfinite(cl)
        im = ax[i].imshow(
            cl / (2 * np.pi), cmap="RdBu_r", vmin=-1.5, vmax=1.5, interpolation="nearest"
        )
        ax[i].set_title(
            f"{name}\n{100 * np.mean(np.abs(cl[ok]) > np.pi):.2f}% blocks misclose", fontsize=11
        )
        ax[i].set_xticks([])
        ax[i].set_yticks([])
    f2.colorbar(
        im,
        ax=ax,
        shrink=0.8,
        label="triplet closure (cycles): 0 = consistent, ±1 = a whole fringe wrong",
    )
    return f1, f2


def _cblock(z, b=3):
    h, w = (z.shape[-2] // b) * b, (z.shape[-1] // b) * b
    return z[..., :h, :w].reshape(z.shape[:-2] + (h // b, b, w // b, b)).sum(axis=(-3, -1))


def closure_phase_bias(
    window_paths,
    looks=20,
    coherence_window=5,
    models=None,
    device=None,
    snaphu_cache=None,
    bins=(0.0, 0.2, 0.3, 0.4, 1.01),
    smooth_blocks=6.0,
    min_resultant=0.15,
):
    """Closure phase bias against the whole-cycle threshold of the closure metric.

    For any unwrapping u = psi + 2 pi k, the triplet closure is C = Xi + 2 pi N with Xi = W(psi_ab + psi_bc - psi_ac)
    (the wrapped closure phase: data only, the same for every unwrapper) and N an integer (the unwrapping's
    choice). The metric flags |C - triplet median| > pi, so it counts only N != 0 where |Xi - median| stays below pi.
    This measures how close Xi comes to pi at 120 m.

    Returns a dict of DataFrames:
    * "identity": max |non-integer part| of (C - Xi) / 2 pi per method (SNAPHU and each model, if `models` and
      `snaphu_cache` are given); ~1e-15 proves the fractional closure is untouched by unwrapping;
    * "triplet_wide": |the closure phase common to the whole triplet| (removed by the metric), rad;
    * "by_coherence": the 120 m closure phase after removing it, by the lowest coherence of the triplet: median,
      p95, p99 and % of blocks above pi/2, 3 pi/4 and 0.9 pi;
    * "systematic": the spatially smooth part (Gaussian of `smooth_blocks` 120 m blocks), i.e. soil-moisture-like
      bias as opposed to decorrelation noise: p95 and max per triplet, summarised.

    A common or smooth closure phase is only defined where the averaged phasor is not ~0: averaging pure noise
    gives a resultant ~1/sqrt(n) whose angle is arbitrary (anything up to pi). So the triplet-wide phase counts
    only when its resultant |mean exp(i Xi)| >= max(min_resultant, 3/sqrt(blocks)), and the smooth part only on
    blocks whose smoothed resultant >= min_resultant (3x the noise level of a 6-block Gaussian, ~450 blocks:
    1/sqrt(450) ~ 0.05). Triplets / blocks below are reported as "undefined (noise)" instead of as a bias.
    No-data pixels are left out. (Silesia 2017, A175: the systematic part still reaches pi after this gate, and
    it is real: triplets such as 10-13 > 10-25 > 11-06 carry a planar ramp of ~1 cycle north-south per 10 km
    window, in every window, i.e. a pair-wise ramp from the processing that no closure can cancel.)
    """
    import pandas as pd
    from scipy.ndimage import gaussian_filter

    wrap = lambda a: np.angle(np.exp(1j * a))
    ident, wide, sysm, dev_by = [], [], [], {}
    for w in window_paths:
        win = ri.load_window(w)
        psi = win["psi"]
        valid = win["valid"]
        x = window_to_x(win, looks, coherence_window)
        cb = ri.block_mean(x[:, 1], 3)
        vb = _cblock(valid.astype(np.float64)) > 0  # blocks with any data
        K = {}
        if snaphu_cache is not None:
            K["SNAPHU"] = snaphu_window(win, x[:, 1], snaphu_cache, Path(w).stem, looks)[0]
        for name, spec in (models or {}).items():
            K[name] = predict_k(spec[0], x, device, 12, spec[1])[0]
        for a, b, c in ri.triplets_of(win["pairs"]):
            xi = wrap(psi[a] + psi[b] - psi[c])
            for name, k in K.items():
                r = (
                    (psi[a] + 2 * np.pi * k[a])
                    + (psi[b] + 2 * np.pi * k[b])
                    - (psi[c] + 2 * np.pi * k[c])
                    - xi
                ) / (2 * np.pi)
                ident.append(
                    {
                        "method": name,
                        "max |non-integer part|": float(np.max(np.abs(r - np.round(r)))),
                    }
                )
            xb = np.angle(_cblock(np.where(valid, np.exp(1j * xi), 0)))
            zb = np.where(vb, np.exp(1j * xb), 0)
            mean = zb.sum() / max(vb.sum(), 1)
            med = np.angle(mean)
            defined = abs(mean) >= max(min_resultant, 3 / np.sqrt(max(vb.sum(), 1)))
            dev = wrap(xb - med)
            wide.append(abs(med) if defined else np.nan)
            zd = np.where(vb, np.exp(1j * dev), 0)
            zs = gaussian_filter(zd.real, smooth_blocks) + 1j * gaussian_filter(
                zd.imag, smooth_blocks
            )
            ns = gaussian_filter(vb.astype(np.float64), smooth_blocks)
            rs = np.abs(zs) / np.maximum(ns, 1e-9)  # smoothed resultant (data blocks only)
            ok = vb & (rs >= min_resultant)
            asm = np.abs(np.angle(zs))[ok]
            sysm.append(
                (np.percentile(asm, 95), asm.max(), ok.sum() / max(vb.sum(), 1))
                if asm.size
                else (np.nan, np.nan, 0.0)
            )
            cmin = np.where(vb, np.minimum(np.minimum(cb[a], cb[b]), cb[c]), np.nan)
            for lo, hi in itertools.pairwise(bins):
                s = (cmin >= lo) & (cmin < hi)
                if s.any():
                    dev_by.setdefault(f"{lo:.1f}-{min(hi, 1.0):.1f}", []).append(np.abs(dev[s]))
    rows = []
    for cbin, parts in sorted(dev_by.items()):
        d = np.concatenate(parts)
        rows.append(
            {
                "lowest coherence": cbin,
                "blocks": d.size,
                "median (rad)": np.median(d),
                "p95": np.percentile(d, 95),
                "p99": np.percentile(d, 99),
                "> pi/2 %": 100 * np.mean(d > np.pi / 2),
                "> 3pi/4 %": 100 * np.mean(d > 3 * np.pi / 4),
                "> 0.9 pi %": 100 * np.mean(d > 0.9 * np.pi),
            }
        )
    wide = np.array(wide, float)
    sysm = np.array(sysm, float).reshape(-1, 3)
    nanstat = lambda f, a: float(f(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan
    return {
        "identity": pd.DataFrame(ident).groupby("method").max() if ident else pd.DataFrame(),
        "triplet_wide": pd.Series(
            {
                "triplets": len(wide),
                "undefined (noise) %": 100 * float(np.mean(~np.isfinite(wide))),
                "median (rad)": nanstat(np.median, wide),
                "p95": nanstat(lambda a: np.percentile(a, 95), wide),
                "max": nanstat(np.max, wide),
            }
        ),
        "by_coherence": pd.DataFrame(rows).set_index("lowest coherence"),
        "systematic": pd.Series(
            {
                "p95 of each triplet, median (rad)": nanstat(np.median, sysm[:, 0]),
                "p95, worst triplet": nanstat(np.max, sysm[:, 0]),
                "max, median over triplets": nanstat(np.median, sysm[:, 1]),
                "max, worst triplet": nanstat(np.max, sysm[:, 1]),
                "worst / pi": nanstat(np.max, sysm[:, 1]) / np.pi,
                "defined blocks %": 100 * float(np.mean(sysm[:, 2])),
            }
        ),
    }


# --------------------------------------------------------------------------------------------- #
# trust: error head + TTA votes + triplet closure, and their calibration
# --------------------------------------------------------------------------------------------- #
TRUSTED, CHECK, NOT_TRUSTED = 2, 1, 0
TRUST_NAMES = {TRUSTED: "trusted", CHECK: "check", NOT_TRUSTED: "not trusted"}
P_ERR_BINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001)
VOTE_BINS = (0.0, 0.5, 0.75, 0.875, 1.0, 1.0001)  # 16 views: <8, 8-11, 12-13, 14-15, 16 of 16


def closure_flags(k_by_pair, psi, pairs, block=3, valid=None):
    """Per pair and pixel, the number of triplets containing that pair whose 120 m block misclosure exceeds pi
    (exactly the blocks `ri.window_closure_errors` counts), and per pair the number of triplets containing it.
    A flagged block says that one of the triplet's three pairs is a whole cycle off there; closure cannot say
    which, so all three are flagged (conservative). Pixels in the cropped edge (shape not a multiple of
    `block`) and pairs in no triplet get -1 (not checkable)."""
    P, H, W = k_by_pair.shape
    hb, wb = H // block, W // block
    flags = np.zeros((P, hb, wb), np.int16)
    n_tri = np.zeros(P, np.int16)
    for (a, b, c), cl in closure_maps(k_by_pair, psi, pairs, block, valid):
        bad = (np.abs(np.nan_to_num(cl)) > np.pi).astype(np.int16)
        for j in (a, b, c):
            flags[j] += bad
            n_tri[j] += 1
    out = np.full((P, H, W), -1, np.int16)
    out[:, : hb * block, : wb * block] = np.repeat(np.repeat(flags, block, 1), block, 2)
    out[n_tri == 0] = -1
    if valid is not None:
        out[:, ~valid] = -1  # no data: not checkable
    return out, n_tri


def trust_level(p_err, votes, flags=None, p_trust=0.2, vote_trust=1.0, vote_reject=0.75):
    """Per-pixel trust from the three checks (all thresholds are the defaults documented in notebook 01).
    * not trusted: fewer than vote_reject of the TTA views agree, or (if `flags` is given) the pixel's 120 m
      block fails closure in some triplet;
    * trusted: p < p_trust and votes >= vote_trust and (if `flags`) closure was checked and passed;
    * check: everything else (including pixels closure could not check).
    The error head only separates trusted from check; it does not reject. A calibrated head on this problem rarely
    exceeds ~0.3 (notebook 01, simulated tiles: p >= 0.3 on 0.07 % of pixels, 38 % wrong; real windows: max 0.27),
    and an earlier p >= 0.5 rule fired only on ~0.004 % of simulated pixels, 95 % of them right.
    p_trust = 0.2 is set on simulation: below it 1.7 % of pixels are wrong, at or above it 29 %.
    Without `flags` this is the network's own view of itself, which closure can then validate independently.
    """
    lvl = np.full(p_err.shape, CHECK, np.int8)
    bad = votes < vote_reject
    good = (p_err < p_trust) & (votes >= vote_trust)
    if flags is not None:
        bad |= flags > 0
        good &= flags == 0
    lvl[good] = TRUSTED
    lvl[bad] = NOT_TRUSTED
    return lvl


def auc(score, target):
    """Area under the ROC curve: the probability that a random wrong pixel scores higher than a random right
    one (0.5 = no information, 1 = perfect ranking). Mann-Whitney U with ties counted half."""
    from scipy.stats import rankdata

    score = np.asarray(score, np.float64).ravel()
    target = np.asarray(target, bool).ravel()
    n1 = int(target.sum())
    n0 = target.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[target].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _binned(values, bins, columns, labels=None):
    import pandas as pd

    idx = np.clip(np.digitize(values, bins) - 1, 0, len(bins) - 2)
    labels = labels or [f"{lo:.2f}-{min(hi, 1.0):.2f}" for lo, hi in itertools.pairwise(bins)]
    rows = []
    for i, lab in enumerate(labels):
        m = idx == i
        if not m.any():
            continue
        r = {"bin": lab, "pixels %": 100 * m.mean()}
        for name, (arr, valid) in columns.items():
            mm = m & valid
            r[name] = 100 * arr[mm].mean() if mm.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("bin")


VOTE_LABELS = ["< 8 of 16", "8-11", "12-13", "14-15", "16 of 16"]


def _risk(p_err, votes):
    """Combined network risk: 1 - P(head says right) * share of views agreeing."""
    return 1.0 - (1.0 - p_err) * votes


def trust_calibration_sim(model, tiles, device, batch=12):
    """Calibration against EXACT labels (simulated test tiles, one offset per tile removed, as the error head
    was trained). Returns a dict of DataFrames:
    * "error_head": by predicted p: pixels %, mean predicted p (%) and actual wrong % (a calibrated head has
      the two equal);
    * "votes": by TTA agreement: actual wrong %;
    * "levels": the network's trust levels (no closure on single pairs): pixels % and wrong %;
    * "auc": how well each signal ranks wrong pixels above right ones, with coherence as the baseline any
      signal must beat. Also returns the overall wrong % of the TTA result."""
    import pandas as pd

    x = tiles_to_x(tiles)
    k, p, v = predict_k(model, x, device, batch, tta=True, return_votes=True)
    kt = ri.true_k(tiles["true_unwrapped"], tiles["wrapped"])
    wrong = np.stack([(k[i] - kt[i] - ri.mode_offset(k[i] - kt[i])) != 0 for i in range(len(k))])
    allv = np.ones(wrong.shape, bool)
    coh = tiles["coherence"]
    head = _binned(p, P_ERR_BINS, {"predicted p %": (p, allv), "actual wrong %": (wrong, allv)})
    votes = _binned(v, VOTE_BINS, {"actual wrong %": (wrong, allv)}, VOTE_LABELS)
    lvl = trust_level(p, v)
    levels = pd.DataFrame(
        [
            {
                "level": TRUST_NAMES[L],
                "pixels %": 100 * (lvl == L).mean(),
                "actual wrong %": 100 * wrong[lvl == L].mean() if (lvl == L).any() else np.nan,
                "share of all wrong pixels %": 100
                * (wrong & (lvl == L)).sum()
                / max(1, wrong.sum()),
            }
            for L in (TRUSTED, CHECK, NOT_TRUSTED)
        ]
    ).set_index("level")
    a = pd.Series(
        {
            "coherence alone (baseline)": auc(-coh, wrong),
            "error head": auc(p, wrong),
            "TTA disagreement": auc(-v, wrong),
            "combined risk": auc(_risk(p, v), wrong),
        },
        name="AUC",
    )
    return {
        "error_head": head,
        "votes": votes,
        "levels": levels,
        "auc": a,
        "wrong %": 100 * wrong.mean(),
    }


def trust_maps(model, win, device, looks=20, coherence_window=5, batch=12):
    """Everything needed for one real window's trust map: k (TTA), error-head p, vote share, closure flags,
    measured coherence and the final trust level (with closure)."""
    x = window_to_x(win, looks, coherence_window)
    k, p, v = predict_k(model, x, device, batch, tta=True, return_votes=True)
    flags, n_tri = closure_flags(k, win["psi"], win["pairs"], valid=win.get("valid"))
    level = trust_level(p, v, np.maximum(flags, 0))
    level[(flags < 0) & (level == TRUSTED)] = CHECK  # closure could not check it: at most "check"
    return {
        "k": k,
        "p_err": p,
        "votes": v,
        "flags": flags,
        "n_triplets": n_tri,
        "coherence": x[:, 1],
        "level": level,
    }


def trust_calibration_real(
    model, window_paths, device, looks=20, coherence_window=5, save_dir=None
):
    """Calibration on REAL data, where no exact labels exist. Two independent references:
    * closure (no ground truth, independent of the network's self-assessment): is the pixel's 120 m block
      flagged in some triplet containing its pair?
    * HyP3's SNAPHU cycles on its reliable pixels (one offset per pair removed). HyP3 is itself SNAPHU, so it
      is a reference, not truth, and is weakest exactly where the network is meant to help.
    Returns a dict of DataFrames: "error_head" and "votes" (by bin: pixels %, closure-flagged %, differs from
    HyP3 %), "levels" (the network's own levels WITHOUT closure, validated by closure and HyP3; then the final
    levels WITH closure), "auc" (per signal, against both references, coherence as baseline) and "maps"
    (the per-window arrays, also saved as npz to `save_dir`)."""
    import pandas as pd

    P, V, F, D, R, C, L0, L = [], [], [], [], [], [], [], []
    maps = {}
    for w in window_paths:
        win = ri.load_window(w)
        t = trust_maps(model, win, device, looks, coherence_window)
        maps[Path(w).stem] = t
        rel = win["k_hyp3"] > -128
        kh = win["k_hyp3"].astype(np.float64)
        diff = np.zeros(t["k"].shape, bool)
        for j in range(len(t["k"])):
            d = t["k"][j] - kh[j]
            diff[j] = (d - ri.mode_offset(d[rel[j]])) != 0
        P.append(t["p_err"])
        V.append(t["votes"])
        F.append(t["flags"])
        D.append(diff)
        R.append(rel)
        C.append(t["coherence"])
        L0.append(trust_level(t["p_err"], t["votes"]))
        L.append(t["level"])
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                Path(save_dir) / f"trust_{Path(w).stem}.npz",
                **{k: v for k, v in t.items()},
                pairs=np.array(win["pairs"]),
            )
    p, v, f, d, rel, coh, l0, lv = (np.concatenate(a) for a in (P, V, F, D, R, C, L0, L))
    chk = f >= 0
    flagged = f > 0
    cols = {"closure-flagged %": (flagged, chk), "differs from HyP3 %": (d, rel)}
    head = _binned(p, P_ERR_BINS, cols)
    votes = _binned(v, VOTE_BINS, cols, VOTE_LABELS)

    def lev(levels, title):
        return pd.DataFrame(
            [
                {
                    "levels": title,
                    "level": TRUST_NAMES[K],
                    "pixels %": 100 * (levels == K).mean(),
                    "closure-flagged %": (
                        100 * flagged[(levels == K) & chk].mean()
                        if ((levels == K) & chk).any()
                        else np.nan
                    ),
                    "differs from HyP3 %": (
                        100 * d[(levels == K) & rel].mean()
                        if ((levels == K) & rel).any()
                        else np.nan
                    ),
                    "share of all flagged pixels %": 100
                    * (flagged & (levels == K)).sum()
                    / max(1, flagged.sum()),
                }
                for K in (TRUSTED, CHECK, NOT_TRUSTED)
            ]
        )

    levels = pd.concat(
        [lev(l0, "network only (closure as independent test)"), lev(lv, "final (with closure)")]
    ).set_index(["levels", "level"])
    a = pd.DataFrame(
        {
            ref: {
                "coherence alone (baseline)": auc(-coh[m], y[m]),
                "error head": auc(p[m], y[m]),
                "TTA disagreement": auc(-v[m], y[m]),
                "combined risk": auc(_risk(p[m], v[m]), y[m]),
            }
            for ref, (y, m) in {
                "vs closure flag": (flagged, chk),
                "vs HyP3 differs": (d, rel),
            }.items()
        }
    )
    return {
        "error_head": head,
        "votes": votes,
        "levels": levels,
        "auc": a,
        "maps": maps,
        "flagged %": 100 * flagged[chk].mean(),
        "differs %": 100 * d[rel].mean(),
    }


def plot_trust_map(t, win_name, pair_index=None):
    """One pair of one window: wrapped phase, k, error head p, TTA votes, closure flags, final trust level.
    Default pair: the one with the most closure-flagged pixels (the most interesting)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    j = int(np.argmax((t["flags"] > 0).sum(axis=(1, 2)))) if pair_index is None else pair_index
    fig, ax = plt.subplots(1, 6, figsize=(24, 4.4), constrained_layout=True)
    panels = [
        (t["coherence"][j], "measured coherence", "gray", 0, 1),
        (t["k"][j], "k (TTA median)", "RdBu_r", None, None),
        (t["p_err"][j], "error head: P(k wrong)", "magma", 0, 1),
        (t["votes"][j], "TTA: share of 16 views agreeing", "viridis", 0.5, 1),
        (
            np.clip(t["flags"][j], -1, 3),
            "closure: failed triplets (grey = not checkable)",
            ListedColormap(["0.7", "white", "#fc9272", "#de2d26", "#67000d"]),
            -1.5,
            3.5,
        ),
        (
            t["level"][j],
            "trust: 0 not trusted, 1 check, 2 trusted",
            ListedColormap(["#d62728", "#ffbf00", "#2ca02c"]),
            0,
            2,
        ),
    ]
    for a_, (img, title, cmap, lo, hi) in zip(ax, panels):
        im = a_.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        a_.set_title(title, fontsize=9)
        a_.set_xticks([])
        a_.set_yticks([])
        fig.colorbar(im, ax=a_, shrink=0.8)
    fig.suptitle(
        f"{win_name}, pair {j}: trusted {100 * (t['level'][j] == TRUSTED).mean():.1f}%, check {100 * (t['level'][j] == CHECK).mean():.1f}%, "
        f"not trusted {100 * (t['level'][j] == NOT_TRUSTED).mean():.1f}%"
    )
    return fig


# ---------------------------------------------------------------- print-size figures for the IGARSS paper
PAPER_WIDTH_IN = 7.16  # IEEEtran two-column text width: figure* spans it at 1:1, so 8 pt stays 8 pt
PAPER_LABELS = {
    "SNAPHU": "SNAPHU (same input)",
    "HyP3 SNAPHU (reliable px)": "HyP3 (reliable pixels)",
    "v1-adv": "Network",
    "v1-adv + TTA": "Network + TTA",
    "paper v1": "Earlier network",
}


def _paper_rc():
    """rcParams for figures drawn at their printed size: 8 pt text, 7 pt ticks, thin frames."""
    return {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.5,
        "savefig.dpi": 300,
        "figure.dpi": 150,
        "pdf.fonttype": 42,
    }


def plot_worst_triplet_paper(
    models, window_path, device, snaphu_cache, looks=20, coherence_window=5, show=None, labels=None
):
    """IGARSS Fig. 1: closure of SNAPHU's worst triplet in one window, one row of panels at print width.
    show: the methods to draw, in order (keys of `_real_cycles`'s K); default SNAPHU, HyP3 and every model
    except 'paper v1'. Each title gives the share of 120 m blocks that misclose. Returns the figure.
    """
    import matplotlib.pyplot as plt

    labels = {**PAPER_LABELS, **(labels or {})}
    win = ri.load_window(window_path)
    x = window_to_x(win, looks, coherence_window)
    K, _ = _real_cycles(models, win, x, device, snaphu_cache, Path(window_path).stem, looks)
    valid = win.get("valid")
    t, _ = max(
        closure_maps(K["SNAPHU"], win["psi"], win["pairs"], valid=valid),
        key=lambda m: np.nansum(np.abs(m[1]) > np.pi),
    )
    show = show or (
        ["SNAPHU", "HyP3 SNAPHU (reliable px)"] + [m for m in models if m != "paper v1"]
    )
    with plt.rc_context(_paper_rc()):
        fig, ax = plt.subplots(
            1, len(show), figsize=(PAPER_WIDTH_IN, 2.05), constrained_layout=True
        )
        for a_, name in zip(np.atleast_1d(ax), show):
            cl = dict(closure_maps(K[name], win["psi"], win["pairs"], valid=valid))[t]
            ok = np.isfinite(cl)
            im = a_.imshow(
                cl / (2 * np.pi), cmap="RdBu_r", vmin=-1.5, vmax=1.5, interpolation="nearest"
            )
            a_.set_title(
                f"{labels.get(name, name)}\n{100 * np.mean(np.abs(cl[ok]) > np.pi):.2f}% blocks misclose"
            )
            a_.set_xticks([])
            a_.set_yticks([])
        cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01, ticks=[-1, 0, 1])
        cb.set_label("closure (cycles)")
    return fig


def plot_trust_map_paper(t, pair_index=6, rows=2):
    """IGARSS Fig. 2: one pair's trust map in `rows` rows (2 x 3 by default) at print width, from a
    `trust_maps` result or its saved npz (np.load of proof/trust_maps/trust_<window>.npz). Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    j = pair_index
    k = np.asarray(t["k"][j], dtype=float)
    k = k - ri.mode_offset(k)
    panels = [
        (t["coherence"][j], "(a) coherence", "gray", 0, 1, None),
        (k, "(b) cycles $\\hat k$", "RdBu_r", np.nanmin(k) - 0.5, np.nanmax(k) + 0.5, None),
        (t["p_err"][j], "(c) error head $p$", "magma", 0, 1, None),
        (t["votes"][j], "(d) views agreeing", "viridis", 0.5, 1, None),
        (
            np.clip(t["flags"][j], -1, 1),
            "(e) triplet closure",
            ListedColormap(["0.75", "white", "#de2d26"]),
            -1.5,
            1.5,
            None,
        ),
        (
            t["level"][j],
            "(f) trust level",
            ListedColormap(["#d62728", "#ffbf00", "#2ca02c"]),
            -0.5,
            2.5,
            ["not trusted", "check", "trusted"],
        ),
    ]
    cols = int(np.ceil(len(panels) / rows))
    with plt.rc_context(_paper_rc()):
        fig, ax = plt.subplots(
            rows, cols, figsize=(PAPER_WIDTH_IN, 2.05 * rows), constrained_layout=True
        )
        for a_, (img, title, cmap, lo, hi, ticklabels) in zip(np.ravel(ax), panels):
            im = a_.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            a_.set_title(title)
            a_.set_xticks([])
            a_.set_yticks([])
            if ticklabels:  # categorical: one tick per level
                cb = fig.colorbar(im, ax=a_, shrink=0.85, pad=0.02, ticks=range(len(ticklabels)))
                cb.ax.set_yticklabels(ticklabels)
            elif title.startswith("(e)"):
                cb = fig.colorbar(im, ax=a_, shrink=0.85, pad=0.02, ticks=[-1, 0, 1])
                cb.ax.set_yticklabels(["no triplet", "passed", "failed"])
            else:
                fig.colorbar(im, ax=a_, shrink=0.85, pad=0.02)
    return fig


def load_model(path, device, k_max=10.0):
    import torch

    from pyunwrap.models.ambiguity_net import AmbiguityNet

    st = torch.load(path, map_location=device, weights_only=False)
    m = AmbiguityNet(pretrained=False, k_max=st.get("k_max", k_max)).to(device)
    m.load_state_dict(st["model_state_dict"])
    m.eval()
    return m, st


# ---------------------------------------------------------------- Hugging Face release (weights + config)
HF_WEIGHTS, HF_WEIGHTS_PT, HF_CONFIG = "model.safetensors", "model.pt", "config.json"
HF_EXTRA_FILES = (
    "calibration.json",
    "summary.json",
    "sim_config.json",
    "augment_config.json",
    "hybrid_choice.json",
)


def export_hf_release(run_dir, out_dir, checkpoint="checkpoints/best.pt"):
    """Write a Hugging Face model folder from a training run: the weights alone (model.safetensors; model.pt,
    a plain state dict that loads with torch.load(weights_only=True), if safetensors is not installed),
    config.json (architecture, input recipe, tiling, hybrid rule) and the run's json files. No optimizer state,
    no pickled Python objects. Returns the folder."""
    from pathlib import Path

    import torch

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False, mmap=True)
    sd = {k: v.contiguous() for k, v in st["model_state_dict"].items()}
    try:
        from safetensors.torch import save_file

        save_file(sd, str(out_dir / HF_WEIGHTS), metadata={"format": "pt"})
        weights = HF_WEIGHTS
    except ImportError:
        torch.save(sd, out_dir / HF_WEIGHTS_PT)
        weights = HF_WEIGHTS_PT
    hyb = json.loads((run_dir / "hybrid_choice.json").read_text())
    cfg = {
        "architecture": "AmbiguityNet",
        "package": "pyunwrap-insar",
        "weights": weights,
        "model_args": {"in_channels": 3, "k_max": float(st.get("k_max", 10.0))},
        "epoch": st.get("epoch"),
        "model": st.get("model"),
        "input": {
            "channels": [
                "wrapped phase / pi",
                "measured coherence (ri.input_coherence)",
                "amplitude (ri.normalize_amplitude: log, 1 to 99 percentile, linear amplitude in)",
            ],
            "coherence_window": st["sim_config"].get("coherence_window", 5),
            "looks": st["sim_config"].get("looks", 20),
            "train_size": st["sim_config"].get("size", 256),
            "pixel_m": st["sim_config"].get("pixel_m"),
            "wavelength_m": st["sim_config"].get("wavelength_m"),
        },
        "output": "integer cycles k per pixel (unwrapped = wrapped + 2 pi k, up to one constant per scene), "
        "an error probability per pixel and, with TTA, the share of views agreeing",
        "tiling": {"tile": TILE, "overlap": TILE_OVERLAP, "stitch_coherence": STITCH_COHERENCE},
        "hybrid": hyb,
        "tta_views": 16,
    }
    (out_dir / HF_CONFIG).write_text(json.dumps(cfg, indent=1))
    for f in HF_EXTRA_FILES:
        src = run_dir / ("export" if (run_dir / "export" / f).exists() else "") / f
        if src.exists():
            (out_dir / f).write_text(src.read_text())
    return out_dir


def from_pretrained(repo_or_dir, device=None, revision=None, token=None):
    """The released network from a local release folder or a Hugging Face repo id ("user/name"; a private repo
    needs `token`, or a login with `hf auth login`). Returns (model, config). Use it with `predict_k`
    (tta=True; larger scenes are tiled for you) or `trust_maps`."""
    from pathlib import Path

    import torch

    from pyunwrap.models.ambiguity_net import AmbiguityNet

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if Path(repo_or_dir).is_dir():
        get = lambda f: Path(repo_or_dir) / f
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "loading from Hugging Face needs: pip install huggingface_hub safetensors"
            ) from e
        get = lambda f: Path(hf_hub_download(repo_or_dir, f, revision=revision, token=token))
    cfg = json.loads(get(HF_CONFIG).read_text())
    wf = get(cfg.get("weights", HF_WEIGHTS))
    if wf.suffix == ".safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(wf), device="cpu")
    else:
        sd = torch.load(wf, map_location="cpu", weights_only=True)
    m = AmbiguityNet(pretrained=False, **cfg["model_args"])
    m.load_state_dict(sd)
    m.to(device).eval()
    return m, cfg
