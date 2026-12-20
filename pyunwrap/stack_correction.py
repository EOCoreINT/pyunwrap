"""
pyunwrap.stack_correction
=========================

Physics-based correction of whole-cycle unwrapping errors in a stack of interferograms, and synthetic stacks
with exact truth to test it.

Principle
---------
For dates a < b < c the true phases add up: phi_ab + phi_bc - phi_ac = 0 up to the small closure phase of the
data. For any unwrapping u = psi + 2 pi k the triplet closure is C = Xi + 2 pi N, with Xi the wrapped closure
phase (data only) and N an integer; N != 0 proves a whole-cycle error in one of the three pairs.

For a region whose 120 m blocks share the same misclosure signature N_t over the triplets t, the correction is
one integer per pair, x_p, with

    N_t + x_ab + x_bc - x_ac = 0          for every triplet        (closure is restored)
    minimise  sum_p  w_p |x_p - d_p|      x_p integer, |x_p| <= max_shift

the same formulation as the phase-closure correction of MintPy (Yunjun, Fattahi & Amelung 2019). Three rules
keep it physical and conservative:

1. only whole cycles are added, so the output still re-wraps exactly to the observed phase;
2. only pairs that sit in a failing triplet may change (closure must prove the error);
3. a change is kept only if it actually reduces the misclosure; otherwise the region is left alone.

Closure has a blind direction: offsets tied to one date, x_ab = m_b - m_a, close every triplet. Those errors are
never flagged and never changed here. Where closure cannot say which pair is wrong (a pair in only one failing
triplet), the weights w_p break the tie: pairs the network itself rates as risky are cheaper to change. An
optional prior d_p (for example SNAPHU's offset of the region) pulls the solution toward a second opinion.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

from pyunwrap import realistic as ri

TWO_PI = 2 * np.pi


# --------------------------------------------------------------------------------------------- #
# synthetic stacks with exact truth
# --------------------------------------------------------------------------------------------- #
def stack_pairs(n_dates=19, step_days=12, max_span=2):
    """Acquisition days and the pair network: every pair spanning 1..max_span steps (12- and 24-day pairs by
    default, like the real windows). With 19 dates: 35 pairs, 17 triplets."""
    dates = [i * step_days for i in range(n_dates)]
    pairs = [(dates[i], dates[i + s]) for s in range(1, max_span + 1) for i in range(n_dates - s)]
    return dates, pairs


def simulate_stack(
    cfg: ri.SimConfig,
    seed: int,
    n_dates=19,
    step_days=12,
    max_span=2,
    patterns=None,
    seasonal_m=(0.0, 0.01),
):
    """One stack of interferograms over the same ground, built from a time series so the true phases close.

    Per date d: displacement D_d = rate * t_d + seasonal(t_d) (the simulator's Mexico-City-like rate field plus a
    smooth seasonal term) and atmosphere A_d (turbulence + stratification on one shared relief + ramp).
    Per pair (i, j): true phase phi_ij = -4 pi / lambda (D_j - D_i) + A_j - A_i, so phi_ab + phi_bc - phi_ac = 0
    exactly. True coherence: one ground pattern for the stack (real coherence pattern or land cover), decaying
    with the pair's time span (low coherence decays faster), with per-pair weather variation and the
    simulator's deformation-related decorrelation patches. Each pair gets its own multilook noise (no shared
    SLC speckle, so no multilooking closure bias; the real closure bias was measured at <= 0.34 rad).

    Returns a window-like dict: psi, logamp, pairs (list of (day, day)), dates, true_unwrapped, true_coherence,
    plus the per-date displacement in metres."""
    rng = np.random.default_rng(seed)
    n = cfg.size
    dates, pairs = stack_pairs(n_dates, step_days, max_span)
    t = np.array(dates, float) / 365.25
    rate, parts = ri.deformation_rate(cfg, rng)
    field = gaussian_filter(rng.normal(size=(n, n)), n / 8)
    season = rng.uniform(*seasonal_m) * field / max(np.abs(field).max(), 1e-12)  # metres, smooth
    phase0 = rng.uniform(0, TWO_PI)
    disp = np.stack(
        [rate * tt + season * np.sin(TWO_PI * tt + phase0) for tt in t]
    )  # (D, n, n) metres
    relief = ri.fractal_field((n, n), 4.0, rng)
    relief = (relief - relief.min()) / max(np.ptp(relief), 1e-9)
    yy, xx = np.mgrid[0:n, 0:n] / n
    atmo = []
    for _ in dates:
        turb = (
            rng.uniform(*cfg.atmo_std_rad)
            / np.sqrt(2)
            * ri.fractal_field((n, n), rng.choice([8 / 3, 11 / 3]), rng)
        )
        th = rng.uniform(0, TWO_PI)
        ramp = rng.uniform(*cfg.ramp_rad) / np.sqrt(2) * (np.cos(th) * xx + np.sin(th) * yy)
        atmo.append(turb + rng.uniform(*cfg.strat_rad) / np.sqrt(2) * relief + ramp)
    atmo = np.stack(atmo)
    to_phase = -4 * np.pi / cfg.wavelength_m

    if patterns is not None and len(patterns) > 0 and rng.random() < cfg.p_real_pattern:
        pc, pa = patterns[int(rng.integers(0, len(patterns)))]
        r0 = int(rng.integers(0, pc.shape[0] - n + 1))
        c0 = int(rng.integers(0, pc.shape[1] - n + 1))
        base = ri.rescale_pattern(pc[r0 : r0 + n, c0 : c0 + n], rng)
        pa = pa[r0 : r0 + n, c0 : c0 + n]
        amp = np.where(np.isfinite(pa) & (pa > 0), pa, np.nanmedian(pa))
    else:
        base = ri.landcover_coherence(cfg, rng, step_days)
        amp = ri.simulate_amplitude(base, rng)
    day = {d: i for i, d in enumerate(dates)}

    psi, coh_true, phi = [], [], []
    for d1, d2 in pairs:
        i, j = day[d1], day[d2]
        defo = to_phase * (disp[j] - disp[i])
        ph = defo + atmo[j] - atmo[i]
        span = (d2 - d1) / step_days
        g = base ** (1 + 0.5 * (span - 1))  # longer pairs decorrelate more
        g = g * rng.uniform(0.85, 1.05) * (1 + 0.1 * ri.fractal_field((n, n), 2.0, rng))
        g = ri.add_patches(np.clip(g, 0, 0.98), defo, cfg, rng)
        g = np.clip(g * cfg.coherence_gain, 0.0, 0.98)
        ifg = ri.multilook_interferogram(ph, g, amp, cfg.looks, rng)
        psi.append(np.angle(ifg))
        coh_true.append(g)
        phi.append(ph)
    return {
        "psi": np.stack(psi).astype(np.float32),
        "logamp": np.log(np.broadcast_to(amp, (len(pairs), n, n))).astype(np.float32),
        "pairs": pairs,
        "dates": dates,
        "true_unwrapped": np.stack(phi).astype(np.float32),
        "true_coherence": np.stack(coh_true).astype(np.float32),
        "displacement_m": disp.astype(np.float32),
        "parts": "; ".join(parts),
    }


def stack_true_k(stack):
    return ri.true_k(stack["true_unwrapped"], stack["psi"]).astype(np.float64)


def _blob(shape, rng, r_px, center=None):
    h, w = shape
    cy, cx = center if center is not None else (rng.integers(0, h), rng.integers(0, w))
    yy, xx = np.mgrid[0:h, 0:w]
    a, b = r_px * rng.uniform(0.6, 1.4), r_px * rng.uniform(0.6, 1.4)
    th = rng.uniform(0, np.pi)
    dy, dx = yy - cy, xx - cx
    u = (dx * np.cos(th) + dy * np.sin(th)) / a
    v = (-dx * np.sin(th) + dy * np.cos(th)) / b
    wob = 1 + 0.25 * gaussian_filter(rng.normal(size=shape), 6) / 0.05
    return (u**2 + v**2) < np.clip(wob, 0.5, 1.5)


def inject_errors(K, pairs, rng, n_pair=4, n_date=1, radius_px=(12, 40), coherence=None, p_low=0.7):
    """Add known whole-cycle errors to a stack of cycle maps.
    * pair errors: a blob in one pair shifted by +-1 (closure sees these);
    * date errors: a blob in one acquisition shifted by +-1, i.e. +s in every pair ending on that date and -s in
      every pair starting on it (closure is blind to these by construction).
    Blob centres fall on low true coherence (< 0.3) with probability p_low, where real errors happen.
    Returns (K with errors, list of {"kind", "pairs", "shift", "mask"})."""
    K = np.array(K, float, copy=True)
    P, H, W = K.shape
    dates = sorted({d for p in pairs for d in p})
    log = []

    def centre():
        if coherence is not None and rng.random() < p_low:
            yy, xx = np.nonzero(np.min(coherence, axis=0) < 0.3)
            if yy.size:
                i = rng.integers(0, yy.size)
                return yy[i], xx[i]
        return rng.integers(0, H), rng.integers(0, W)

    for _ in range(n_pair):
        p = int(rng.integers(0, P))
        s = int(rng.choice([-1, 1]))
        m = _blob((H, W), rng, rng.uniform(*radius_px), centre())
        K[p][m] += s
        log.append({"kind": "pair", "pairs": [p], "shift": s, "mask": m})
    for _ in range(n_date):
        d = dates[int(rng.integers(1, len(dates) - 1))]
        s = int(rng.choice([-1, 1]))
        m = _blob((H, W), rng, rng.uniform(*radius_px), centre())
        hit = []
        for p, (d1, d2) in enumerate(pairs):
            if d2 == d:
                K[p][m] += s
                hit.append(p)
            elif d1 == d:
                K[p][m] -= s
                hit.append(p)
        log.append({"kind": "date", "pairs": hit, "shift": s, "mask": m})
    return K, log


# --------------------------------------------------------------------------------------------- #
# closure on the block grid
# --------------------------------------------------------------------------------------------- #
def _trips(pairs, triplets=None):
    return list(triplets) if triplets is not None else ri.triplets_of([tuple(p) for p in pairs])


def block_closure(K, psi, trips, block=3):
    """Per triplet: the 120 m block closure in cycles after removing the triplet's median (exactly what the
    closure metric thresholds at 0.5 cycle = pi), and that median in radians."""
    ub = ri.block_mean(psi + TWO_PI * K, block)
    C, med = [], []
    for a, b, c in trips:
        cl = ub[a] + ub[b] - ub[c]
        m = np.nanmedian(cl) if np.isfinite(cl).sum() >= 10 else 0.0
        C.append((cl - m) / TWO_PI)
        med.append(m)
    return np.stack(C), np.array(med)


def failing_blocks(K, psi, trips, block=3):
    """Integer misclosure N per triplet and block (0 where |closure| <= pi)."""
    C, _ = block_closure(K, psi, trips, block)
    return np.where(np.abs(np.nan_to_num(C)) > 0.5, np.round(np.nan_to_num(C)), 0).astype(int)


def closure_fail_pct(K, psi, trips, block=3):
    """% of (triplet, 120 m block) cells that misclose by more than pi; 0 with no triplets."""
    if not len(trips):
        return np.nan
    return 100 * float(np.mean(failing_blocks(K, psi, trips, block) != 0))


def _solve(n_t, trips, P, w, d, allowed, max_shift):
    """min sum_p w_p |x_p - d_p| s.t. n_t + x_a + x_b - x_c = 0 for every triplet, x integer, x_p = 0 unless allowed."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    c = np.r_[
        np.zeros(P), w, 1e-3 * np.ones(P)
    ]  # tiny |x| term: among equal costs prefer fewer cycles
    A, lo, hi = [], [], []
    for j, (a, b, cc) in enumerate(trips):
        row = np.zeros(3 * P)
        row[a] += 1
        row[b] += 1
        row[cc] -= 1
        A.append(row)
        lo.append(-n_t[j])
        hi.append(-n_t[j])
    for p in range(P):
        for sgn in (1, -1):
            row = np.zeros(3 * P)
            row[p] = sgn
            row[P + p] = -1
            A.append(row)
            lo.append(-np.inf)
            hi.append(sgn * d[p])
            row = np.zeros(3 * P)
            row[p] = sgn
            row[2 * P + p] = -1
            A.append(row)
            lo.append(-np.inf)
            hi.append(0)
    ub = np.where(allowed, max_shift, 0).astype(float)
    res = milp(
        c,
        constraints=LinearConstraint(np.array(A), lo, hi),
        integrality=np.r_[np.ones(P), np.zeros(2 * P)],
        bounds=Bounds(np.r_[-ub, np.zeros(2 * P)], np.r_[ub, np.full(2 * P, np.inf)]),
    )
    return None if res.x is None else np.round(res.x[:P]).astype(int)


def closure_correct(
    K,
    psi,
    pairs,
    risk=None,
    prior=None,
    triplets=None,
    block=3,
    max_shift=2,
    max_changes=2,
    min_blocks=1,
    clarity=0.3,
    pixel_refine=True,
    sigma_px=1.5,
    min_gain=0.5,
    passes=3,
    tie_margin=0.2,
):
    """Correct whole-cycle errors that closure proves, adding integers only.

    K: (P, H, W) cycle maps (any unwrapper); psi: wrapped phases; pairs: (d1, d2) per map.
    risk: optional (P, H, W) in [0, 1], the network's risk (e.g. 1 - (1 - error head) * TTA vote share); used only
          to break ties closure cannot break (pairs rated risky are cheaper to change).
    prior: optional (P, H, W) second-opinion cycle maps (e.g. SNAPHU); its per-region offset becomes d_p.
    triplets: restrict the correction to these index triplets (for the held-out-triplet test).

    Steps, repeated `passes` times until nothing changes:
    1. block closure (120 m) of every triplet -> integer misclosure N_t per block;
    2. regions: connected failing blocks that share the same signature (N_t over all triplets);
    3. skip a region whose closure is not clearly integer (mean |C - N| > `clarity` cycles: noise, not error);
    4. solve the integer program; only pairs in a failing triplet may change, at most `max_changes` of them;
       then the identifiability test: for each pair the fix changes, solve again with that pair frozen; if an
       alternative explains the closure at a cost within `tie_margin` of the best, closure (plus risk and prior)
       cannot tell which pair is wrong, and the region is left alone. With unit weights and no prior this means:
       change only what closure alone determines uniquely (e.g. a pair in two failing triplets; never the
       first or last triplet's lone pairs);
    5. apply x_p to the region; with `pixel_refine`, to the pixels within one block of it whose own (lightly
       smoothed) closure matches the region's in every failing triplet containing p, so error edges are
       followed at pixel level rather than at 120 m;
    6. keep the change only if failing (triplet, block) cells around the region drop by at least `min_gain`.

    Returns (corrected K, log list)."""
    K = np.array(K, float, copy=True)
    P, H, W = K.shape
    trips = _trips(pairs, triplets)
    T = len(trips)
    log = []
    if T == 0:
        return K, log
    hb, wb = H // block, W // block
    in_trip = [[t for t, tr in enumerate(trips) if p in tr] for p in range(P)]
    w_all = np.ones(P)
    pri_off = None
    if prior is not None:
        pri_off = [ri.mode_offset(prior[p] - K[p]) for p in range(P)]

    def up(mask_b):
        m = np.zeros((H, W), bool)
        m[: hb * block, : wb * block] = np.repeat(np.repeat(mask_b, block, 0), block, 1)
        return m

    for it in range(passes):
        N = failing_blocks(K, psi, trips, block)
        failed = (N != 0).any(0)
        if not failed.any():
            break
        sig = N.reshape(T, -1).T
        uniq = np.unique(sig[failed.ravel()], axis=0)
        regions = []
        for s in uniq:
            same = failed & np.all(N == s[:, None, None], axis=0)
            lab, n = label(same, structure=np.ones((3, 3)))
            for r in range(1, n + 1):
                regions.append((s, lab == r))
        regions.sort(key=lambda z: -z[1].sum())
        changed = False
        for s, R in regions:
            if R.sum() < min_blocks:
                continue
            Nnow = failing_blocks(K, psi, trips, block)
            if not np.all(Nnow[:, R] == s[:, None]):  # already changed by an earlier fix
                continue
            C, med = block_closure(K, psi, trips, block)
            fail_t = np.nonzero(s)[0]
            clar = float(np.mean(np.abs(C[fail_t][:, R] - s[fail_t, None])))
            entry = {
                "pass": it,
                "blocks": int(R.sum()),
                "signature": {int(t): int(s[t]) for t in fail_t},
                "clarity": round(clar, 3),
            }
            if clar > clarity:
                log.append({**entry, "x": None, "reason": "closure not clearly integer (noise)"})
                continue
            Rpix = up(R)
            allowed = np.array([any(s[t] != 0 for t in in_trip[p]) for p in range(P)])
            w = w_all.copy()
            if risk is not None:
                w = np.clip(1.0 - np.array([risk[p][Rpix].mean() for p in range(P)]), 0.05, 1.0)
            d = np.zeros(P, int)
            if prior is not None:
                for p in np.nonzero(allowed)[0]:
                    v, cnt = np.unique(
                        np.round(prior[p] - K[p] - pri_off[p])[Rpix], return_counts=True
                    )
                    d[p] = int(np.clip(v[np.argmax(cnt)], -max_shift, max_shift))
            x = _solve(s, trips, P, w, d, allowed, max_shift)
            if x is None:
                log.append({**entry, "x": None, "reason": "no integer fix closes every triplet"})
                continue
            nchg = int(np.count_nonzero(x))
            if nchg == 0 or nchg > max_changes:
                log.append(
                    {
                        **entry,
                        "x": {int(p): int(x[p]) for p in np.nonzero(x)[0]},
                        "reason": f"{nchg} pairs would change (limit {max_changes})",
                    }
                )
                continue
            cost = lambda v, w=w, d=d: float(np.sum(w * np.abs(v - d)))
            alt_gap = np.inf
            for p in np.nonzero(x)[0]:
                frozen = allowed.copy()
                frozen[p] = False
                xa = _solve(s, trips, P, w, d, frozen, max_shift)
                if xa is not None:
                    alt_gap = min(alt_gap, cost(xa) - cost(x))
            entry["alternative cost gap"] = None if not np.isfinite(alt_gap) else round(alt_gap, 3)
            if alt_gap < tie_margin:
                log.append(
                    {
                        **entry,
                        "x": {int(p): int(x[p]) for p in np.nonzero(x)[0]},
                        "reason": "ambiguous: another pair explains the closure as well (not identifiable)",
                    }
                )
                continue
            zone = binary_dilation(Rpix, iterations=block) if pixel_refine else Rpix
            K2 = K.copy()
            u = psi + TWO_PI * K
            for p in np.nonzero(x)[0]:
                m = zone.copy() if pixel_refine else Rpix.copy()
                if pixel_refine:
                    for t in in_trip[p]:
                        if s[t] == 0:
                            continue
                        a, b, c = trips[t]
                        cp = gaussian_filter(u[a] + u[b] - u[c] - med[t], sigma_px) / TWO_PI
                        m &= np.abs(cp - s[t]) < 0.5
                K2[p][m] += x[p]
            ring = binary_dilation(R, iterations=2)
            before = int((Nnow[:, ring] != 0).sum())
            after = int((failing_blocks(K2, psi, trips, block)[:, ring] != 0).sum())
            ok = after <= (1 - min_gain) * before
            log.append(
                {
                    **entry,
                    "x": {int(p): int(x[p]) for p in np.nonzero(x)[0]},
                    "w": {int(p): round(float(w[p]), 2) for p in np.nonzero(x)[0]},
                    "failing cells before": before,
                    "after": after,
                    "accepted": bool(ok),
                    "reason": "accepted" if ok else "did not reduce misclosure enough",
                }
            )
            if ok:
                K = K2
                changed = True
        if not changed:
            break
    return K, log


# --------------------------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------------------------- #
def wrong_maps(K, kt):
    """Per pair: pixels whose cycle differs from the truth after removing the pair's one free offset."""
    return np.stack([(K[p] - kt[p] - ri.mode_offset(K[p] - kt[p])) != 0 for p in range(len(K))])


def truth_report(K_before, K_after, kt, psi, pairs, injected=None):
    """Exact-truth scoring of a correction: wrong % before/after, pixels fixed and broken, closure % before/after;
    with `injected` (from inject_errors), the share of injected pixels repaired, per kind."""
    trips = _trips(pairs)
    wb, wa = wrong_maps(K_before, kt), wrong_maps(K_after, kt)
    rep = {
        "wrong % before": 100 * wb.mean(),
        "wrong % after": 100 * wa.mean(),
        "fixed px": int((wb & ~wa).sum()),
        "broken px": int((~wb & wa).sum()),
        "closure % before": closure_fail_pct(K_before, psi, trips),
        "closure % after": closure_fail_pct(K_after, psi, trips),
    }
    if injected is not None:
        for kind in ("pair", "date"):
            tot = rep_ok = 0
            for e in injected:
                if e["kind"] != kind:
                    continue
                for p in e["pairs"]:
                    m = e["mask"] & wb[p]
                    tot += int(m.sum())
                    rep_ok += int((m & ~wa[p]).sum())
            rep[f"injected {kind} errors repaired %"] = 100 * rep_ok / tot if tot else np.nan
    return rep


def heldout_triplet_test(K, psi, pairs, risk=None, prior=None, **kw):
    """Closure judged on triplets the correction never saw. Triplets are split into two folds (alternating);
    each fold is corrected using only its own triplets and scored on the other. Returns a list of dicts.

    Only informative when pairs sit in 3+ triplets: an error is identifiable when its pair fails in two triplets,
    and with 12- and 24-day pairs only (each pair in at most two triplets) that uses up every triplet that could
    judge it. See `triplet_redundancy`; on such networks use `planted_error_test` instead."""
    trips = _trips(pairs)
    folds = [trips[0::2], trips[1::2]]
    out = []
    for f, (use, judge) in enumerate(((folds[0], folds[1]), (folds[1], folds[0]))):
        K2, log = closure_correct(K, psi, pairs, risk=risk, prior=prior, triplets=use, **kw)
        out.append(
            {
                "fold": f,
                "triplets used": len(use),
                "triplets judged": len(judge),
                "judged closure % before": closure_fail_pct(K, psi, judge),
                "judged closure % after": closure_fail_pct(K2, psi, judge),
                "fixes accepted": sum(1 for e in log if e.get("accepted")),
                "pixels changed": int((K2 != K).sum()),
            }
        )
    return out


def reference_agreement(K, k_ref, valid):
    """% of valid pixels whose cycle matches a reference (e.g. HyP3) after one offset per pair."""
    agree, n = 0, 0
    for p in range(len(K)):
        v = valid[p]
        if not v.any():
            continue
        d = (K[p] - k_ref[p])[v]
        agree += int(((d - ri.mode_offset(d)) == 0).sum())
        n += int(v.sum())
    return 100 * agree / max(n, 1)


def triplet_redundancy(pairs):
    """How many triplets each pair sits in. A whole-cycle error in a pair is identifiable by closure alone only
    if the pair is in at least two triplets (and confirmable on held-out triplets only with three or more).
    """
    import pandas as pd

    trips = _trips(pairs)
    n = np.zeros(len(pairs), int)
    for t in trips:
        for i in t:
            n[i] += 1
    spans = np.array([_span_days(p) for p in pairs])
    rows = [
        {
            "pair span (days)": sp,
            "pairs": int((spans == sp).sum()),
            **{
                f"in {k} triplet(s)": int(((spans == sp) & (n == k)).sum())
                for k in range(n.max() + 1)
            },
        }
        for sp in sorted(set(spans))
    ]
    return pd.DataFrame(rows).set_index("pair span (days)")


def _span_days(pair):
    a, b = pair
    try:
        return int(b - a)
    except TypeError:
        import datetime as _dt

        return (_dt.date.fromisoformat(str(b)) - _dt.date.fromisoformat(str(a))).days


def error_anatomy(K, kt, psi, pairs, block=3, many=3):
    """Why can closure see (or not see) an unwrapper's errors? Exact truth required (synthetic stacks).

    Every wrong pixel (cycle differs from the truth after the pair's offset) falls in one class:
    * "scattered (below 120 m)": fewer than half of its 3x3 block is wrong in that pair, so the block mean barely
      moves and closure at 120 m cannot see it;
    * "regional, closure sees it": the block is mostly wrong and some triplet containing the pair fails there;
    * "regional, closure blind": the block is mostly wrong but every triplet containing the pair closes there,
      i.e. the errors of the pairs cancel (consistent / date-tied / time-span-proportional errors);
    * "edge": pixels in the cropped border that the block grid does not cover.
    Also: the share of wrong pixels where at least `many` pairs are wrong at the same pixel (correlated errors).
    Returns a dict of % of all wrong pixels."""
    P, H, W = K.shape
    hb, wb = H // block, W // block
    wrong = wrong_maps(K, kt)
    frac = ri.block_mean(wrong.astype(float), block)  # (P, hb, wb)
    trips = _trips(pairs)
    N = failing_blocks(K, psi, trips, block)
    seen = np.zeros((P, hb, wb), bool)
    for t, (a, b, c) in enumerate(trips):
        f = N[t] != 0
        seen[a] |= f
        seen[b] |= f
        seen[c] |= f
    up = lambda a: np.repeat(np.repeat(a, block, -2), block, -1)
    covered = np.zeros((H, W), bool)
    covered[: hb * block, : wb * block] = True
    fr = np.zeros((P, H, W))
    fr[:, : hb * block, : wb * block] = up(frac)
    sn = np.zeros((P, H, W), bool)
    sn[:, : hb * block, : wb * block] = up(seen)
    tot = max(int(wrong.sum()), 1)
    regional = wrong & covered & (fr >= 0.5)
    out = {
        "wrong %": 100 * wrong.mean(),
        "scattered (below 120 m) %": 100 * (wrong & covered & (fr < 0.5)).sum() / tot,
        "regional, closure sees it %": 100 * (regional & sn).sum() / tot,
        "regional, closure blind %": 100 * (regional & ~sn).sum() / tot,
        "edge %": 100 * (wrong & ~covered).sum() / tot,
    }
    nwrong = wrong.sum(axis=0)
    out[f"wrong in >= {many} pairs at the same pixel %"] = (
        100 * (wrong & (nwrong >= many)[None]).sum() / tot
    )
    return out


def planted_error_test(
    K0,
    psi,
    pairs,
    coherence,
    rng,
    risk=None,
    prior=None,
    n_pair=4,
    n_date=1,
    K0_corrected=None,
    **kw,
):
    """Errors of known place and size planted in a REAL unwrapping, then corrected: Test A's exact scoring on
    real noise, real coherence and the real pair network, with no ground truth needed. The reference is the
    unwrapping before planting, K0: a planted pixel is repaired if it returns to K0's cycle.

    The correction may also change K0 itself (its own errors, or a mistake); those changes are reported apart,
    with how many of them it also makes without planting (its own decisions on the original data).
    Returns a dict."""
    Kp, inj = inject_errors(K0, pairs, rng, n_pair, n_date, coherence=coherence)
    Kf, log = closure_correct(Kp, psi, pairs, risk=risk, prior=prior, **kw)
    K0f = (
        K0_corrected
        if K0_corrected is not None
        else closure_correct(K0, psi, pairs, risk=risk, prior=prior, **kw)[0]
    )
    planted = np.zeros(K0.shape, bool)
    for e in inj:
        for p in e["pairs"]:
            planted[p] |= e["mask"]
    rep = truth_report(Kp, Kf, K0, psi, pairs, inj)
    outside = (Kf != K0) & ~planted
    return {
        "injected pair errors repaired %": rep["injected pair errors repaired %"],
        "injected date errors repaired %": rep["injected date errors repaired %"],
        "planted px": int(planted.sum()),
        "changed outside planted areas (px)": int(outside.sum()),
        "of which also changed without planting (px)": int((outside & (K0f != K0)).sum()),
        "fixes": sum(1 for e in log if e.get("accepted")),
    }
