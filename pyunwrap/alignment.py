"""Misalignment checks for a stack of geocoded interferograms (one product per pair, e.g. HyP3).

Two checks, both cheap:

1. ``grid_report``: header only. Every product must sit on the same pixel lattice (same CRS, pixel size and
   grid origin modulo one pixel). ``realistic.extract_real_windows`` reads every product onto the FIRST
   product's lattice with nearest-neighbour resampling, so a product whose origin is off by a fraction of a
   pixel would be shifted by up to half a pixel without any warning.

2. ``closure_shift_fit``: from the data. If pair p is sampled ``s_p`` pixels off (its stored value at x is
   phi_p(x + s_p)), the wrapped closure phase of a triplet (ab, bc, ac) picks up, to first order,

        Xi(x) ~ Xi_0(x) + s_ab . grad phi_ab(x) + s_bc . grad phi_bc(x) - s_ac . grad phi_ac(x)

   i.e. a fractional closure that follows the fringe gradient. Errors tied to one acquisition date cancel in
   every closure and are invisible here; only pair-specific shifts are seen. The unwrapped closure C carries
   the same term but flags only |C| > pi, so it cannot see a sub-pixel shift: this uses Xi only.
   A shift common to ALL pairs does not change any closure (it is a geolocation error, not a stacking one):
   shifts are reported relative to the median pair.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from pyunwrap import realistic as ri


# --------------------------------------------------------------------------------------------- #
# 1. grid origins (headers only)
# --------------------------------------------------------------------------------------------- #
def product_grids(products):
    """Header facts of each product's wrapped-phase raster: CRS, pixel size, origin, AREA_OR_POINT."""
    import rasterio

    out = []
    for p in products:
        with rasterio.open(p["files"]["wrapped"]) as s:
            t = s.transform
            out.append(
                {
                    "pair": f"{p['d1']}_{p['d2']}",
                    "crs": str(s.crs),
                    "a": t.a,
                    "e": t.e,
                    "c": t.c,
                    "f": t.f,
                    "b": t.b,
                    "d": t.d,
                    "area_or_point": s.tags().get("AREA_OR_POINT", ""),
                }
            )
    return out


def grid_report(grids, tol_px=0.01):
    """One row per product: its origin offset from the first product's lattice, in pixels (folded to
    [-0.5, 0.5)), and whether CRS, pixel size, rotation and AREA_OR_POINT match. ``ok`` False = this product
    is not on the lattice the windows are read on."""
    import pandas as pd

    g0 = grids[0]
    rows = []
    for g in grids:
        fx = (g["c"] - g0["c"]) / abs(g0["a"])
        fy = (g["f"] - g0["f"]) / abs(g0["e"])
        fx = (fx + 0.5) % 1.0 - 0.5
        fy = (fy + 0.5) % 1.0 - 0.5
        same = {
            "same crs": g["crs"] == g0["crs"],
            "same pixel size": np.isclose(g["a"], g0["a"]) and np.isclose(g["e"], g0["e"]),
            "no rotation": g.get("b", 0) == 0 and g.get("d", 0) == 0,
            "same area/point": g.get("area_or_point", "") == g0.get("area_or_point", ""),
        }
        rows.append(
            {
                "pair": g["pair"],
                "origin offset x (px)": fx,
                "origin offset y (px)": fy,
                **same,
                "ok": all(same.values()) and abs(fx) <= tol_px and abs(fy) <= tol_px,
            }
        )
    return pd.DataFrame(rows).set_index("pair")


# --------------------------------------------------------------------------------------------- #
# 2. closure phase against the fringe gradient
# --------------------------------------------------------------------------------------------- #
def _gradient(psi, sigma):
    """Phase gradient (rad / pixel, x then y) of a wrapped phase, from its complex-smoothed field."""
    z = np.exp(1j * psi)
    zs = gaussian_filter(z.real, sigma) + 1j * gaussian_filter(z.imag, sigma)
    gx = np.zeros(psi.shape)
    gy = np.zeros(psi.shape)
    gx[:, 1:-1] = np.angle(zs[:, 2:] * np.conj(zs[:, :-2])) / 2
    gy[1:-1, :] = np.angle(zs[2:, :] * np.conj(zs[:-2, :])) / 2
    return gx, gy


def _bmean(a, b):
    h, w = (a.shape[-2] // b) * b, (a.shape[-1] // b) * b
    return a[..., :h, :w].reshape(a.shape[:-2] + (h // b, b, w // b, b)).mean(axis=(-3, -1))


def closure_normal_equations(
    psi,
    pairs,
    coherence=None,
    block=4,
    sigma=3.0,
    min_coherence=0.3,
    max_xi=np.pi / 2,
    max_grad=1.5,
):
    """Weighted normal equations (A^T W A, A^T W y) for the per-pair shifts (s_x, s_y) of ONE window, from all
    its triplets. Blocks of `block` pixels (complex mean of Xi, mean gradient); blocks are kept where the
    triplet's lowest coherence is >= `min_coherence`, |Xi - triplet mean| < `max_xi` and every gradient is
    below `max_grad` rad / pixel (no aliasing). Each triplet's mean is removed (closure phase bias common to
    the triplet). Returns (N, r, (y^T W y, degrees of freedom), info); info = per-triplet blocks and fringes.
    """
    P = len(pairs)
    if coherence is None:
        coherence = np.stack([ri.input_coherence(p) for p in psi])
    G = [_gradient(p, sigma) for p in psi]
    cb = _bmean(coherence, block)
    N = np.zeros((2 * P, 2 * P))
    r = np.zeros(2 * P)
    yy_tot = [0.0, 0]
    info = []
    for a, b, c in ri.triplets_of(pairs):
        z = np.exp(1j * (psi[a] + psi[b] - psi[c]))
        zb = _bmean(z, block)
        X = [(_bmean(G[p][0], block), _bmean(G[p][1], block)) for p in (a, b, c)]
        w = np.minimum(np.minimum(cb[a], cb[b]), cb[c])
        ok = w >= min_coherence
        for gx, gy in X:
            ok &= (np.abs(gx) < max_grad) & (np.abs(gy) < max_grad)
        if ok.sum() < 20:
            info.append({"triplet": (a, b, c), "blocks": int(ok.sum())})
            continue
        mean = np.angle(np.sum(w[ok] * zb[ok]))
        y = np.angle(zb * np.exp(-1j * mean))
        ok &= np.abs(y) < max_xi
        if ok.sum() < 20:
            info.append({"triplet": (a, b, c), "blocks": int(ok.sum())})
            continue
        ww = w[ok] ** 2 / (1 - np.minimum(w[ok], 0.99) ** 2)  # ~ inverse phase variance
        cols = []
        for sgn, (gx, gy) in zip((1, 1, -1), X):
            cols += [sgn * gx[ok], sgn * gy[ok]]
        A = np.stack(cols, 1)
        yy = y[ok]
        A = A - np.average(A, axis=0, weights=ww)
        yy = yy - np.average(yy, weights=ww)
        idx = [2 * a, 2 * a + 1, 2 * b, 2 * b + 1, 2 * c, 2 * c + 1]
        N[np.ix_(idx, idx)] += (A * ww[:, None]).T @ A
        r[idx] += (A * ww[:, None]).T @ yy
        yy_tot[0] += float(np.sum(ww * yy**2))
        yy_tot[1] += int(ok.sum()) - 1  # - 1: the triplet mean
        info.append(
            {
                "triplet": (a, b, c),
                "blocks": int(ok.sum()),
                "fringe rad/px": float(np.sqrt(np.average((A**2).sum(1) / 3, weights=ww))),
                "N6": (A * ww[:, None]).T @ A,
                "r6": (A * ww[:, None]).T @ yy,
                "yy": float(np.sum(ww * yy**2)),
                "wsum": float(ww.sum()),
            }
        )
    return N, r, tuple(yy_tot), info


def _fit(N, r, yy, prior_px=1.0):
    """Shifts and their standard errors. Residual variance from the fit; a Gaussian prior of `prior_px` pixels
    keeps shifts the data cannot see (no fringes, no triplet) at 0 with SE ~ prior_px instead of wild values.
    Shifts are reported relative to the median pair (a shift common to all pairs closes)."""
    n = len(N)
    I = np.eye(n)
    s = np.linalg.solve(N + 1e-6 * max(np.trace(N) / n, 1e-12) * I, r)
    sig2 = max(yy[0] - 2 * s @ r + s @ N @ s, 1e-12) / max(yy[1] - n, 1)
    for _ in range(3):
        M = N + sig2 / prior_px**2 * I
        s = np.linalg.solve(M, r)
        sig2 = max(yy[0] - 2 * s @ r + s @ N @ s, 1e-12) / max(yy[1] - n, 1)
    cov = sig2 * np.linalg.inv(N + sig2 / prior_px**2 * I)
    s = s.reshape(-1, 2)
    return s - np.median(s, axis=0), np.sqrt(np.diag(cov)).reshape(-1, 2)


def closure_shift_fit(
    window_paths,
    looks=20,
    coherence_window=5,
    block=4,
    sigma=3.0,
    min_coherence=0.3,
    flag_px=0.2,
    flag_rad=0.03,
    prior_px=1.0,
    windows=None,
):
    """Per-pair shift (pixels, relative to the median pair) estimated from Xi against the fringe gradient.

    A product is shifted as a whole, so all windows are fitted together (the estimate) and each on its own
    (a real misalignment gives the same shift in every window). Columns:
    * shift x / y (px), SE x / y: the estimate and its standard error: the larger of the fit's own SE and the
      spread across windows (1.4826 MAD / sqrt(n), used from 5 windows: residuals are spatially correlated);
    * fringe rad/px: typical gradient where the pair is used; Xi ~ shift x gradient, so with sparse fringes a
      shift is both invisible AND harmless to unwrapping (0.5 px x 0.05 rad/px = 0.025 rad);
    * flag: |shift| > `flag_px` and > 3 SE in x or y, from 5 windows only (with fewer, the fit's own SE ignores
      spatially correlated closure bias: on 2 Mexico windows it gave ~0.5 px "shifts" with no triplet flagged).
    Per pair is the weak part: with 12- and 24-day pairs each pair is in at most 2 triplets and the fringes of
    ab, bc and ac are nearly proportional (steady motion), so a shift of one pair leaks into its neighbours and a
    pair at either end of the stack is barely identifiable (SE near `prior_px`).
    Returns (per-pair DataFrame, per-triplet DataFrame). Per triplet (the robust part): Xi rms, the part of Xi
    a fit on the triplet's three gradient fields explains (rad, and share %), flag when > `flag_rad` and > 3 x
    the median triplet: an upper bound on what any misalignment does to that triplet's closure.
    Checked on simulated stacks (fringes ~0.13 rad/px, 6 windows): no shift -> 0 flags, |shift| <= 0.07 px,
    explained <= 0.012 rad; one pair shifted 0.5 px -> 0.55 +- 0.03 px (inner pairs), its triplets 0.04-0.07 rad;
    a pair at the end of the stack (one triplet) -> under-estimated and not flagged per pair.
    `windows`: already loaded window dicts instead of paths (tests)."""
    import pandas as pd

    wins = windows if windows is not None else [ri.load_window(w) for w in window_paths]
    pairs = wins[0]["pairs"]
    P = len(pairs)
    Nt = np.zeros((2 * P, 2 * P))
    rt = np.zeros(2 * P)
    yt = [0.0, 0]
    per = []
    fr = np.zeros(P)
    nfr = np.zeros(P)
    trip = {}
    for win in wins:
        psi = win["psi"]
        coh = np.stack(
            [ri.input_coherence(p, coherence_window, looks, win.get("valid")) for p in psi]
        )  # 0 on no-data
        N, r, yy, info = closure_normal_equations(psi, pairs, coh, block, sigma, min_coherence)
        if yy[1] <= 0:
            continue
        Nt += N
        rt += r
        yt[0] += yy[0]
        yt[1] += yy[1]
        per.append(_fit(N, r, yy, prior_px)[0])
        for t in info:
            if "fringe rad/px" in t:
                for p in t["triplet"]:
                    fr[p] += t["fringe rad/px"]
                    nfr[p] += 1
                acc = trip.setdefault(
                    t["triplet"], {"N6": 0, "r6": 0, "yy": 0, "wsum": 0, "blocks": 0, "fr": []}
                )
                for k in ("N6", "r6", "yy", "wsum", "blocks"):
                    acc[k] = acc[k] + t[k]
                acc["fr"].append(t["fringe rad/px"])
    if not per:
        raise ValueError("no usable blocks: coherence too low everywhere")
    s, se = _fit(Nt, rt, yt, prior_px)
    if len(per) >= 5:
        per = np.stack(per)
        se = np.maximum(
            se, 1.4826 * np.median(np.abs(per - np.median(per, 0)), 0) / np.sqrt(len(per))
        )
    df = pd.DataFrame(
        {
            "pair": [f"{p[0]}_{p[1]}" for p in pairs],
            "shift x (px)": s[:, 0],
            "shift y (px)": s[:, 1],
            "SE x": se[:, 0],
            "SE y": se[:, 1],
            "fringe rad/px": np.where(nfr > 0, fr / np.maximum(nfr, 1), np.nan),
            "windows": len(per),
        }
    ).set_index("pair")
    big = lambda v, e: (np.abs(v) > flag_px) & (np.abs(v) > 3 * e)
    df["flag"] = (big(df["shift x (px)"], df["SE x"]) | big(df["shift y (px)"], df["SE y"])) & (
        len(per) >= 5
    )
    rows = []
    for (a, b, c), t in trip.items():
        beta = np.linalg.lstsq(t["N6"], t["r6"], rcond=1e-6)[0]
        expl = max(float(beta @ t["N6"] @ beta), 0.0)
        rows.append(
            {
                "triplet": f"{pairs[a][0]} > {pairs[b][0]} > {pairs[b][1]}",
                "pairs": (a, b, c),
                "blocks": t["blocks"],
                "fringe rad/px": float(np.mean(t["fr"])),
                "Xi rms (rad)": np.sqrt(t["yy"] / t["wsum"]),
                "gradient-explained (rad)": np.sqrt(expl / t["wsum"]),
                "explained share %": 100 * expl / max(t["yy"], 1e-12),
            }
        )
    tdf = pd.DataFrame(rows).set_index("triplet")
    e = tdf["gradient-explained (rad)"]
    tdf["flag"] = (e > flag_rad) & (e > 3 * e.median())
    return df, tdf


def shift_pair(win, pair_index, shift_xy, true_unwrapped):
    """Test helper: the same window with one pair re-sampled `shift_xy` pixels off (x, y), keeping its noise.
    Needs the true unwrapped phase (simulated stacks)."""
    from scipy.ndimage import shift as nd_shift

    psi = win["psi"].copy()
    noise = ri.wrap(psi[pair_index] - true_unwrapped[pair_index])
    moved = nd_shift(
        true_unwrapped[pair_index].astype(np.float64),
        (-shift_xy[1], -shift_xy[0]),
        order=3,
        mode="nearest",
    )
    psi[pair_index] = ri.wrap(moved + noise)
    return {**win, "psi": psi}
