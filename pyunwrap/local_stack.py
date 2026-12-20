"""Windows from a locally processed interferogram stack (one folder per pair, e.g. pygeofetch output).

Each pair folder ``YYYY-MM-DD_YYYY-MM-DD`` holds ``wrapped_phase.tif``, ``amplitude.tif`` and ``result.json``.
Unlike HyP3 products these are NOT on a common grid: each pair stays in its reference date's radar geometry,
georeferenced by an affine (rotated) transform. Triplet closure is only meaningful once every pair is on one grid,
so every pair is resampled onto one UTM grid by averaging its complex interferogram (amplitude x e^{i psi}),
never by nearest neighbour (which would leave pairs up to half a pixel apart; see ``pyunwrap.alignment``).

Known issue handled here: the multilooked GeoTIFFs carry the FULL-resolution transform (the looks were not
applied to it). If the raster's shape times the looks matches the full-resolution size in ``result.json``, the
transform is scaled by the looks (range = columns, azimuth = rows). The fix is recorded in ``windows.json``.

Output windows have the format of ``realistic.extract_real_windows`` (k_hyp3 is all -128: no reference
unwrapping), so every notebook-03 tool works on them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np


def local_products(root):
    """Pair folders under `root`, sorted by dates, with their files and processing facts."""
    out = []
    for f in sorted(Path(root).iterdir()):
        w = f / "wrapped_phase.tif"
        if not (f.is_dir() and w.exists() and (f / "result.json").exists()):
            continue
        try:
            d1, d2 = (date.fromisoformat(x) for x in f.name.split("_")[:2])
        except ValueError:
            continue
        r = json.loads((f / "result.json").read_text())
        md = r.get("metadata", {})
        out.append(
            {
                "folder": f,
                "d1": d1,
                "d2": d2,
                "files": {
                    "wrapped": w,
                    "amp": f / "amplitude.tif" if (f / "amplitude.tif").exists() else None,
                },
                "looks": (md.get("looks_azimuth"), md.get("looks_range")),
                "goldstein": md.get("goldstein_applied"),
                "platform": md.get("reference_platform"),
                "full_shape": (
                    r.get("profile", {}).get("height"),
                    r.get("profile", {}).get("width"),
                ),
                "full_transform": r.get("profile", {}).get("transform", {}).get("__affine__"),
            }
        )
    return sorted(out, key=lambda p: (p["d1"], p["d2"]))


def fixed_transform(p, src):
    """The raster's transform, scaled by the looks when it is the full-resolution one (see module doc)."""
    from rasterio.transform import Affine

    t = src.transform
    la, lr = p["looks"]
    H, W = p["full_shape"]
    if (
        la
        and lr
        and H
        and W
        and abs(src.height * la - H) <= la
        and abs(src.width * lr - W) <= lr
        and p["full_transform"] is not None
        and np.allclose(tuple(t)[:6], p["full_transform"][:6])
    ):
        return t * Affine.scale(lr, la), True
    return t, False


def _utm_crs(lon, lat):
    return f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"


def build_local_windows(
    products,
    out_dir,
    res=40.0,
    size=256,
    min_valid=0.9,
    crs=None,
    bbox_lonlat=None,
    max_windows=None,
    verbose=True,
):
    """Resample every pair onto one UTM grid (complex average) and cut `size` x `size` windows valid in at least
    `min_valid` of their pixels for ALL pairs (non-overlapping, greedy on a half-window stride). `bbox_lonlat`
    (lon0, lat0, lon1, lat1) limits the grid. Resumable: returns the existing windows if windows.json exists.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "windows.json").exists():
        return sorted(out_dir.glob("win_*.npz")), json.loads((out_dir / "windows.json").read_text())
    # common footprint (lon/lat) of all pairs, with the fixed transforms
    fixes, boxes = [], []
    for p in products:
        with rasterio.open(p["files"]["wrapped"]) as s:
            t, fixed = fixed_transform(p, s)
            fixes.append(fixed)
            cs = [t * (c, r) for c, r in [(0, 0), (s.width, 0), (0, s.height), (s.width, s.height)]]
            xs, ys = zip(*cs)
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
            src_crs = s.crs
    lo0, la0 = max(b[0] for b in boxes), max(b[1] for b in boxes)
    lo1, la1 = min(b[2] for b in boxes), min(b[3] for b in boxes)
    if bbox_lonlat is not None:
        lo0, la0, lo1, la1 = (
            max(lo0, bbox_lonlat[0]),
            max(la0, bbox_lonlat[1]),
            min(lo1, bbox_lonlat[2]),
            min(la1, bbox_lonlat[3]),
        )
    crs = crs or _utm_crs((lo0 + lo1) / 2, (la0 + la1) / 2)
    x0, y0, x1, y1 = transform_bounds(src_crs, crs, lo0, la0, lo1, la1)
    x0, y1 = np.floor(x0 / res) * res, np.ceil(y1 / res) * res
    Wd, Hd = int((x1 - x0) // res), int((y1 - y0) // res)
    dst_t = from_origin(x0, y1, res, res)
    P = len(products)
    psi = np.zeros((P, Hd, Wd), np.int16)
    logamp = np.zeros((P, Hd, Wd), np.float16)
    valid = np.ones((Hd, Wd), bool)
    for i, p in enumerate(products):
        with rasterio.open(p["files"]["wrapped"]) as s:
            t, _ = fixed_transform(p, s)
            ph = s.read(1).astype(np.float32)
        if p["files"]["amp"] is not None:
            with rasterio.open(p["files"]["amp"]) as s:
                a = s.read(1).astype(np.float32)
        else:
            a = np.ones_like(ph)
        ok = np.isfinite(ph) & np.isfinite(a) & (a > 0) & (ph != 0)
        a = np.where(ok, a, 0.0).astype(np.float32)
        ph = np.where(ok, ph, 0.0)
        src = np.stack([a * np.cos(ph), a * np.sin(ph), a, ok.astype(np.float32)])
        dst = np.zeros((4, Hd, Wd), np.float32)
        for b in range(4):
            reproject(
                src[b],
                dst[b],
                src_transform=t,
                src_crs=src_crs,
                dst_transform=dst_t,
                dst_crs=crs,
                resampling=Resampling.average,
                src_nodata=None,
                dst_nodata=0,
            )
        v = dst[3] > 0.5
        valid &= v
        psi[i] = np.round(np.angle(dst[0] + 1j * dst[1]) / np.pi * 32767).astype(np.int16)
        logamp[i] = np.log(
            np.where(v & (dst[2] > 0), dst[2] / np.maximum(dst[3], 1e-6), 1.0)
        ).astype(np.float16)
        if verbose and (i + 1) % 10 == 0:
            print(f"  resampled {i + 1}/{P} pairs", flush=True)
    # windows: greedy, non-overlapping, half-window stride
    taken = np.zeros((Hd, Wd), bool)
    kept = []
    pairs = [(p["d1"].isoformat(), p["d2"].isoformat()) for p in products]
    for r in range(0, Hd - size + 1, size // 2):
        for c in range(0, Wd - size + 1, size // 2):
            if max_windows is not None and len(kept) >= max_windows:
                break
            if (
                taken[r : r + size, c : c + size].any()
                or valid[r : r + size, c : c + size].mean() < min_valid
            ):
                continue
            taken[r : r + size, c : c + size] = True
            bx, by = x0 + c * res, y1 - r * res
            f = out_dir / f"win_{len(kept):04d}.npz"
            np.savez_compressed(
                f,
                psi=psi[:, r : r + size, c : c + size],
                logamp=logamp[:, r : r + size, c : c + size],
                k_hyp3=np.full((P, size, size), -128, np.int8),
                pairs=np.array(pairs),
                valid=valid[r : r + size, c : c + size],
                bounds=np.array([bx, by - size * res, bx + size * res, by]),
            )
            kept.append(f)
    meta = {
        "source": str(Path(products[0]["folder"]).parent),
        "crs": crs,
        "pixel_m": res,
        "size": size,
        "kept": len(kept),
        "pairs": pairs,
        "grid_shape": [Hd, Wd],
        "grid_bounds": [x0, y1 - Hd * res, x0 + Wd * res, y1],
        "valid_share_of_grid": float(valid.mean()),
        "resampling": "complex average (amplitude-weighted) from each pair's own radar-geometry grid",
        "transform_scaled_by_looks": int(sum(fixes)),
        "looks (az, rg)": list(products[0]["looks"]),
        "goldstein_applied": sorted({str(p["goldstein"]) for p in products}),
        "platforms": sorted({str(p["platform"]) for p in products}),
        "reference_unwrapping": None,
    }
    (out_dir / "windows.json").write_text(json.dumps(meta, indent=1))
    if verbose:
        print(
            f"  {len(kept)} windows of {size} px at {res:g} m; grid {Hd} x {Wd}, all pairs valid on {100 * valid.mean():.1f} %"
        )
    return kept, meta
