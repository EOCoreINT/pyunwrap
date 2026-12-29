"""Real Sentinel-1 test sites outside the training scene: an out-of-domain test bench.

The real data of the paper (and of models v1 / v2) is one Sentinel-1 track over central Mexico, one season, one
processor. Windows held out from that scene test generalisation in space inside ONE domain. This module builds the
same kind of windows for whole other sites (other land cover, deformation, terrain, climate, tracks), so every model
can be scored where it has never been, not even for calibration.

The chain reproduces the one behind the Mexico windows:

1. ``track_census``   Sentinel-1 tracks over the site (ASF burst catalogue; read-only, free).
2. ``burst_dates``    VV bursts of one track per date over the site (cached as JSON).
3. ``plan_jobs``      same-satellite 12- and 24-day pairs (so triplets ab + bc - ac exist), contiguous bursts of
                      one sub-swath, at most 15 bursts per job.
4. ``submit_or_reuse`` HyP3 ``INSAR_ISCE_MULTI_BURST`` jobs at 10x2 looks (40 m, 20 looks), as for Mexico.
                      **Nothing is submitted unless ``submit=True``** (submitting uses HyP3 credits).
5. ``download_jobs``  products are unzipped and only the layers the windows need are kept.
6. ``build_site_windows`` 256 x 256 windows in the format of ``realistic.extract_real_windows`` (wrapped phase,
                      log amplitude, HyP3-SNAPHU k where reliable, pairs, bounds).

Needs ``asf_search`` (steps 1-3) and ``hyp3_sdk`` (steps 4-5); the Earthdata login is read from ``~/.netrc``.
"""

from __future__ import annotations

import itertools
import json
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from pyunwrap import realistic as ri

KEEP_LAYERS = ("wrapped_phase", "unw_phase", "corr", "amp", "conncomp")
HYP3_JOB_TYPE = "INSAR_ISCE_MULTI_BURST"


@dataclass
class Site:
    """A test site. `bbox` = (min_lon, min_lat, max_lon, max_lat). Leave `direction` / `relative_orbit` as None to
    take the track with the most dates from the census; `extra_tracks` adds more (direction, orbit) pairs.
    """

    name: str
    bbox: tuple
    start: str
    end: str
    why: str = ""
    direction: str | None = None
    relative_orbit: int | None = None
    extra_tracks: list = field(default_factory=list)
    max_dates: int = 21  # as the Mexico stack (21 acquisitions -> 36 pairs)

    def as_dict(self):
        return asdict(self)


# Held-out sites, each chosen for one axis of domain shift. Edit freely; the census shows what is covered.
SITES = {
    "silesia": Site(
        "silesia",
        (18.35, 50.00, 19.00, 50.32),
        "2026-04-01",
        "2026-09-30",
        "coal mining: steep, local subsidence troughs (several fringes per pair); temperate farmland,"
        " forest and towns",
    ),
    "central_valley": Site(
        "central_valley",
        (-119.75, 35.95, -119.30, 36.25),
        "2026-04-01",
        "2026-09-30",
        "irrigated agriculture: crop-cycle decorrelation and groundwater subsidence; flat",
    ),
    "tehran": Site(
        "tehran",
        (51.00, 35.45, 51.45, 35.70),
        "2026-04-01",
        "2026-09-30",
        "arid plain with fast groundwater subsidence; high coherence, little vegetation",
    ),
    # Valais and Groningen use 2025, inside the EGMS 2020-2025 release, so EGMS can check their accuracy
    "valais": Site(
        "valais",
        (7.20, 46.05, 7.75, 46.35),
        "2025-06-15",
        "2025-10-15",
        "high mountains: layover/shadow, strong terrain-correlated atmosphere, glaciers and slopes",
    ),
    "groningen": Site(
        "groningen",
        (6.45, 53.13, 6.90, 53.40),
        "2025-04-01",
        "2025-09-30",
        "flat farmland over the Groningen gas field: crop-cycle decorrelation, slow subsidence; EGMS and"
        " levelling for reference",
    ),
}


def aoi_wkt(bbox):
    w, s, e, n = bbox
    return f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"


def _asf():
    import asf_search as asf

    return asf


def _burst_records(results):
    out = []
    for r in results:
        p = r.properties
        b = p.get("burst") or {}
        out.append(
            {
                "date": str(p["startTime"])[:10],
                "platform": str(p.get("platform", "")).replace("Sentinel-", "S"),
                "direction": str(p.get("flightDirection", "")).upper(),
                "orbit": int(p.get("pathNumber")),
                "burst": b.get("fullBurstID"),
                "subswath": b.get("subswath"),
                "file": p.get("fileID"),
            }
        )
    return out


def track_census(site, days=36):
    """Tracks over the site in the first `days` days of its period: one row per (direction, relative orbit) with
    the dates, platforms and bursts seen. Read-only catalogue search."""
    import pandas as pd

    asf = _asf()
    t0 = datetime.fromisoformat(site.start)
    res = asf.search(
        dataset=asf.DATASET.SLC_BURST,
        intersectsWith=aoi_wkt(site.bbox),
        polarization=asf.POLARIZATION.VV,
        start=t0.strftime("%Y-%m-%dT00:00:00Z"),
        end=(t0 + timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z"),
    )
    rec = pd.DataFrame(_burst_records(res))
    if rec.empty:
        return rec
    g = rec.groupby(["direction", "orbit"])
    return pd.DataFrame(
        {
            "dates": g["date"].nunique(),
            "platforms": g["platform"].agg(lambda s: ",".join(sorted(set(s)))),
            "bursts per date": g.apply(
                lambda d: d.groupby("date")["burst"].nunique().median(), include_groups=False
            ),
            "sub-swaths": g["subswath"].agg(lambda s: ",".join(sorted(set(s)))),
        }
    ).sort_values("dates", ascending=False)


def burst_dates(site, direction, orbit, cache_dir):
    """{date: {"platform": ..., "bursts": {fullBurstID: granule}}} for the VV bursts of one track over the site
    during its period; cached in `cache_dir`."""
    cache = Path(cache_dir) / f"bursts_{site.name}_{direction[0]}{orbit:03d}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    asf = _asf()
    res = asf.search(
        dataset=asf.DATASET.SLC_BURST,
        intersectsWith=aoi_wkt(site.bbox),
        polarization=asf.POLARIZATION.VV,
        relativeOrbit=orbit,
        flightDirection=direction,
        start=f"{site.start}T00:00:00Z",
        end=f"{site.end}T23:59:59Z",
    )
    out = {}
    for r in _burst_records(res):
        d = out.setdefault(r["date"], {"platform": r["platform"], "bursts": {}})
        d["bursts"][r["burst"]] = r["file"]
    out = dict(sorted(out.items()))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def contiguous(ids, max_bursts=15):
    """The longest run of consecutive burst numbers in the sub-swath with the most bursts (HyP3 needs contiguous
    bursts; one sub-swath keeps every job simple), at most `max_bursts`."""
    by_swath = {}
    for full_id in ids:
        _, number, swath = full_id.split("_")
        by_swath.setdefault(swath, []).append((int(number), full_id))
    best = []
    for items in by_swath.values():
        items.sort()
        run = [items[0]]
        for a, b in itertools.pairwise(items):
            if b[0] == a[0] + 1:
                run.append(b)
            else:
                best = max(best, run, key=len)
                run = [b]
        best = max(best, run, key=len)
    return sorted(full_id for _, full_id in best)[:max_bursts]


def plan_pairs(dates, neighbours=2, max_dates=21):
    """Same-satellite pairs: each date with its next `neighbours` dates of the same platform (12 and 24 days for
    one Sentinel-1 unit), so the triplets (12, 12, 24 days) exist. `dates`: the output of `burst_dates`.
    """
    use = list(dates)[:max_dates]
    by_plat = {}
    for d in use:
        by_plat.setdefault(dates[d]["platform"], []).append(d)
    pairs = []
    for ds in by_plat.values():
        for i, d1 in enumerate(ds):
            pairs += [(d1, d2) for d2 in ds[i + 1 : i + 1 + neighbours]]
    return sorted(pairs)


def job_prefix(site, direction, orbit):
    return f"pyunwrap_ood_{site.name}_{direction[0]}{orbit:03d}"


def plan_jobs(site, direction, orbit, cache_dir, neighbours=2, max_bursts=15):
    """One row per pair: job name, dates, interval, burst granules of reference and secondary (the contiguous
    bursts both dates share)."""
    import pandas as pd

    dates = burst_dates(site, direction, orbit, cache_dir)
    rows = []
    for d1, d2 in plan_pairs(dates, neighbours, site.max_dates):
        b1, b2 = dates[d1]["bursts"], dates[d2]["bursts"]
        common = contiguous(sorted(set(b1) & set(b2)), max_bursts) if set(b1) & set(b2) else []
        rows.append(
            {
                "name": f"{job_prefix(site, direction, orbit)}_{d1}_{d2}",
                "d1": d1,
                "d2": d2,
                "days": (date.fromisoformat(d2) - date.fromisoformat(d1)).days,
                "platform": dates[d1]["platform"],
                "bursts": len(common),
                "reference": [b1[i] for i in common],
                "secondary": [b2[i] for i in common],
            }
        )
    plan = pd.DataFrame(rows)
    n_trip = (
        len(ri.triplets_of([(r.d1, r.d2) for r in plan.itertuples() if r.bursts]))
        if len(plan)
        else 0
    )
    plan.attrs["triplets"] = n_trip
    return plan


def hyp3_client():
    from hyp3_sdk import HyP3

    return HyP3()  # Earthdata login from ~/.netrc


def submit_or_reuse(hyp3, plan, submit=False, looks="10x2"):
    """{job name: Batch}. Existing usable jobs (pending, running or succeeded and not expired) are reused; the rest
    are submitted only if `submit` is True. Returns (jobs, report rows)."""
    from hyp3_sdk import Batch

    existing = {}
    for job in hyp3.find_jobs(job_type=HYP3_JOB_TYPE):
        if (
            job.name in set(plan["name"])
            and not job.failed()
            and not (job.succeeded() and job.expired())
            and (job.name not in existing or job.request_time > existing[job.name].request_time)
        ):
            existing[job.name] = job
    jobs, report = {}, []
    for r in plan.itertuples():
        if r.name in existing:
            jobs[r.name] = Batch([existing[r.name]])
            report.append((r.name, "reused"))
        elif not r.bursts:
            report.append((r.name, "no common bursts"))
        elif submit:
            jobs[r.name] = hyp3.submit_insar_isce_multi_burst_job(
                list(r.reference), list(r.secondary), name=r.name, looks=looks
            )
            report.append((r.name, f"submitted ({r.bursts} bursts)"))
        else:
            report.append((r.name, "not submitted (submit=False)"))
    return jobs, report


def _keep_layers(folder):
    for f in Path(folder).rglob("*"):
        if (
            f.is_file()
            and f.suffix == ".tif"
            and not any(f.name.endswith(f"_{k}.tif") for k in KEEP_LAYERS)
        ):
            f.unlink()


def download_jobs(hyp3, jobs, product_dir, watch=True):
    """Download and unzip finished jobs into `product_dir/<job name>/`, keeping only the layers in KEEP_LAYERS.
    Folders already on disk are skipped. Returns {job name: folder}."""
    from hyp3_sdk import Batch

    product_dir = Path(product_dir)
    product_dir.mkdir(parents=True, exist_ok=True)
    folders, pending = {}, Batch()
    for name, batch in jobs.items():
        target = product_dir / name
        if any(target.rglob("*_wrapped_phase.tif")):
            folders[name] = target
        else:
            pending += batch
    if len(pending) and watch:
        pending = hyp3.watch(pending)
    for job in pending:
        if not job.succeeded():
            continue
        target = product_dir / job.name
        for z in job.download_files(product_dir):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            Path(z).unlink()
        _keep_layers(target)
        folders[job.name] = target
    return folders


def build_site_windows(product_dir, prefix, out_dir, max_windows=12, min_valid=0.9, seed=0):
    """256 x 256 windows common to all products of one site and track (same format as the Mexico windows)."""
    products = ri.hyp3_products(product_dir, prefix)
    if not products:
        raise FileNotFoundError(f"no HyP3 products starting with {prefix!r} under {product_dir}")
    return ri.extract_real_windows(
        products, out_dir, None, size=256, max_windows=max_windows, min_valid=min_valid, seed=seed
    )


def build_area_windows(
    product_dir, prefix, out_dir, include_bounds_crs, max_windows=12, min_valid=0.9, seed=0
):
    """Windows only inside `include_bounds_crs` (products' CRS), e.g. the paper's Mexico test area from its own
    HyP3 stack: never used for training, calibration or selection."""
    products = ri.hyp3_products(product_dir, prefix)
    if not products:
        raise FileNotFoundError(f"no HyP3 products starting with {prefix!r} under {product_dir}")
    return ri.extract_real_windows(
        products,
        out_dir,
        None,
        size=256,
        max_windows=max_windows,
        min_valid=min_valid,
        seed=seed,
        include_bounds_crs=include_bounds_crs,
    )


def remove_products(product_dir, prefix):
    """Delete the product folders of one site/track once its windows exist (the windows keep what is needed)."""
    for f in Path(product_dir).glob(f"{prefix}*"):
        if f.is_dir():
            shutil.rmtree(f)


def site_profile(window_paths, looks=20, coherence_window=5):
    """What a site looks like to the network, per window: median measured coherence, share of low coherence,
    HyP3-reliable share, the k range of HyP3's SNAPHU per pair (a proxy of deformation + atmosphere fringes), and
    the texture statistics used to calibrate the simulator (to measure input shift against the training scene).
    """
    import pandas as pd

    rows, stats = [], []
    for w in window_paths:
        win = ri.load_window(w)
        coh = np.stack(
            [ri.input_coherence(p, coherence_window, looks, win["valid"]) for p in win["psi"]]
        )[:, win["valid"]]
        rel = win["k_hyp3"] > -128
        kr = [
            float(np.ptp(win["k_hyp3"][j][rel[j]])) if rel[j].any() else np.nan
            for j in range(len(rel))
        ]
        rows.append(
            {
                "window": Path(w).stem,
                "pairs": len(win["pairs"]),
                "median coherence": float(np.median(coh)),
                "coherence < 0.2 %": 100 * float(np.mean(coh < 0.2)),
                "HyP3 reliable %": 100 * float(rel.mean()),
                "HyP3 k range (median)": float(np.nanmedian(kr)),
                "HyP3 k range (max)": float(np.nanmax(kr)),
            }
        )
        stats += [ri.texture_stats(p, None, looks) for p in win["psi"][: min(6, len(win["psi"]))]]
    return pd.DataFrame(rows), np.mean(stats, axis=0)
