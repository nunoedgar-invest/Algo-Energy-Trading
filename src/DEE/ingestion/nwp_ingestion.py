"""
dee_nwp_ingestion.py
====================
Decorrelated Ensemble Engine — NWP data ingestion pipeline.

Fetches, validates, and normalises forecast data from four NWP sources:
  - ECMWF HRES   (0.10°,  ~9 km,  via MARS API)
  - GFS          (0.25°,  ~25 km, via NOAA NOMADS HTTP)
  - ICON-EU      (0.0625°, ~6 km, via DWD open data)
  - AROME        (0.025°, ~2.5 km, via Météo-France API, D+0..D+2 only)

Implements a waterfall trigger: runs when all available models have arrived
within a configurable deadline, flagging any that are missing.

Output: Parquet file (one row per site × model × horizon) consumed by the
        DEE feature engineering layer.

Dependencies:
    pip install eccodes cfgrib xarray pandas pyarrow requests boto3 ecmwf-api-client
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import xarray as xr

log = logging.getLogger("dee.ingestion")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SiteConfig:
    """Single wind farm site descriptor."""
    site_id: str
    lat: float
    lon: float
    hub_height_m: float
    rated_power_mw: float


@dataclass
class IngestionConfig:
    """Top-level pipeline configuration."""
    sites: list[SiteConfig]
    run_times_utc: list[int] = field(default_factory=lambda: [0, 6, 12, 18])
    horizons_h: list[int]    = field(default_factory=lambda: [6, 12, 24, 48])
    waterfall_deadline_min: int = 45        # wait at most N min after nominal NWP release
    poll_interval_s: int = 60              # how often to recheck pending models
    output_dir: Path = Path("data/nwp_raw")
    cache_dir: Path  = Path("data/nwp_cache")

    # NWP variables to extract (CF standard names where possible)
    variables: list[str] = field(default_factory=lambda: [
        "wind_speed",        # derived from u/v at hub height
        "wind_from_direction",
        "eastward_wind",     # u-component at 100 m
        "northward_wind",    # v-component at 100 m
        "surface_air_pressure",
        "atmosphere_boundary_layer_thickness",
        "air_temperature",   # 2 m
    ])

    # Model-specific toggles
    use_ecmwf: bool = True
    use_gfs:   bool = True
    use_icon:  bool = True
    use_arome: bool = True  # only used for horizons ≤ 48 h

    # Quality thresholds
    max_missing_fraction: float = 0.05    # reject model if > 5 % of values are NaN
    wind_speed_max_ms: float = 50.0       # physical sanity cap
    blh_min_m: float = 10.0
    blh_max_m: float = 5000.0


# ---------------------------------------------------------------------------
# Model availability tracking
# ---------------------------------------------------------------------------

@dataclass
class ModelStatus:
    name: str
    available: bool = False
    fetched_at: Optional[datetime] = None
    error: Optional[str] = None
    coverage_fraction: float = 1.0        # fraction of expected records present


def _all_required_available(statuses: dict[str, ModelStatus]) -> bool:
    return all(s.available for s in statuses.values())


def _any_available(statuses: dict[str, ModelStatus]) -> bool:
    return any(s.available for s in statuses.values())


# ---------------------------------------------------------------------------
# ECMWF HRES  (via ecmwf-api-client — requires ~/.ecmwfapirc with key + email)
# ---------------------------------------------------------------------------

def fetch_ecmwf(
    run_dt: datetime,
    cfg: IngestionConfig,
    status: ModelStatus,
) -> Optional[xr.Dataset]:
    """
    Fetch ECMWF HRES gridded forecasts via the MARS API.

    Requires:  pip install ecmwf-api-client
               ~/.ecmwfapirc  containing:
                   { "url": "https://api.ecmwf.int/v1",
                     "key": "<your_key>",
                     "email": "<your_email>" }

    Returns an xr.Dataset with dimensions (time, latitude, longitude).
    """
    try:
        from ecmwf.api import ECMWFDataServer  # type: ignore
    except ImportError:
        log.warning("ecmwf-api-client not installed — skipping ECMWF")
        status.error = "ecmwf-api-client not installed"
        return None

    cache_path = cfg.cache_dir / f"ecmwf_{run_dt:%Y%m%d_%H}z.grib2"
    if cache_path.exists():
        log.info("ECMWF cache hit: %s", cache_path)
    else:
        server = ECMWFDataServer()
        # GRIB2 parameter IDs for u100, v100, sp, blh, t2m
        server.retrieve({
            "class":   "od",
            "stream":  "oper",
            "type":    "fc",
            "date":    run_dt.strftime("%Y-%m-%d"),
            "time":    f"{run_dt.hour:02d}00",
            "step":    "/".join(str(h) for h in cfg.horizons_h),
            "levtype": "sfc",
            "param":   "100u/100v/sp/blh/2t",
            "grid":    "0.1/0.1",
            "area":    _site_bounding_box(cfg.sites, pad_deg=1.0),
            "format":  "grib2",
            "target":  str(cache_path),
        })
        log.info("ECMWF HRES fetched → %s", cache_path)

    ds = _grib_to_xarray(cache_path, model_name="ecmwf")
    status.available = True
    status.fetched_at = datetime.now(tz=timezone.utc)
    return ds


# ---------------------------------------------------------------------------
# GFS  (NOAA NOMADS — public HTTP, no credentials required)
# ---------------------------------------------------------------------------

GFS_BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

def fetch_gfs(
    run_dt: datetime,
    cfg: IngestionConfig,
    status: ModelStatus,
) -> Optional[xr.Dataset]:
    """
    Fetch GFS 0.25° forecast subsets via the NOMADS filter service.
    Retrieves UGRD/VGRD at 100 m AGL, PRES surface, HPBL, TMP 2 m.
    """
    cache_path = cfg.cache_dir / f"gfs_{run_dt:%Y%m%d_%H}z.grib2"
    if cache_path.exists():
        log.info("GFS cache hit: %s", cache_path)
    else:
        grib_chunks = []
        lat_min, lat_max, lon_min, lon_max = _site_bounding_box(cfg.sites, pad_deg=1.5, fmt="nomads")

        for h in cfg.horizons_h:
            params = {
                "file":     f"gfs.t{run_dt.hour:02d}z.pgrb2.0p25.f{h:03d}",
                "dir":      f"/gfs.{run_dt:%Y%m%d}/{run_dt.hour:02d}/atmos",
                "var_UGRD": "on",
                "var_VGRD": "on",
                "var_PRES": "on",
                "var_HPBL": "on",
                "var_TMP":  "on",
                "lev_100_m_above_ground": "on",
                "lev_surface":            "on",
                "lev_2_m_above_ground":   "on",
                "subregion": "",
                "leftlon":  lon_min,
                "rightlon": lon_max,
                "toplat":   lat_max,
                "bottomlat": lat_min,
            }
            url = GFS_BASE + "?" + "&".join(f"{k}={v}" for k, v in params.items())
            chunk_path = cfg.cache_dir / f"gfs_{run_dt:%Y%m%d_%H}z_f{h:03d}.grib2"
            _http_download(url, chunk_path, timeout=120)
            grib_chunks.append(chunk_path)

        # Merge per-horizon grib files into one
        with open(cache_path, "wb") as out:
            for p in grib_chunks:
                out.write(p.read_bytes())
        log.info("GFS fetched → %s", cache_path)

    ds = _grib_to_xarray(cache_path, model_name="gfs")
    status.available = True
    status.fetched_at = datetime.now(tz=timezone.utc)
    return ds


# ---------------------------------------------------------------------------
# ICON-EU  (DWD open data — public HTTP)
# ---------------------------------------------------------------------------

DWD_BASE = "https://opendata.dwd.de/weather/nwp/icon-eu/grib"

def fetch_icon(
    run_dt: datetime,
    cfg: IngestionConfig,
    status: ModelStatus,
) -> Optional[xr.Dataset]:
    """
    Fetch ICON-EU 0.0625° forecasts from DWD open data.
    Variables: U/V at 100 m, PMSL, HPBL, T_2M.
    Files are bzip2-compressed GRIB2.
    """
    import bz2

    cache_path = cfg.cache_dir / f"icon_{run_dt:%Y%m%d_%H}z.grib2"
    if cache_path.exists():
        log.info("ICON-EU cache hit: %s", cache_path)
    else:
        var_map = {
            "U_100M": "u_100m",
            "V_100M": "v_100m",
            "PMSL":   "pmsl",
            "HPBL":   "hpbl",
            "T_2M":   "t_2m",
        }
        grib_chunks = []
        hh = f"{run_dt.hour:02d}"

        for h in cfg.horizons_h:
            for dwd_name in var_map:
                url = (
                    f"{DWD_BASE}/{hh}/{dwd_name.lower()}/"
                    f"icon-eu_europe_regular-lat-lon_single-level_"
                    f"{run_dt:%Y%m%d%H}_{h:03d}_{dwd_name}.grib2.bz2"
                )
                bz2_path = cfg.cache_dir / f"icon_{run_dt:%Y%m%d_%H}z_f{h:03d}_{dwd_name}.grib2.bz2"
                raw_path = bz2_path.with_suffix("")
                _http_download(url, bz2_path, timeout=90)
                raw_path.write_bytes(bz2.decompress(bz2_path.read_bytes()))
                grib_chunks.append(raw_path)

        with open(cache_path, "wb") as out:
            for p in grib_chunks:
                out.write(p.read_bytes())
        log.info("ICON-EU fetched → %s", cache_path)

    ds = _grib_to_xarray(cache_path, model_name="icon")
    status.available = True
    status.fetched_at = datetime.now(tz=timezone.utc)
    return ds


# ---------------------------------------------------------------------------
# AROME  (Météo-France API — free tier, D+0..D+2 only)
# ---------------------------------------------------------------------------

MF_BASE = "https://public-api.meteofrance.fr/public/arome/1.0"

def fetch_arome(
    run_dt: datetime,
    cfg: IngestionConfig,
    status: ModelStatus,
    api_key: str = "",
) -> Optional[xr.Dataset]:
    """
    Fetch AROME 0.025° forecasts from the Météo-France public API.

    Only covers horizons ≤ 48 h. Requires a free API key from
    https://portail-api.meteofrance.fr — set via env var MF_API_KEY
    or pass api_key directly.
    """
    api_key = api_key or os.environ.get("MF_API_KEY", "")
    if not api_key:
        log.warning("MF_API_KEY not set — skipping AROME")
        status.error = "MF_API_KEY not set"
        return None

    short_horizons = [h for h in cfg.horizons_h if h <= 48]
    if not short_horizons:
        status.error = "No horizons ≤ 48 h requested — AROME not needed"
        return None

    cache_path = cfg.cache_dir / f"arome_{run_dt:%Y%m%d_%H}z.grib2"
    if cache_path.exists():
        log.info("AROME cache hit: %s", cache_path)
    else:
        grib_chunks = []
        for h in short_horizons:
            valid_dt = run_dt + timedelta(hours=h)
            url = (
                f"{MF_BASE}/wcs/MF-NWP-HIGHRES-AROME-0025-FRANCE-WCS"
                f"?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
                f"&COVERAGEID=U_COMPONENT_OF_WIND__SPECIFIC_HEIGHT_LEVEL_ABOVE_GROUND___"
                f"{run_dt:%Y-%m-%dT%H:%M:%SZ}"
                f"&FORMAT=application/wmo-grib2"
                f"&SUBSET=time({valid_dt:%Y-%m-%dT%H:%M:%SZ})"
                f"&SUBSET=lat({cfg.sites[0].lat - 1},{cfg.sites[-1].lat + 1})"
                f"&SUBSET=long({cfg.sites[0].lon - 1},{cfg.sites[-1].lon + 1})"
            )
            chunk_path = cfg.cache_dir / f"arome_{run_dt:%Y%m%d_%H}z_f{h:03d}.grib2"
            _http_download(url, chunk_path, timeout=90, headers={"apikey": api_key})
            grib_chunks.append(chunk_path)

        with open(cache_path, "wb") as out:
            for p in grib_chunks:
                out.write(p.read_bytes())
        log.info("AROME fetched → %s", cache_path)

    ds = _grib_to_xarray(cache_path, model_name="arome")
    status.available = True
    status.fetched_at = datetime.now(tz=timezone.utc)
    return ds


# ---------------------------------------------------------------------------
# Waterfall trigger
# ---------------------------------------------------------------------------

def waterfall_trigger(
    run_dt: datetime,
    cfg: IngestionConfig,
    mf_api_key: str = "",
) -> dict[str, Optional[xr.Dataset]]:
    """
    Attempt to fetch all four NWP models. Wait up to
    cfg.waterfall_deadline_min for all models to arrive,
    polling every cfg.poll_interval_s seconds.

    Returns a dict of {model_name: xr.Dataset | None}.
    Missing models are None and logged as warnings.
    """
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    statuses: dict[str, ModelStatus] = {
        "ecmwf": ModelStatus("ecmwf"),
        "gfs":   ModelStatus("gfs"),
        "icon":  ModelStatus("icon"),
        "arome": ModelStatus("arome"),
    }
    datasets: dict[str, Optional[xr.Dataset]] = {k: None for k in statuses}

    deadline = datetime.now(tz=timezone.utc) + timedelta(minutes=cfg.waterfall_deadline_min)
    fetchers = {
        "ecmwf": lambda: fetch_ecmwf(run_dt, cfg, statuses["ecmwf"]),
        "gfs":   lambda: fetch_gfs(run_dt, cfg, statuses["gfs"]),
        "icon":  lambda: fetch_icon(run_dt, cfg, statuses["icon"]),
        "arome": lambda: fetch_arome(run_dt, cfg, statuses["arome"], mf_api_key),
    }
    enabled = {
        "ecmwf": cfg.use_ecmwf,
        "gfs":   cfg.use_gfs,
        "icon":  cfg.use_icon,
        "arome": cfg.use_arome,
    }

    while datetime.now(tz=timezone.utc) < deadline:
        for name, fetcher in fetchers.items():
            if not enabled[name] or statuses[name].available:
                continue
            log.info("Attempting fetch: %s", name)
            try:
                ds = fetcher()
                if ds is not None:
                    datasets[name] = ds
            except Exception as exc:
                log.warning("Fetch failed for %s: %s — will retry", name, exc)
                statuses[name].error = str(exc)

        pending = [n for n, s in statuses.items() if enabled[n] and not s.available]
        if not pending:
            log.info("All NWP models fetched successfully.")
            break
        log.info("Still waiting for: %s. Sleeping %ds …", pending, cfg.poll_interval_s)
        time.sleep(cfg.poll_interval_s)

    # Report anything still missing after deadline
    for name, s in statuses.items():
        if enabled[name] and not s.available:
            log.warning("MISSING after deadline: %s — %s. coverage_flag=False.", name, s.error)

    return datasets


# ---------------------------------------------------------------------------
# GRIB → xarray normalisation
# ---------------------------------------------------------------------------

def _grib_to_xarray(path: Path, model_name: str) -> xr.Dataset:
    """
    Open a GRIB2 file with cfgrib and return a normalised xr.Dataset.
    Derives wind_speed and wind_from_direction from u/v components.
    """
    try:
        ds_raw = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    except Exception as exc:
        raise RuntimeError(f"cfgrib open failed for {model_name}: {exc}") from exc

    # Build a clean dataset with standardised variable names
    rename_map = {
        "u100": "u_100m", "v100": "v_100m",
        "100u": "u_100m", "100v": "v_100m",
        "sp":   "surface_pressure",
        "pmsl": "surface_pressure",
        "blh":  "blh",   "hpbl": "blh",
        "t2m":  "t_2m",
    }
    ds = ds_raw.rename({k: v for k, v in rename_map.items() if k in ds_raw})

    # Derive wind speed and direction from u/v
    if "u_100m" in ds and "v_100m" in ds:
        ds["wind_speed_100m"] = np.sqrt(ds["u_100m"] ** 2 + ds["v_100m"] ** 2)
        ds["wind_dir_100m"]   = (270 - np.degrees(np.arctan2(ds["v_100m"], ds["u_100m"]))) % 360

    ds.attrs["model"] = model_name
    ds.attrs["source_file"] = str(path)
    return ds


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------

def quality_check(ds: xr.Dataset, model_name: str, cfg: IngestionConfig) -> xr.Dataset:
    """
    Apply per-variable quality flags and return a cleaned dataset.
    Variables that fail physical sanity checks are set to NaN.
    Raises ValueError if missing fraction exceeds cfg.max_missing_fraction.
    """
    checks = {
        "wind_speed_100m": (0.0, cfg.wind_speed_max_ms),
        "blh":             (cfg.blh_min_m, cfg.blh_max_m),
        "surface_pressure":(80_000.0, 110_000.0),    # Pa
        "t_2m":            (200.0, 340.0),           # K
    }
    for var, (lo, hi) in checks.items():
        if var not in ds:
            continue
        mask = (ds[var] < lo) | (ds[var] > hi)
        n_bad = int(mask.sum())
        if n_bad:
            log.warning("[QC] %s.%s: %d values outside [%.1f, %.1f] → NaN",
                        model_name, var, n_bad, lo, hi)
            ds[var] = ds[var].where(~mask)

    # Check overall missing fraction
    if "wind_speed_100m" in ds:
        frac_nan = float(ds["wind_speed_100m"].isnull().mean())
        if frac_nan > cfg.max_missing_fraction:
            raise ValueError(
                f"[QC] {model_name} wind_speed_100m missing fraction "
                f"{frac_nan:.1%} > threshold {cfg.max_missing_fraction:.1%}"
            )

    return ds


# ---------------------------------------------------------------------------
# Site extraction (nearest-neighbour interpolation)
# ---------------------------------------------------------------------------

def extract_sites(
    datasets: dict[str, Optional[xr.Dataset]],
    cfg: IngestionConfig,
    run_dt: datetime,
) -> pd.DataFrame:
    """
    Interpolate each NWP dataset to the configured site lat/lon coordinates
    and return a tidy long-format DataFrame.

    Columns:
        run_time, site_id, model, horizon_h, variable, value, coverage_flag
    """
    records = []
    model_available = {name: ds is not None for name, ds in datasets.items()}

    for name, ds in datasets.items():
        if ds is None:
            continue
        try:
            ds = quality_check(ds, name, cfg)
        except ValueError as exc:
            log.error("QC rejection: %s", exc)
            model_available[name] = False
            continue

        for site in cfg.sites:
            ds_site = ds.sel(
                latitude=site.lat,
                longitude=site.lon,
                method="nearest",
            )
            for h in cfg.horizons_h:
                valid_dt = run_dt + timedelta(hours=h)
                try:
                    ds_t = ds_site.sel(valid_time=valid_dt, method="nearest")
                except KeyError:
                    ds_t = ds_site.isel(step=0)  # fallback for different time coord names

                for var in [
                    "wind_speed_100m", "wind_dir_100m",
                    "u_100m", "v_100m",
                    "surface_pressure", "blh", "t_2m",
                ]:
                    if var not in ds_t:
                        continue
                    val = float(ds_t[var].values)
                    records.append({
                        "run_time":     run_dt,
                        "site_id":      site.site_id,
                        "model":        name,
                        "horizon_h":    h,
                        "variable":     var,
                        "value":        val,
                        "coverage_flag": model_available[name],
                    })

    df = pd.DataFrame(records)
    df["run_time"] = pd.to_datetime(df["run_time"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Top-level pipeline entry point
# ---------------------------------------------------------------------------

def run_ingestion(
    run_dt: datetime,
    cfg: IngestionConfig,
    mf_api_key: str = "",
) -> pd.DataFrame:
    """
    Full ingestion pipeline for a single NWP run.

    1. Waterfall-fetch all configured NWP models.
    2. Quality-control each dataset.
    3. Interpolate to configured sites.
    4. Persist normalised output as Parquet.

    Returns the tidy DataFrame.
    """
    log.info("=== DEE NWP ingestion | run %s ===", run_dt.isoformat())

    datasets = waterfall_trigger(run_dt, cfg, mf_api_key=mf_api_key)

    if not _any_available(
        {k: type("S", (), {"available": ds is not None})()  # lightweight shim
         for k, ds in datasets.items()}
    ):
        raise RuntimeError(f"No NWP data available for run {run_dt} — aborting.")

    df = extract_sites(datasets, cfg, run_dt)

    out_path = cfg.output_dir / f"nwp_{run_dt:%Y%m%d_%H}z.parquet"
    df.to_parquet(out_path, index=False)
    log.info("Saved %d records → %s", len(df), out_path)

    # Summary coverage log
    present = df[df["coverage_flag"]]["model"].unique().tolist()
    absent  = [m for m in ["ecmwf", "gfs", "icon", "arome"] if m not in present]
    log.info("Models present: %s", present)
    if absent:
        log.warning("Models absent (coverage_flag=False): %s", absent)

    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _site_bounding_box(
    sites: list[SiteConfig],
    pad_deg: float = 1.0,
    fmt: str = "mars",
) -> str | tuple:
    """Return a bounding box string for MARS or NOMADS filter APIs."""
    lats = [s.lat for s in sites]
    lons = [s.lon for s in sites]
    n = max(lats) + pad_deg
    s = min(lats) - pad_deg
    w = min(lons) - pad_deg
    e = max(lons) + pad_deg
    if fmt == "mars":
        return f"{n}/{w}/{s}/{e}"      # N/W/S/E
    return s, n, w, e                  # NOMADS: lat_min, lat_max, lon_min, lon_max


def _http_download(url: str, dest: Path, timeout: int = 120, headers: dict | None = None) -> None:
    """Stream-download a URL to dest, with retry on transient errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=headers or {}) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            return
        except requests.RequestException as exc:
            log.warning("Download attempt %d/3 failed (%s): %s", attempt, url, exc)
            if attempt < 3:
                time.sleep(10 * attempt)
    raise RuntimeError(f"Download failed after 3 attempts: {url}")


# ---------------------------------------------------------------------------
# CLI / smoke-test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DEE NWP ingestion pipeline")
    parser.add_argument("--run-time", default="2025-04-01T00:00:00Z",
                        help="ISO-8601 UTC run time, e.g. 2025-04-01T00:00:00Z")
    parser.add_argument("--out-dir", default="data/nwp_raw")
    parser.add_argument("--mf-api-key", default=os.environ.get("MF_API_KEY", ""))
    args = parser.parse_args()

    run_dt = datetime.fromisoformat(args.run_time.replace("Z", "+00:00"))

    # Example: two Swiss wind farm sites
    sites = [
        SiteConfig("WF_CH_001", lat=47.15, lon=7.25, hub_height_m=120, rated_power_mw=50.0),
        SiteConfig("WF_CH_002", lat=46.80, lon=8.40, hub_height_m=100, rated_power_mw=30.0),
    ]

    cfg = IngestionConfig(
        sites=sites,
        output_dir=Path(args.out_dir),
        cache_dir=Path("data/nwp_cache"),
    )

    df = run_ingestion(run_dt, cfg, mf_api_key=args.mf_api_key)
    print(df.head(20).to_string(index=False))


