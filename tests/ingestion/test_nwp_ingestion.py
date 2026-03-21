"""
Unit tests for dee.ingestion.nwp_ingestion

Run with:  pytest tests/ingestion/test_nwp_ingestion.py -v
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from dee.ingestion.nwp_ingestion import (
    IngestionConfig,
    ModelStatus,
    SiteConfig,
    _http_download,
    _site_bounding_box,
    extract_sites,
    quality_check,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def two_sites() -> list[SiteConfig]:
    return [
        SiteConfig("WF_CH_001", lat=47.15, lon=7.25, hub_height_m=120, rated_power_mw=50.0),
        SiteConfig("WF_CH_002", lat=46.80, lon=8.40, hub_height_m=100, rated_power_mw=30.0),
    ]


@pytest.fixture
def default_cfg(two_sites, tmp_path) -> IngestionConfig:
    return IngestionConfig(
        sites=two_sites,
        horizons_h=[6, 12, 24],
        output_dir=tmp_path / "nwp_raw",
        cache_dir=tmp_path / "nwp_cache",
    )


@pytest.fixture
def run_dt() -> datetime:
    return datetime(2025, 4, 1, 0, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Bounding box
# ---------------------------------------------------------------------------

class TestSiteBoundingBox:
    def test_mars_format(self, two_sites):
        result = _site_bounding_box(two_sites, pad_deg=1.0, fmt="mars")
        assert isinstance(result, str)
        parts = [float(x) for x in result.split("/")]
        assert len(parts) == 4
        n, w, s, e = parts
        assert n > s
        assert e > w

    def test_nomads_format(self, two_sites):
        result = _site_bounding_box(two_sites, pad_deg=1.0, fmt="nomads")
        assert isinstance(result, tuple)
        lat_min, lat_max, lon_min, lon_max = result
        assert lat_max > lat_min
        assert lon_max > lon_min

    def test_padding_applied(self, two_sites):
        r1 = _site_bounding_box(two_sites, pad_deg=0.5, fmt="nomads")
        r2 = _site_bounding_box(two_sites, pad_deg=2.0, fmt="nomads")
        lat_min_1, lat_max_1, lon_min_1, lon_max_1 = r1
        lat_min_2, lat_max_2, lon_min_2, lon_max_2 = r2
        assert lat_min_2 < lat_min_1
        assert lat_max_2 > lat_max_1


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------

class TestQualityCheck:
    def _make_ds(self, wind_speed=10.0, blh=500.0, pressure=101325.0, t2m=288.0):
        """Build a minimal mock xr.Dataset."""
        import xarray as xr

        return xr.Dataset({
            "wind_speed_100m": xr.DataArray([wind_speed], dims=["time"]),
            "blh":             xr.DataArray([blh],        dims=["time"]),
            "surface_pressure":xr.DataArray([pressure],   dims=["time"]),
            "t_2m":            xr.DataArray([t2m],        dims=["time"]),
        })

    def test_valid_data_passes(self, default_cfg):
        ds = self._make_ds()
        result = quality_check(ds, "ecmwf", default_cfg)
        assert float(result["wind_speed_100m"]) == pytest.approx(10.0)

    def test_supersonic_wind_set_to_nan(self, default_cfg):
        ds = self._make_ds(wind_speed=999.0)
        result = quality_check(ds, "ecmwf", default_cfg)
        assert np.isnan(float(result["wind_speed_100m"]))

    def test_negative_wind_speed_set_to_nan(self, default_cfg):
        ds = self._make_ds(wind_speed=-5.0)
        result = quality_check(ds, "ecmwf", default_cfg)
        assert np.isnan(float(result["wind_speed_100m"]))

    def test_excessive_missing_raises(self, default_cfg):
        import xarray as xr

        ds = xr.Dataset({
            "wind_speed_100m": xr.DataArray([np.nan] * 100, dims=["time"]),
        })
        with pytest.raises(ValueError, match="missing fraction"):
            quality_check(ds, "ecmwf", default_cfg)

    def test_blh_out_of_range_set_to_nan(self, default_cfg):
        ds = self._make_ds(blh=99999.0)
        result = quality_check(ds, "ecmwf", default_cfg)
        assert np.isnan(float(result["blh"]))


# ---------------------------------------------------------------------------
# Model status helpers
# ---------------------------------------------------------------------------

class TestModelStatus:
    def test_default_not_available(self):
        s = ModelStatus("ecmwf")
        assert not s.available
        assert s.error is None

    def test_mark_available(self):
        s = ModelStatus("gfs")
        s.available = True
        s.fetched_at = datetime.now(tz=timezone.utc)
        assert s.available


# ---------------------------------------------------------------------------
# HTTP download (mocked)
# ---------------------------------------------------------------------------

class TestHttpDownload:
    def test_successful_download(self, tmp_path):
        dest = tmp_path / "test.grib2"
        mock_response = MagicMock()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.raise_for_status = MagicMock()
        mock_response.iter_content = MagicMock(return_value=[b"grib_data"])

        with patch("dee.ingestion.nwp_ingestion.requests.get", return_value=mock_response):
            _http_download("https://example.com/data.grib2", dest, timeout=10)

        assert dest.exists()
        assert dest.read_bytes() == b"grib_data"

    def test_retries_on_failure(self, tmp_path):
        dest = tmp_path / "retry.grib2"
        import requests as req_lib

        with patch("dee.ingestion.nwp_ingestion.requests.get",
                   side_effect=req_lib.ConnectionError("network error")):
            with patch("dee.ingestion.nwp_ingestion.time.sleep"):
                with pytest.raises(RuntimeError, match="Download failed after 3 attempts"):
                    _http_download("https://example.com/data.grib2", dest, timeout=10)


# ---------------------------------------------------------------------------
# Extract sites (mocked datasets)
# ---------------------------------------------------------------------------

class TestExtractSites:
    def _make_site_ds(self, model_name="ecmwf"):
        import xarray as xr

        lats = [46.5, 47.5]
        lons = [7.0, 9.0]
        times = pd.date_range("2025-04-01 06:00", periods=3, freq="6h", tz="UTC")

        return xr.Dataset(
            {
                "wind_speed_100m": xr.DataArray(
                    np.full((len(times), len(lats), len(lons)), 8.5),
                    dims=["valid_time", "latitude", "longitude"],
                ),
                "blh": xr.DataArray(
                    np.full((len(times), len(lats), len(lons)), 600.0),
                    dims=["valid_time", "latitude", "longitude"],
                ),
            },
            coords={
                "valid_time": times,
                "latitude": lats,
                "longitude": lons,
            },
            attrs={"model": model_name},
        )

    def test_returns_dataframe(self, default_cfg, run_dt):
        datasets = {"ecmwf": self._make_site_ds("ecmwf"), "gfs": None, "icon": None, "arome": None}
        df = extract_sites(datasets, default_cfg, run_dt)
        assert isinstance(df, pd.DataFrame)
        assert "site_id" in df.columns
        assert "model" in df.columns
        assert "value" in df.columns
        assert "coverage_flag" in df.columns

    def test_none_dataset_skipped(self, default_cfg, run_dt):
        datasets = {"ecmwf": None, "gfs": None, "icon": None, "arome": None}
        df = extract_sites(datasets, default_cfg, run_dt)
        assert len(df) == 0

    def test_sites_present_in_output(self, default_cfg, run_dt):
        datasets = {"ecmwf": self._make_site_ds(), "gfs": None, "icon": None, "arome": None}
        df = extract_sites(datasets, default_cfg, run_dt)
        site_ids = df["site_id"].unique().tolist()
        assert "WF_CH_001" in site_ids
        assert "WF_CH_002" in site_ids

    def test_coverage_flag_true_when_available(self, default_cfg, run_dt):
        datasets = {"ecmwf": self._make_site_ds(), "gfs": None, "icon": None, "arome": None}
        df = extract_sites(datasets, default_cfg, run_dt)
        assert df[df["model"] == "ecmwf"]["coverage_flag"].all()






