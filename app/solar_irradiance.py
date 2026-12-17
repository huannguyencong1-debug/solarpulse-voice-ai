"""Live geocoding & 12-month historical solar irradiance lookup via Open-Meteo (zero-key, strict timeout)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import math
import os
import time
from typing import Any

import httpx

from app.sentry_tracing import trace_subspan

MONTH_LABELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

# Fast in-process TTL cache so mid-call recalculations (e.g. after barge-in) take 0 ms
_IRRADIANCE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 3600.0

# Well-known fast fallback coordinates if geocoder is offline or disabled in tests
_KNOWN_COORDS: dict[str, tuple[float, float, str]] = {
    "san jose": (37.3382, -121.8863, "San Jose, California, US"),
    "san francisco": (37.7749, -122.4194, "San Francisco, California, US"),
    "los angeles": (34.0522, -118.2437, "Los Angeles, California, US"),
    "california": (36.7783, -119.4179, "California, US"),
    "austin": (30.2672, -97.7431, "Austin, Texas, US"),
    "dallas": (32.7767, -96.7970, "Dallas, Texas, US"),
    "houston": (29.7604, -95.3698, "Houston, Texas, US"),
    "texas": (31.0000, -100.0000, "Texas, US"),
    "phoenix": (33.4484, -112.0740, "Phoenix, Arizona, US"),
    "arizona": (34.0489, -111.0937, "Arizona, US"),
    "miami": (25.7617, -80.1918, "Miami, Florida, US"),
    "florida": (27.6648, -81.5158, "Florida, US"),
    "new york": (40.7128, -74.0060, "New York, NY, US"),
    "ho chi minh": (10.8231, 106.6297, "Ho Chi Minh City, Vietnam"),
    "saigon": (10.8231, 106.6297, "Ho Chi Minh City, Vietnam"),
    "hanoi": (21.0278, 105.8342, "Hanoi, Vietnam"),
    "da nang": (16.0544, 108.2022, "Da Nang, Vietnam"),
}


def synthesize_monthly_psh(annual_avg_psh: float, latitude: float) -> list[dict[str, Any]]:
    """Builds a physically realistic 12-month Peak Sun Hours profile scaled to annual_avg_psh."""
    # Higher latitudes have stronger summer/winter swing; tropics have flatter irradiance
    amp = min(0.42, max(0.08, abs(latitude) / 95.0))
    # Peak in June (month index 5) for Northern Hemisphere, December (index 11) for Southern
    peak_idx = 5.2 if latitude >= 0 else 11.2
    raw = [
        max(1.2, 1.0 + amp * math.cos(2.0 * math.pi * (i - peak_idx) / 12.0))
        for i in range(12)
    ]
    mean_raw = sum(raw) / 12.0
    scale = annual_avg_psh / mean_raw if mean_raw > 0 else 1.0
    return [
        {"month": MONTH_LABELS[i], "psh": round(raw[i] * scale, 2)}
        for i in range(12)
    ]


def optimal_tilt_from_latitude(latitude: float) -> dict[str, Any]:
    tilt = round(min(max(abs(latitude) * 0.87, 10.0), 40.0), 1)
    azimuth = "180° (True South)" if latitude >= 0 else "0° (True North)"
    return {"optimal_tilt_deg": tilt, "optimal_azimuth": azimuth}


def _fallback_coords(location: str) -> tuple[float, float, str]:
    low = (location or "").lower()
    for key, val in _KNOWN_COORDS.items():
        if key in low:
            return val
    return (37.0902, -95.7129, location.strip() or "United States")


def build_offline_irradiance(location: str, default_psh: float) -> dict[str, Any]:
    lat, lon, resolved_name = _fallback_coords(location)
    orient = optimal_tilt_from_latitude(lat)
    return {
        "source": "regional_model_fallback",
        "resolved_name": resolved_name,
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "annual_avg_psh": round(default_psh, 2),
        "monthly_psh_12": synthesize_monthly_psh(default_psh, lat),
        "fetch_ms": 0.0,
        **orient,
    }


async def _geocode_location(client: httpx.AsyncClient, location: str) -> tuple[float, float, str] | None:
    """Attempts fast geocoding via Open-Meteo first, then OpenStreetMap Nominatim for street addresses."""
    q = (location or "").strip()
    if not q:
        return None

    # Open-Meteo Geocoding API excels at city/region queries (~120 ms, zero key)
    city_guess = q.split(",")[0].strip() if "," in q else q
    has_street_num = any(ch.isdigit() for ch in city_guess.split(" ")[0])

    if not has_street_num:
        try:
            r = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city_guess, "count": 5, "language": "en", "format": "json"},
                timeout=1.4,
            )
            if r.status_code == 200:
                results = (r.json() or {}).get("results") or []
                if results:
                    q_low = q.lower()
                    best = results[0]
                    for item in results:
                        hay = f"{item.get('name', '')} {item.get('admin1', '')} {item.get('country', '')}".lower()
                        if any(tok in hay for tok in q_low.replace(",", " ").split() if len(tok) >= 2 and tok != city_guess.lower()):
                            best = item
                            break
                    label_parts = [best.get("name"), best.get("admin1"), best.get("country_code")]
                    label = ", ".join(p for p in label_parts if p)
                    return float(best["latitude"]), float(best["longitude"]), label
        except Exception:
            pass

    # Nominatim handles full street addresses ("375 Beale Street, San Francisco, CA")
    try:
        r = await client.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q, "format": "json", "limit": 1},
            headers={"User-Agent": "SolarPulseAI-TwilioHackathon/2.0 (engineering-demo)"},
            timeout=1.6,
        )
        if r.status_code == 200:
            items = r.json() or []
            if items:
                it = items[0]
                disp = str(it.get("display_name") or q)
                short_disp = ", ".join(p.strip() for p in disp.split(",")[:3])
                return float(it["lat"]), float(it["lon"]), short_disp
    except Exception:
        pass

    return None


async def fetch_live_solar_irradiance(location: str, default_psh: float) -> dict[str, Any]:
    """Fetches real 12-month historical solar irradiance (kWh/m2/day) for any address or city.

    Strict latency budget with instant known-city coordinate fast-path and TTL cache so
    live voice turns stay snappy (<500 ms on Cloud Run, 0.1 ms cached).
    """
    cache_key = (location or "").strip().lower()
    now = time.monotonic()
    cached = _IRRADIANCE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return {**cached[1], "cached": True, "fetch_ms": 0.1}

    # Also match normalized metro alias key in cache (e.g. "san jose, ca" -> "san jose")
    for k in _KNOWN_COORDS:
        if k in cache_key and not any(ch.isdigit() for ch in cache_key.split(" ")[0]):
            c_metro = _IRRADIANCE_CACHE.get(k)
            if c_metro and (now - c_metro[0]) < _CACHE_TTL_SECONDS:
                return {**c_metro[1], "cached": True, "fetch_ms": 0.1}

    if os.getenv("SOLARPULSE_OFFLINE_SOLAR", "0") == "1" or not cache_key:
        return build_offline_irradiance(location, default_psh)

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(follow_redirects=True) as client:
            # Fast-path known metros without street numbers (saves 300-1500 ms geocoder roundtrip)
            has_street_num = any(ch.isdigit() for ch in cache_key.split(" ")[0])
            skip_fast_path = os.getenv("SOLARPULSE_DISABLE_METRO_FASTPATH", "0") == "1"
            geo = None
            if not has_street_num and not skip_fast_path:
                for k, v in _KNOWN_COORDS.items():
                    if k in cache_key:
                        geo = v
                        break
            if geo is None:
                with trace_subspan("http.client", "geocode_address", {"solarpulse.query": location[:120]}) as g_sp:
                    geo = await _geocode_location(client, location)
                    g_sp.set_attribute("solarpulse.geocode_hit", geo is not None)
            if geo is None:
                lat, lon, resolved_name = _fallback_coords(location)
            else:
                lat, lon, resolved_name = geo

            # Query the most recent completed full calendar year of satellite/reanalysis irradiance
            target_year = min(datetime.now(timezone.utc).year - 1, 2025)
            with trace_subspan(
                "http.client",
                "open_meteo.satellite_archive",
                {"solarpulse.lat": round(lat, 4), "solarpulse.lon": round(lon, 4), "solarpulse.year": target_year},
            ) as om_sp:
                resp = await client.get(
                    "https://archive-api.open-meteo.com/v1/archive",
                    params={
                        "latitude": round(lat, 4),
                        "longitude": round(lon, 4),
                        "start_date": f"{target_year}-01-01",
                        "end_date": f"{target_year}-12-31",
                        "daily": "shortwave_radiation_sum",
                        "timezone": "UTC",
                    },
                    timeout=httpx.Timeout(2.2, connect=1.0),
                )
                om_sp.set_attribute("http.response.status_code", resp.status_code)
            if resp.status_code == 200:
                daily = (resp.json() or {}).get("daily") or {}
                dates = daily.get("time") or []
                rad_mj = daily.get("shortwave_radiation_sum") or []
                buckets: list[list[float]] = [[] for _ in range(12)]
                for d_str, mj in zip(dates, rad_mj):
                    if mj is None or len(d_str) < 7:
                        continue
                    m_idx = int(d_str[5:7]) - 1
                    if 0 <= m_idx < 12:
                        # 1 kWh/m2 = 3.6 MJ/m2; tilted fixed-rack plane-of-array boost ~+8%
                        buckets[m_idx].append((float(mj) / 3.6) * 1.08)

                if all(len(b) >= 15 for b in buckets):
                    monthly = [
                        {"month": MONTH_LABELS[i], "psh": round(sum(buckets[i]) / len(buckets[i]), 2)}
                        for i in range(12)
                    ]
                    annual_psh = round(
                        sum(m["psh"] * d for m, d in zip(monthly, DAYS_IN_MONTH)) / 365.0,
                        2,
                    )
                    if 2.2 <= annual_psh <= 7.8:
                        orient = optimal_tilt_from_latitude(lat)
                        result = {
                            "source": "live_open_meteo_satellite",
                            "data_year": target_year,
                            "resolved_name": resolved_name,
                            "latitude": round(lat, 4),
                            "longitude": round(lon, 4),
                            "annual_avg_psh": annual_psh,
                            "monthly_psh_12": monthly,
                            "fetch_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "cached": False,
                            **orient,
                        }
                        _IRRADIANCE_CACHE[cache_key] = (now, result)
                        for k in _KNOWN_COORDS:
                            if k in cache_key and not has_street_num:
                                _IRRADIANCE_CACHE[k] = (now, result)
                        return result
    except (httpx.HTTPError, asyncio.TimeoutError, ValueError, KeyError):
        pass

    fallback = build_offline_irradiance(location, default_psh)
    fallback["fetch_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return fallback


async def warm_irradiance_cache() -> None:
    """Pre-fetches live Open-Meteo satellite irradiance for key demo hubs in the background."""
    if os.getenv("SOLARPULSE_OFFLINE_SOLAR", "0") == "1":
        return
    hubs = [
        ("san jose", 5.4),
        ("san francisco", 5.2),
        ("austin", 5.2),
        ("phoenix", 6.1),
        ("new york", 4.2),
        ("ho chi minh", 4.6),
    ]
    await asyncio.gather(
        *(fetch_live_solar_irradiance(loc, psh) for loc, psh in hubs),
        return_exceptions=True,
    )
