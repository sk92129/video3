#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""
Retrieve Miami, FL weather history (2020-2025) from NOAA public/free sources.

Sources:
  - NOAA NCEI Access Data Service:
    https://www.ncei.noaa.gov/access/services/data/v1
    (global-hourly station observations for temperature, dewpoint, wind, precipitation)
  - NOAA/NHC HURDAT2 archive: https://www.nhc.noaa.gov/data/hurdat/
    (storm-track points used to estimate hurricane proximity)

Outputs:
  - miami_weather_2020_2025_noaa_daily.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib
import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

requests = importlib.import_module("requests")

NCEI_DATA_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
HURDAT_DIR_URL = "https://www.nhc.noaa.gov/data/hurdat/"

MIAMI_LAT = 25.7617
MIAMI_LON = -80.1918
MIAMI_GLOBAL_HOURLY_STATION = "72202012839"  # KMIA (Miami International Airport)
START_DATE = dt.date(2020, 1, 1)
END_DATE = dt.date(2025, 12, 31)
OUTPUT_CSV = "miami_weather_2020_2025_noaa_daily.csv"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def parse_lat_lon(token: str) -> float:
    # Examples: 25.0N, 080.5W
    token = token.strip().upper()
    direction = token[-1]
    value = float(token[:-1])
    if direction in ("S", "W"):
        value *= -1
    return value


def parse_signed_tenths(value: str) -> Optional[float]:
    # NOAA strings like +0233,1 or +9999,9
    if not value:
        return None
    first = value.split(",")[0].strip()
    if first in {"+9999", "-9999", "9999"}:
        return None
    try:
        return int(first) / 10.0
    except ValueError:
        return None


def parse_wind(wnd: str) -> Tuple[Optional[float], Optional[float]]:
    # WND format: DDD,dir_qc,type,SSSS,speed_qc
    if not wnd:
        return (None, None)
    parts = [p.strip() for p in wnd.split(",")]
    if len(parts) < 4:
        return (None, None)
    try:
        direction = None if parts[0] == "999" else float(parts[0])
        speed = None if parts[3] == "9999" else float(parts[3]) / 10.0  # m/s
    except ValueError:
        return (None, None)
    return (direction, speed)


def parse_precip_aa1(aa1: str) -> Optional[float]:
    # AA1 format: period_hours,depth_tenths_mm,cond,qc
    if not aa1:
        return None
    parts = [p.strip() for p in aa1.split(",")]
    if len(parts) < 2:
        return None
    depth = parts[1]
    if depth == "9999":
        return None
    try:
        return float(depth) / 10.0
    except ValueError:
        return None


def humidity_from_temp_dew_c(temp_c: Optional[float], dew_c: Optional[float]) -> Optional[float]:
    if temp_c is None or dew_c is None:
        return None
    # Magnus approximation.
    a = 17.625
    b = 243.04
    gamma_t = (a * temp_c) / (b + temp_c)
    gamma_d = (a * dew_c) / (b + dew_c)
    rh = 100.0 * math.exp(gamma_d - gamma_t)
    return max(0.0, min(100.0, rh))


def year_ranges(start_date: dt.date, end_date: dt.date) -> List[Tuple[dt.date, dt.date]]:
    ranges: List[Tuple[dt.date, dt.date]] = []
    for y in range(start_date.year, end_date.year + 1):
        ys = dt.date(y, 1, 1)
        ye = dt.date(y, 12, 31)
        ranges.append((max(ys, start_date), min(ye, end_date)))
    return ranges


def fetch_global_hourly_rows(
    session: requests.Session, station_id: str, start_date: dt.date, end_date: dt.date
) -> List[dict]:
    params = {
        "dataset": "global-hourly",
        "stations": station_id,
        "startDate": start_date.isoformat(),
        "endDate": end_date.isoformat(),
        "dataTypes": "TMP,DEW,WND,AA1",
        "format": "json",
        "units": "metric",
    }
    resp = session.get(NCEI_DATA_URL, params=params, timeout=120)
    resp.raise_for_status()
    return resp.json()


def aggregate_daily_weather(global_hourly_rows: List[dict]) -> Dict[dt.date, dict]:
    daily: Dict[dt.date, dict] = defaultdict(
        lambda: {
            "temp_sum_c": 0.0,
            "temp_count": 0,
            "humidity_sum": 0.0,
            "humidity_count": 0,
            "wind_speed_sum_mps": 0.0,
            "wind_speed_count": 0,
            "wind_u_sum": 0.0,
            "wind_v_sum": 0.0,
            "wind_dir_count": 0,
            "precip_sum_mm": 0.0,
            "rain_obs_count": 0,
            "obs_count": 0,
        }
    )

    for row in global_hourly_rows:
        ts = row.get("DATE")
        if not ts:
            continue
        try:
            obs_dt = dt.datetime.fromisoformat(ts)
        except ValueError:
            continue
        d = obs_dt.date()
        agg = daily[d]
        agg["obs_count"] += 1

        temp_val = parse_signed_tenths(row.get("TMP", ""))
        if temp_val is not None:
            agg["temp_sum_c"] += temp_val
            agg["temp_count"] += 1

        dew_val = parse_signed_tenths(row.get("DEW", ""))
        rh_val = humidity_from_temp_dew_c(temp_val, dew_val)
        if rh_val is not None:
            agg["humidity_sum"] += rh_val
            agg["humidity_count"] += 1

        wind_dir_val, wind_speed_val = parse_wind(row.get("WND", ""))
        if wind_speed_val is not None:
            agg["wind_speed_sum_mps"] += wind_speed_val
            agg["wind_speed_count"] += 1
        if wind_dir_val is not None:
            rad = math.radians(float(wind_dir_val))
            agg["wind_u_sum"] += math.cos(rad)
            agg["wind_v_sum"] += math.sin(rad)
            agg["wind_dir_count"] += 1

        precip_val = parse_precip_aa1(row.get("AA1", ""))
        if precip_val is not None and precip_val > 0:
            agg["precip_sum_mm"] += precip_val
            agg["rain_obs_count"] += 1

    return daily


def fetch_hurdat_text(session: requests.Session) -> str:
    # Find latest Atlantic HURDAT2 text file in directory listing.
    listing = session.get(HURDAT_DIR_URL, timeout=30)
    listing.raise_for_status()
    hrefs = re.findall(
        r'href="(hurdat2-1851-\d{4}-\d+\.txt)"',
        listing.text,
        flags=re.IGNORECASE,
    )
    if not hrefs:
        raise RuntimeError("Could not find HURDAT2 file in NOAA directory listing.")

    def key_fn(name: str) -> Tuple[int, int]:
        # hurdat2-1851-2024-050125.txt -> year 2024, stamp 050125
        m = re.search(r"hurdat2-\d{4}-(\d{4})-(\d+)\.txt", name, flags=re.IGNORECASE)
        if not m:
            return (0, 0)
        return (int(m.group(1)), int(m.group(2)))

    latest = sorted(hrefs, key=key_fn)[-1]
    txt_url = f"{HURDAT_DIR_URL}{latest}"
    txt_resp = session.get(txt_url, timeout=60)
    txt_resp.raise_for_status()
    return txt_resp.text


def parse_hurdat_points_by_date(hurdat_text: str) -> Dict[dt.date, List[Tuple[float, float, str]]]:
    points_by_date: Dict[dt.date, List[Tuple[float, float, str]]] = defaultdict(list)
    for raw_line in hurdat_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        if re.match(r"^[A-Z]{2}\d{6}$", parts[0]):
            # Storm header row, skip.
            continue
        # Track row format includes date, time, status, lat, lon...
        date_token = parts[0]
        status = parts[3] if len(parts) > 3 else ""
        lat_token = parts[4] if len(parts) > 4 else ""
        lon_token = parts[5] if len(parts) > 5 else ""
        if not re.match(r"^\d{8}$", date_token):
            continue
        if not lat_token or not lon_token:
            continue
        try:
            d = dt.datetime.strptime(date_token, "%Y%m%d").date()
            lat = parse_lat_lon(lat_token)
            lon = parse_lat_lon(lon_token)
        except Exception:
            continue
        points_by_date[d].append((lat, lon, status))
    return points_by_date


def nearest_hurricane_km(
    d: dt.date, points_by_date: Dict[dt.date, List[Tuple[float, float, str]]]
) -> Optional[float]:
    points = points_by_date.get(d, [])
    hurricane_points = [(lat, lon) for (lat, lon, status) in points if status == "HU"]
    if not hurricane_points:
        return None
    return min(haversine_km(MIAMI_LAT, MIAMI_LON, lat, lon) for lat, lon in hurricane_points)


def main() -> None:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "miami-noaa-weather-history-script",
            "Accept": "application/json, text/plain, */*",
        }
    )

    all_rows: List[dict] = []
    print(f"Fetching NOAA global-hourly rows for station {MIAMI_GLOBAL_HOURLY_STATION}...")
    for ys, ye in year_ranges(START_DATE, END_DATE):
        print(f"  {ys} -> {ye}")
        chunk = fetch_global_hourly_rows(session, MIAMI_GLOBAL_HOURLY_STATION, ys, ye)
        print(f"    fetched rows: {len(chunk)}")
        all_rows.extend(chunk)

    print(f"Total raw hourly observations fetched: {len(all_rows)}")
    daily = aggregate_daily_weather(all_rows)

    print("Fetching NOAA/NHC HURDAT2 for hurricane proximity...")
    hurdat_text = fetch_hurdat_text(session)
    points_by_date = parse_hurdat_points_by_date(hurdat_text)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "date",
                "avg_temperature_c",
                "avg_relative_humidity_pct",
                "avg_wind_direction_deg",
                "avg_wind_speed_mps",
                "avg_wind_speed_mph",
                "rain_likelihood_pct",
                "rain_level_mm",
                "hurricane_watch_proxy",
                "distance_from_hurricane_km",
                "noaa_station_id_global_hourly",
                "notes",
            ]
        )

        day = START_DATE
        rows_written = 0
        while day <= END_DATE:
            agg = daily.get(day)
            if agg is None or agg["obs_count"] == 0:
                writer.writerow(
                    [
                        day.isoformat(),
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        MIAMI_GLOBAL_HOURLY_STATION,
                        "No NOAA observation data returned for this day.",
                    ]
                )
                day += dt.timedelta(days=1)
                rows_written += 1
                continue

            avg_temp_c = agg["temp_sum_c"] / agg["temp_count"] if agg["temp_count"] else None
            avg_humidity = agg["humidity_sum"] / agg["humidity_count"] if agg["humidity_count"] else None
            avg_wind_mps = (
                agg["wind_speed_sum_mps"] / agg["wind_speed_count"] if agg["wind_speed_count"] else None
            )
            avg_wind_mph = avg_wind_mps * 2.236936 if avg_wind_mps is not None else None
            avg_wind_deg = None
            if agg["wind_dir_count"]:
                angle = math.degrees(math.atan2(agg["wind_v_sum"], agg["wind_u_sum"]))
                avg_wind_deg = (angle + 360.0) % 360.0

            rain_likelihood_pct = (agg["rain_obs_count"] / agg["obs_count"]) * 100.0
            rain_level_mm = agg["precip_sum_mm"]

            dist_hu = nearest_hurricane_km(day, points_by_date)
            # Proxy only: not an official NOAA "watch" product.
            hurricane_watch_proxy = (
                "YES" if (dist_hu is not None and dist_hu <= 500.0) else "NO"
            )

            writer.writerow(
                [
                    day.isoformat(),
                    f"{avg_temp_c:.2f}" if avg_temp_c is not None else "",
                    f"{avg_humidity:.2f}" if avg_humidity is not None else "",
                    f"{avg_wind_deg:.2f}" if avg_wind_deg is not None else "",
                    f"{avg_wind_mps:.2f}" if avg_wind_mps is not None else "",
                    f"{avg_wind_mph:.2f}" if avg_wind_mph is not None else "",
                    f"{rain_likelihood_pct:.2f}",
                    f"{rain_level_mm:.2f}",
                    hurricane_watch_proxy,
                    f"{dist_hu:.2f}" if dist_hu is not None else "",
                    MIAMI_GLOBAL_HOURLY_STATION,
                    "Rain likelihood is a historical proxy based on observed rainy hours.",
                ]
            )
            rows_written += 1
            day += dt.timedelta(days=1)

    print(f"Wrote {rows_written} daily rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
