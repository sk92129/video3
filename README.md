## Miami Weather History (2020-2025) - NOAA

This project includes `weather_history.py`, which fetches Miami, Florida daily weather history for `2020-01-01` through `2025-12-31` using public/free NOAA sources.

### Data Sources

- **NOAA NCEI Access Data Service** (`global-hourly`):
  - Endpoint: `https://www.ncei.noaa.gov/access/services/data/v1`
  - Station used: `72202012839` (KMIA / Miami International Airport)
  - Raw fields used: temperature (`TMP`), dew point (`DEW`), wind (`WND`), precipitation (`AA1`)
- **NOAA/NHC HURDAT2 archive**:
  - Endpoint directory: `https://www.nhc.noaa.gov/data/hurdat/`
  - Used to estimate hurricane proximity to Miami by day

### What the Script Produces

Output file:

- `miami_weather_2020_2025_noaa_daily.csv`

Columns:

- `date`
- `avg_temperature_c`
- `avg_relative_humidity_pct`
- `avg_wind_direction_deg`
- `avg_wind_speed_mps`
- `avg_wind_speed_mph`
- `rain_likelihood_pct`
- `rain_level_mm`
- `hurricane_watch_proxy`
- `distance_from_hurricane_km`
- `noaa_station_id_global_hourly`
- `notes`

### Metric Notes

- **Humidity** is derived from temperature and dew point (Magnus approximation).
- **Rain likelihood %** is a historical proxy based on the fraction of observed reports with measurable rain.
- **Rain level** is the sum of hourly precipitation values for that day.
- **Hurricane watch proxy** is not an official NOAA watch product. It is marked `YES` when an Atlantic hurricane (`HU` in HURDAT2) has a same-day center point within 500 km of Miami.
- **Distance from hurricane** is the nearest same-day hurricane center distance (km), computed via haversine distance.

### Run

```bash
python3 weather_history.py
```

### Caveats

- NOAA station data availability can vary by date; some rows can be blank when source observations are missing.
- Late-year dates may be incomplete depending on publication timing in NOAA datasets.
