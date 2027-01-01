"""
scripts/fetch_openaq.py

Fetches current air quality data for Delhi NCR (Delhi, Noida, Ghaziabad, Gurugram, Faridabad)
from the OpenAQ API v3.

Saves:
  - Raw JSON: data/raw/openaq_raw.json
  - Cleaned CSV: data/raw/openaq_raw.csv (columns: location, city, parameter, value, unit, timestamp)

Includes sensor parameter mapping from location metadata and filters / warns on stale data (>30 days old).
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
BASE_URL = "https://api.openaq.org/v3"

# Delhi NCR Bounding Box: [min_lon, min_lat, max_lon, max_lat]
NCR_BBOX = "76.8,28.2,77.6,28.9"

# Rate-limit pacing & timeout budget (backend/main.py runs this script with timeout=120s)
# OpenAQ v3 free tier limit is 60 requests/minute.
MIN_REQUEST_INTERVAL_SEC = 1.05
MAX_RETRIES = 2
TIME_BUDGET_SECONDS = 105  # Leave 15s headroom inside backend's 120s subprocess timeout

OUTPUT_DIR = Path("data/raw")
JSON_OUT = OUTPUT_DIR / "openaq_raw.json"
CSV_OUT = OUTPUT_DIR / "openaq_raw.csv"


def _parse_wait_seconds(response, attempt: int) -> float:
    """Determine retry wait seconds from Retry-After or x-ratelimit-reset headers."""
    for header_name in ("Retry-After", "x-ratelimit-reset"):
        raw = response.headers.get(header_name)
        if raw is not None:
            try:
                val = float(str(raw).strip())
                if val > 0:
                    return val
            except ValueError:
                pass
    return float((attempt + 1) * 5)


def _pace_request(state: dict, deadline: float) -> bool:
    """
    Wait as needed (start-to-start) to stay within OpenAQ's 60 req/min limit.
    Returns False if waiting would exceed the internal time budget.
    """
    now = time.monotonic()
    wait_sec = MIN_REQUEST_INTERVAL_SEC - (now - state["last_req_ts"])
    if wait_sec > 0:
        if now + wait_sec >= deadline:
            return False
        time.sleep(wait_sec)
    state["last_req_ts"] = time.monotonic()
    return state["last_req_ts"] < deadline


def _is_location_stale(loc: dict, now_utc: datetime) -> bool:
    """
    Return True if /locations metadata explicitly reports datetimeLast > 30 days ago.
    Matches the existing 30-day staleness filter so dead stations do not burn API quota.
    Returns False when datetimeLast is missing or unparseable.
    """
    dl = loc.get("datetimeLast")
    ts_str = dl.get("utc") if isinstance(dl, dict) else dl
    if not ts_str:
        return False
    try:
        dt = datetime.fromisoformat(str(ts_str).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (now_utc - dt).days > 30
    except ValueError:
        return False


def get_headers():
    load_dotenv()
    api_key = os.getenv("OPENAQ_API_KEY")
    if api_key:
        api_key = api_key.strip()
    headers = {
        "Accept": "application/json",
        "User-Agent": "VayuDrishti/1.0"
    }
    if api_key:
        headers["X-API-Key"] = api_key
    return headers, api_key


def fetch_ncr_locations(session, headers, pace_state, deadline):
    """Fetch air monitoring stations in Delhi NCR."""
    url = f"{BASE_URL}/locations"
    params = {
        "bbox": NCR_BBOX,
        "limit": 100
    }
    print(f"Fetching stations in Delhi NCR from {url}...")
    for attempt in range(MAX_RETRIES + 1):
        if not _pace_request(pace_state, deadline):
            print("Error: Time budget reached before fetching locations.")
            return None
        try:
            response = session.get(url, headers=headers, params=params, timeout=25)
        except requests.exceptions.RequestException as e:
            print(f"Network error while connecting to OpenAQ: {e}")
            return None

        if response.status_code == 429:
            wait_sec = _parse_wait_seconds(response, attempt)
            remaining = deadline - time.monotonic()
            if attempt < MAX_RETRIES and wait_sec < remaining - 5:
                print(f"[HTTP 429] /locations rate-limited; waiting {wait_sec:.1f}s before retry ({attempt + 1}/{MAX_RETRIES})...")
                time.sleep(wait_sec)
                continue
            print(f"Error: OpenAQ /locations returned HTTP 429 (cannot wait {wait_sec:.1f}s within time budget).")
            return None

        if response.status_code == 401:
            print("\n[HTTP 401 Unauthorized]")
            print("OpenAQ v3 requires a free API key.")
            print("1. Sign up for free at: https://explore.openaq.org/register")
            print("2. Add OPENAQ_API_KEY=your_key in your .env file.")
            return None
        elif response.status_code != 200:
            print(f"Error: OpenAQ API returned HTTP {response.status_code}")
            print(f"Response: {response.text[:300]}")
            return None

        try:
            data = response.json()
            return data.get("results", [])
        except json.JSONDecodeError:
            print("Error: Failed to parse JSON response from OpenAQ.")
            return None
    return None


def fetch_latest_measurements(session, location_id, location_name, headers, pace_state, deadline):
    """
    Fetch latest measurements for a specific location with pacing and 429 backoff.
    Returns: (readings_list, error_reason_or_None)
    """
    url = f"{BASE_URL}/locations/{location_id}/latest"
    for attempt in range(MAX_RETRIES + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 3:
            return [], "time_budget_exceeded"
        if not _pace_request(pace_state, deadline):
            return [], "time_budget_exceeded"

        req_timeout = max(3.0, min(15.0, deadline - time.monotonic()))
        try:
            response = session.get(url, headers=headers, timeout=req_timeout)
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES and (deadline - time.monotonic()) > 6:
                print(f"  [Warning] Location {location_id} ({location_name}): network error ({e}); retrying ({attempt + 1}/{MAX_RETRIES})...")
                time.sleep(1.5)
                continue
            reason = f"network error: {e}"
            print(f"  [Error] Location {location_id} ({location_name}): {reason}")
            return [], reason

        if response.status_code == 200:
            try:
                return response.json().get("results", []), None
            except json.JSONDecodeError:
                reason = "invalid JSON response"
                print(f"  [Error] Location {location_id} ({location_name}): {reason}")
                return [], reason

        if response.status_code == 429:
            wait_sec = _parse_wait_seconds(response, attempt)
            remaining = deadline - time.monotonic()
            if attempt < MAX_RETRIES and wait_sec < remaining - 5:
                print(f"  [HTTP 429] Location {location_id} ({location_name}): backing off {wait_sec:.1f}s (retry {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(wait_sec)
                continue
            reason = f"HTTP 429 (reset/retry-after={wait_sec:.1f}s exceeded remaining budget or retries)"
            print(f"  [Error] Location {location_id} ({location_name}): {reason}")
            return [], reason

        reason = f"HTTP {response.status_code}"
        print(f"  [Error] Location {location_id} ({location_name}): {reason}")
        return [], reason

    return [], "retries exhausted"


def determine_city(loc_name, locality):
    """Extract city name from locality or location name."""
    if locality and locality.strip():
        return locality.strip()
    name_lower = (loc_name or "").lower()
    for city in ["delhi", "noida", "ghaziabad", "gurugram", "gurgaon", "faridabad"]:
        if city in name_lower:
            return city.capitalize() if city != "delhi" else "Delhi"
    return "Delhi NCR"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    headers, api_key = get_headers()

    if not api_key:
        print("[Info] OPENAQ_API_KEY not found in .env. Attempting request without key...")

    start_mono = time.monotonic()
    deadline = start_mono + TIME_BUDGET_SECONDS
    pace_state = {"last_req_ts": 0.0}
    session = requests.Session()

    locations = fetch_ncr_locations(session, headers, pace_state, deadline)
    if locations is None:
        sys.exit(1)

    if not locations:
        print("No monitoring locations returned for Delhi NCR bounding box.")
        sys.exit(0)

    all_raw_data = []
    cleaned_records = []
    now_utc = datetime.now(timezone.utc)

    # Pre-skip locations already known to be stale (>30 days) from /locations metadata
    # so we avoid wasting OpenAQ's 60 req/min quota on inactive stations.
    active_locations = []
    skipped_stale = 0
    for loc in locations:
        if _is_location_stale(loc, now_utc):
            skipped_stale += 1
        else:
            active_locations.append(loc)

    print(
        f"Found {len(locations)} monitoring stations in Delhi NCR "
        f"({len(active_locations)} active/unknown, {skipped_stale} skipped >30d stale). "
        f"Fetching latest readings (pacing={MIN_REQUEST_INTERVAL_SEC}s, budget={TIME_BUDGET_SECONDS}s)..."
    )

    attempted = 0
    succeeded = 0
    failed_stations = []
    rate_limited_count = 0
    stopped_for_budget = False

    # Process active locations
    for loc in active_locations:
        loc_id = loc.get("id")
        loc_name = loc.get("name", "Unknown")
        loc_city = determine_city(loc_name, loc.get("locality"))

        # Build sensor lookup map: sensorsId -> {parameter, units}
        sensor_map = {}
        for sensor in loc.get("sensors", []):
            s_id = sensor.get("id")
            p_obj = sensor.get("parameter") or {}
            param_name = p_obj.get("name") or sensor.get("name")
            unit = p_obj.get("units")
            sensor_map[s_id] = {
                "parameter": param_name,
                "unit": unit
            }

        attempted += 1
        readings, err = fetch_latest_measurements(session, loc_id, loc_name, headers, pace_state, deadline)
        if err is not None:
            if err == "time_budget_exceeded":
                stopped_for_budget = True
                failed_stations.append((loc_id, loc_name, err))
                remaining_unattempted = len(active_locations) - attempted
                print(
                    f"[Time Budget] Reached {TIME_BUDGET_SECONDS}s limit at location {loc_id} ({loc_name}); "
                    f"stopping cleanly with {remaining_unattempted} station(s) unchecked."
                )
                break
            failed_stations.append((loc_id, loc_name, err))
            if "HTTP 429" in err:
                rate_limited_count += 1
            continue

        succeeded += 1
        if not readings:
            continue

        all_raw_data.append({
            "location_id": loc_id,
            "location_name": loc_name,
            "locality": loc_city,
            "sensors": loc.get("sensors", []),
            "data": readings
        })

        for r in readings:
            s_id = r.get("sensorsId")
            s_info = sensor_map.get(s_id, {})
            
            # Timestamp parsing
            dt_obj = r.get("datetime") or {}
            timestamp_str = dt_obj.get("utc") if isinstance(dt_obj, dict) else dt_obj

            cleaned_records.append({
                "location": loc_name,
                "city": loc_city,
                "parameter": s_info.get("parameter"),
                "value": r.get("value"),
                "unit": s_info.get("unit"),
                "timestamp": timestamp_str
            })

    elapsed = time.monotonic() - start_mono
    print(
        f"\n[Collection Summary] elapsed={elapsed:.1f}s | total_locations={len(locations)} | "
        f"skipped_stale={skipped_stale} | active={len(active_locations)} | "
        f"attempted={attempted} | succeeded={succeeded} | failed={len(failed_stations)} "
        f"(429s={rate_limited_count}) | stopped_for_budget={stopped_for_budget}"
    )
    if failed_stations or stopped_for_budget:
        print(
            f"[PARTIAL COLLECTION] {len(failed_stations)} station request(s) failed "
            f"(budget_stop={stopped_for_budget}, unattempted={len(active_locations) - attempted}). "
            f"Data below reflects only the {succeeded} succeeded location(s)."
        )

    if not cleaned_records:
        print(
            "[Error] Collection returned zero valid records — "
            f"existing {JSON_OUT}, {CSV_OUT}, and openaq_live_history.csv preserved."
        )
        sys.exit(1)

    # Build DataFrame
    df = pd.DataFrame(cleaned_records, columns=["location", "city", "parameter", "value", "unit", "timestamp"])

    # Calculate staleness
    df["dt_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    stale_mask = (now_utc - df["dt_parsed"]).dt.days > 30
    stale_count = stale_mask.sum()
    active_count = len(df) - stale_count

    print(f"\nTotal records fetched: {len(df)}")
    print(f"Active records (<= 30 days old): {active_count}")
    print(f"Stale records (> 30 days old): {stale_count}")

    if stale_count > 0:
        print(f"\n[Warning] {stale_count} records are from inactive/stale monitoring stations (>30 days old).")

    # We will keep active records in CSV and sort by most recent timestamp
    df_clean = df[~stale_mask].drop(columns=["dt_parsed"]).reset_index(drop=True)
    
    if len(df_clean) < 10:
        print(
            f"\n[Warning] Fetch returned too few valid rows ({len(df_clean)}) — "
            f"aborting to protect existing {JSON_OUT}, {CSV_OUT}, and openaq_live_history.csv."
        )
        sys.exit(1)

    # Save raw JSON only after confirming sufficient valid records were collected
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(all_raw_data, f, indent=2)
    print(f"Raw response saved -> {JSON_OUT}")
        
    # Save CSV
    df_clean.to_csv(CSV_OUT, index=False)
    print(f"Active cleaned data saved ({len(df_clean)} rows) -> {CSV_OUT}")

    # Accumulate into rolling live history log (openaq_live_history.csv)
    LIVE_HISTORY_OUT = OUTPUT_DIR / "openaq_live_history.csv"
    append_to_live_history(df_clean, LIVE_HISTORY_OUT)

    print("\nFirst 10 rows of cleaned data:")
    print(df_clean.head(10).to_string(index=False))


def append_to_live_history(df_clean, live_history_path):
    """
    Appends active station PM2.5 readings to the accumulating live history log.
    Enforces deduplication on (station_name, timestamp) and caps data at 35 days.
    """
    if df_clean.empty or "parameter" not in df_clean.columns:
        return
    
    pm25_mask = df_clean["parameter"].astype(str).str.lower().isin(["pm25", "pm2.5", "pm2_5"])
    pm_df = df_clean[pm25_mask & df_clean["value"].notna()].copy()
    if pm_df.empty:
        return

    new_rows = pd.DataFrame({
        "station_name": pm_df["location"].astype(str).str.strip(),
        "timestamp": pm_df["timestamp"].astype(str).str.strip(),
        "pm25_value": pm_df["value"].astype(float).round(2)
    })
    new_rows = new_rows[(new_rows["timestamp"] != "") & (new_rows["pm25_value"] >= 0)]
    if new_rows.empty:
        return

    now_utc = datetime.now(timezone.utc)
    cutoff_time = now_utc - pd.Timedelta(days=35)

    if live_history_path.exists():
        try:
            existing_df = pd.read_csv(live_history_path)
            if not all(col in existing_df.columns for col in ["station_name", "timestamp", "pm25_value"]):
                existing_df = pd.DataFrame(columns=["station_name", "timestamp", "pm25_value"])
        except Exception:
            existing_df = pd.DataFrame(columns=["station_name", "timestamp", "pm25_value"])
    else:
        existing_df = pd.DataFrame(columns=["station_name", "timestamp", "pm25_value"])

    combined = pd.concat([existing_df, new_rows], ignore_index=True)
    combined["station_name"] = combined["station_name"].astype(str).str.strip()
    combined["timestamp"] = combined["timestamp"].astype(str).str.strip()
    combined = combined.drop_duplicates(subset=["station_name", "timestamp"], keep="last")

    # Safety Cap: keep only last 35 days
    combined["dt_temp"] = pd.to_datetime(combined["timestamp"], errors="coerce", utc=True)
    valid_mask = combined["dt_temp"].notna() & (combined["dt_temp"] >= cutoff_time)
    combined_capped = combined[valid_mask].sort_values("dt_temp").drop(columns=["dt_temp"]).reset_index(drop=True)

    temp_path = live_history_path.with_suffix(".tmp")
    combined_capped.to_csv(temp_path, index=False)
    temp_path.replace(live_history_path)
    print(f"Accumulated live history updated -> {live_history_path} ({len(combined_capped)} total rows, +{len(new_rows)} new/checked)")


if __name__ == "__main__":
    main()

