"""Step 1: download and clean Chicago crime records.

    python -m safecity.data                  # downloads 2022-present (~1.08M rows, ~10 min)
    python -m safecity.data --from-csv PATH  # clean an existing download instead

Source: City of Chicago "Crimes - 2001 to Present" (Socrata dataset ijzp-q8t2).
The original `data_pull.py` used `$limit=600000`, which silently truncated the
download; here we page through all rows.
"""
import argparse
import time

import pandas as pd
import requests

from safecity.config import (CATEGORY, DATA, DEFAULT_LOCATION_WEIGHT, LAT_MAX, LAT_MIN,
                             LOCATION_WEIGHT, LON_MAX, LON_MIN, NIGHT_HOURS, SEVERITY)

URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
COLUMNS = ["id", "case_number", "date", "block", "iucr", "primary_type", "description",
           "location_description", "arrest", "domestic", "beat", "district", "ward",
           "community_area", "fbi_code", "year", "latitude", "longitude"]


def fetch(since_year: int = 2022, page: int = 200_000) -> pd.DataFrame:
    """Page through the Socrata API ($offset/$limit with a stable $order)."""
    frames, offset = [], 0
    session = requests.Session()
    while True:
        params = {"$select": ",".join(COLUMNS), "$where": f"year>={since_year}",
                  "$order": "id", "$limit": page, "$offset": offset}
        for attempt in range(5):
            try:
                r = session.get(URL, params=params, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                wait = 2 ** attempt
                print(f"  page at offset {offset} failed ({e}); retrying in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError("Chicago data portal unavailable")
        from io import StringIO
        chunk = pd.read_csv(StringIO(r.text))
        frames.append(chunk)
        print(f"  fetched {offset + len(chunk):,} rows", flush=True)
        if len(chunk) < page:
            break
        offset += page
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep geolocated records inside Chicago; add time and taxonomy columns."""
    df = df.drop_duplicates("id")
    df = df.dropna(subset=["latitude", "longitude"])
    df = df[df.latitude.between(LAT_MIN, LAT_MAX) & df.longitude.between(LON_MIN, LON_MAX)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["category"] = df["primary_type"].map(CATEGORY).fillna("other")
    df["severity"] = df["category"].map(SEVERITY)
    df["location_weight"] = (df["location_description"].map(LOCATION_WEIGHT)
                             .fillna(DEFAULT_LOCATION_WEIGHT))
    df["is_night"] = df["hour"].isin(NIGHT_HOURS).astype(int)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", help="existing raw/cleaned CSV to (re)clean")
    ap.add_argument("--since", type=int, default=2022)
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    raw = pd.read_csv(a.from_csv, usecols=lambda c: c in COLUMNS) if a.from_csv else fetch(a.since)
    df = clean(raw)
    df.to_parquet(DATA / "crimes_clean.parquet", index=False)
    print(f"{len(df):,} clean records "
          f"({df.date.min():%Y-%m-%d} .. {df.date.max():%Y-%m-%d}) -> {DATA / 'crimes_clean.parquet'}")
