"""Rebuild data_center_counties.csv from raw-target-data/all_projects.csv.

Steps (reconstructed from the old CS493 pipeline):
  1. keep projects whose status is operational, expansion or canceled
  2. drop rows whose county is unknown / not a county (Unknown, Multiple, Gulf of Mexico)
  3. split multi-county rows ("A/B", "A, B", "A; B", "A and B") into one row per county
  4. state name -> USPS abbreviation
  5. county name -> GEOID using the Census Gazetteer (matched on state + county name)

Name matching, in order:
  a. OVERRIDES below (counties that no longer exist in the Gazetteer)
  b. exact county name, case-insensitive ("Madison County", "Baltimore City")
  c. name without its County/Parish/Borough/... suffix, if that is unique in the
     state ("Douglas" -> Douglas County). Ambiguous names are reported, not guessed.
Rows that still don't match keep a blank GEOID and are listed on stdout.

Usage: python build_data_center_counties.py [--output PATH]
Default output is processed-target-data/data_center_counties.csv (overwritten).
The script does not read any previous version of that file.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ALL_PROJECTS = ROOT / "raw-target-data" / "all_projects.csv"
GAZETTEER = ROOT / "misc-raw-feature-data" / "2023_Gaz_counties_national.txt"
OUTPUT = ROOT / "processed-target-data" / "data_center_counties.csv"

KEEP_STATUSES = ["operational", "expansion", "canceled"]
NOT_A_COUNTY = {"unknown", "multiple", "gulf of mexico", ""}

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

# (state, county) -> GEOID for counties missing from the current Gazetteer.
# These are the codes used in the original file; they will not join to current
# census data (Connecticut now reports planning regions, 09110-09190; the
# Valdez-Cordova census area was split in 2019).
OVERRIDES = {
    ("AK", "valdez-cordova census area"): "02261",
    ("CT", "fairfield county"): "09001",
    ("CT", "hartford county"): "09003",
    ("CT", "new haven county"): "09009",
    ("CT", "new london county"): "09011",
}

SUFFIX = re.compile(
    r"\s+(county|parish|borough|census area|municipality|city and borough|city)$",
    re.I)


def split_counties(value):
    """'A/B', 'A, B', 'A; B', 'A and B', 'A / B' -> ['A', 'B']"""
    parts = re.split(r"\s*(?:/|;|,|\band\b)\s*", value)
    return [p.strip() for p in parts if p.strip()]


def load_gazetteer():
    gz = pd.read_csv(GAZETTEER, sep="\t", dtype=str, encoding="utf-8-sig")
    gz.columns = [c.strip() for c in gz.columns]
    gz["NAME"] = gz["NAME"].str.strip()
    gz["USPS"] = gz["USPS"].str.strip()
    gz["GEOID"] = gz["GEOID"].str.strip().str.zfill(5)
    full, base = {}, {}
    for r in gz.itertuples():
        full[(r.USPS, r.NAME.lower())] = r.GEOID
        base.setdefault((r.USPS, SUFFIX.sub("", r.NAME).lower()), set()).add(r.GEOID)
    return full, base


def lookup(state, county, full, base):
    key = county.strip().lower()
    if (state, key) in OVERRIDES:
        return OVERRIDES[(state, key)], None
    if (state, key) in full:
        return full[(state, key)], None
    matches = base.get((state, SUFFIX.sub("", key)), set())
    if len(matches) == 1:
        return next(iter(matches)), None
    return None, "ambiguous" if matches else "not found"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(OUTPUT))
    out_path = Path(ap.parse_args().output)

    projects = pd.read_csv(ALL_PROJECTS)
    projects = projects[projects["status"].isin(KEEP_STATUSES)]
    full, base = load_gazetteer()

    rows, problems, dropped = [], [], 0
    for p in projects.itertuples():
        county = "" if pd.isna(p.county) else str(p.county).strip()
        if county.lower() in NOT_A_COUNTY:
            dropped += 1
            continue
        state = STATE_ABBR[p.state]
        for name in split_counties(county):
            geoid, why = lookup(state, name, full, base)
            if geoid is None:
                problems.append((state, name, p.status, why))
            rows.append({"state": state, "county": name, "status": p.status,
                         "GEOID": geoid})

    out = pd.DataFrame(rows)
    out["GEOID"] = pd.to_numeric(out["GEOID"]).astype("Int64")
    out_path.parent.mkdir(exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path} "
          f"({len(projects)} filtered projects, {dropped} dropped as non-county)")
    if problems:
        print(f"{len(problems)} rows without a GEOID:")
        for pr in problems:
            print("  ", pr)


if __name__ == "__main__":
    main()
