"""Merge all census CSVs in raw-census-data into one county-level CSV.

Each input has a header row of variable codes, a second row of human-readable
labels, then data rows. Files are joined on GEO_ID (county rows only,
prefix 0500000US). Outputs (in merged-data/):
  merged_census.csv          one row per county, GEOID + all variables
  merged_census_labels.csv   variable code -> source file -> label
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw-census-data"
OUT = ROOT / "merged-data"
COUNTY_PREFIX = "0500000US"
# State FIPS codes to drop: Connecticut (09), Puerto Rico (72)
EXCLUDED_STATES = {"09", "72"}

OUT.mkdir(exist_ok=True)
rows = {}      # GEOID -> {column: value}
names = {}     # GEOID -> county name
columns = []   # ordered output columns
labels = []    # (column, source file, label)

for path in sorted(RAW.glob("*.csv")):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        label_row = next(reader)
        n = 0
        for r in reader:
            if not r or not r[0].startswith(COUNTY_PREFIX):
                continue
            geoid = r[0][len(COUNTY_PREFIX):]
            if geoid[:2] in EXCLUDED_STATES:
                continue
            names.setdefault(geoid, r[1])
            rec = rows.setdefault(geoid, {})
            for col, val in zip(header[2:], r[2:]):
                if col:  # files end with a trailing empty column
                    rec[col] = val
            n += 1
    if n == 0:
        print(f"WARNING: {path.name} has no county rows; skipped", file=sys.stderr)
        continue
    for col, lab in zip(header[2:], label_row[2:]):
        if not col:
            continue
        if col in columns:
            print(f"WARNING: duplicate column {col} in {path.name}", file=sys.stderr)
            continue
        columns.append(col)
        labels.append((col, path.name, lab))
    print(f"{path.name}: {n} counties, {len(header) - 2} variables")

with open(OUT / "merged_census.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["GEOID", "NAME"] + columns)
    for geoid in sorted(rows):
        w.writerow([geoid, names[geoid]] + [rows[geoid].get(c, "") for c in columns])

with open(OUT / "merged_census_labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["column", "source_file", "label"])
    w.writerows(labels)

print(f"Wrote {len(rows)} counties x {len(columns)} variables to {OUT}")
