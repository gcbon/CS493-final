"""Add population density and 2024 Democratic vote share to census_features.csv.

Inputs : merged-data/census_features.csv           (from build_census_features.py)
         misc-raw-feature-data/2023_Gaz_counties_national.txt
         misc-raw-feature-data/countypres_2000-2024.csv
Output : merged-data/census_features_full.csv

New columns:
  land_area_sqmi        land area from the Census Gazetteer
  pop_density_per_sqmi  population / land area
  pct_dem_2024          Democratic votes / total votes cast for president, 2024
Counties with no match in a source get blanks (reported on stdout).
"""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "merged-data" / "census_features.csv"
GAZ = ROOT / "misc-raw-feature-data" / "2023_Gaz_counties_national.txt"
VOTES = ROOT / "misc-raw-feature-data" / "countypres_2000-2024.csv"
OUT = ROOT / "merged-data" / "census_features_full.csv"

# Land area by GEOID (tab-delimited; header has trailing whitespace)
area = {}
with open(GAZ, newline="", encoding="utf-8-sig") as f:
    reader = csv.reader(f, delimiter="\t")
    header = [h.strip() for h in next(reader)]
    gi, ai = header.index("GEOID"), header.index("ALAND_SQMI")
    for r in reader:
        if r:
            area[r[gi].strip().zfill(5)] = float(r[ai])

# 2024 presidential votes by county. Some counties report one TOTAL row set,
# others only per-mode rows (early, absentee, ...); use TOTAL when present,
# otherwise combine the modes.
by_fips = defaultdict(lambda: {"TOTAL": [], "ALL": []})
with open(VOTES, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["year"] != "2024" or r["office"] != "US PRESIDENT":
            continue
        fips = r["county_fips"].zfill(5)
        by_fips[fips]["ALL"].append(r)
        if r["mode"] == "TOTAL":
            by_fips[fips]["TOTAL"].append(r)

dem_share = {}
for fips, d in by_fips.items():
    rows = d["TOTAL"] or d["ALL"]
    dem = sum(int(r["candidatevotes"]) for r in rows if r["party"] == "DEMOCRAT")
    if d["TOTAL"] or len({r["mode"] for r in rows}) == 1:
        total = int(rows[0]["totalvotes"])  # single reporting row set
    else:
        total = sum(int(r["candidatevotes"]) for r in rows)
    if total > 0:
        dem_share[fips] = round(100 * dem / total, 3)

with open(FEATURES, newline="", encoding="utf-8") as fin, \
        open(OUT, "w", newline="", encoding="utf-8") as fout:
    reader = csv.DictReader(fin)
    w = csv.writer(fout)
    w.writerow(reader.fieldnames + ["land_area_sqmi", "pop_density_per_sqmi", "pct_dem_2024"])
    no_area, no_vote, n = [], [], 0
    for row in reader:
        g = row["GEOID"]
        a = area.get(g)
        pop = float(row["population"]) if row["population"] else None
        dens = round(pop / a, 3) if a and pop is not None else ""
        v = dem_share.get(g, "")
        if a is None: no_area.append(g)
        if v == "": no_vote.append(g)
        w.writerow([row[c] for c in reader.fieldnames] + ["" if a is None else a, dens, v])
        n += 1

print(f"Wrote {n} counties to {OUT}")
print(f"No land area for {len(no_area)} counties: {no_area[:15]}")
print(f"No 2024 vote data for {len(no_vote)} counties: {no_vote[:15]}")
