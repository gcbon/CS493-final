"""Merge data-center status with census_features_full.csv on GEOID.

Takes ["status", "GEOID"] from processed-target-data/data_center_counties.csv.
A county can appear several times (one row per data-center project) and some
counties have more than one status, so the output has one row per
data-center row, each carrying that county's census features.

Usage: python merge_status.py [--how inner|left]
  inner (default): only counties that have a data-center row
  left           : every county in the census features; counties with no
                   data center get a blank status

Output: merged-data/features_with_status.csv
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--how", default="inner", choices=["inner", "left"])
how = ap.parse_args().how

features = pd.read_csv("merged-data/census_features_full.csv", dtype={"GEOID": str})
status = pd.read_csv("processed-target-data/data_center_counties.csv")[["status", "GEOID"]]

# GEOID is stored as float (e.g. 1089.0) with a couple of blanks; the census
# features use 5-digit strings (e.g. "01089").
status = status.dropna(subset=["GEOID"])
status["GEOID"] = status["GEOID"].astype(int).astype(str).str.zfill(5)
features["GEOID"] = features["GEOID"].str.zfill(5)

merged = status.merge(features, on="GEOID", how="inner" if how == "inner" else "right",
                      validate="many_to_one")
cols = ["GEOID", "status"] + [c for c in features.columns if c != "GEOID"]
merged = merged[cols]
merged.to_csv("merged-data/features_with_status.csv", index=False)

unmatched = sorted(set(status["GEOID"]) - set(features["GEOID"]))
print(f"status rows: {len(status)}, census counties: {len(features)}")
print(f"merged ({how}): {len(merged)} rows x {merged.shape[1]} columns")
print(merged["status"].value_counts(dropna=False).to_string())
print(f"status GEOIDs not in census features: {len(unmatched)} {unmatched[:10]}")
