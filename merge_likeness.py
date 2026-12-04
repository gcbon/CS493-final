"""Merge census_features_full.csv with likenesses.csv on GEOID.

Usage: python merge_likeness.py [--how left|inner|outer]
  inner (default): keep only counties that have a likeness score
  left           : keep every county in the census features; counties with no
                   likeness score get a blank likeness

Output: merged-data/features_with_likeness.csv
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--how", default="inner", choices=["left", "inner", "outer"])
how = ap.parse_args().how

features = pd.read_csv("merged-data/census_features_full.csv", dtype={"GEOID": str})
likeness = pd.read_csv("processed-target-data/likenesses.csv")

# likenesses.csv stores GEOID as an int (leading zero lost, e.g. 1071);
# census features use 5-digit strings (e.g. "01071").
likeness = likeness.dropna(subset=["GEOID"])
likeness["GEOID"] = likeness["GEOID"].astype(int).astype(str).str.zfill(5)
# likeness.py emits some counties twice with identical scores; keep one copy.
# (Conflicting scores for one GEOID would still fail the one_to_one check below.)
likeness = likeness.drop_duplicates()
features["GEOID"] = features["GEOID"].str.zfill(5)

merged = features.merge(likeness, on="GEOID", how=how, validate="one_to_one")
merged.to_csv("merged-data/features_with_likeness.csv", index=False)

unmatched = set(likeness["GEOID"]) - set(features["GEOID"])
print(f"features: {len(features)} rows, likeness: {len(likeness)} rows")
print(f"merged ({how}): {len(merged)} rows x {merged.shape[1]} columns")
print(f"rows with a likeness score: {merged['likeness'].notna().sum()}")
print(f"likeness GEOIDs not in census features: {len(unmatched)} {sorted(unmatched)[:10]}")
