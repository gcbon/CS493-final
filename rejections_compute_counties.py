import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
'''
status isn't cancelled, operational, or expansion -> remove row

Need to handle a few cases
single listed county -> use that county with that state and check that there is exactly one of that county, set errors if not
multiple listed counties (separated by ", " or "/") -> break into multiple separate data points for the multiple counties
unknown county -> use city/state to guess county
'''

# Load the data
df = pd.read_json("raw-target-data/robert_bryce_datacenter.json")


allowed_types = ["full_ban","moratorium","non_binding_moratorium"]
#don't need to filter on duration, as all but one moratorium is still going
#do need to filter on cryptocurrency manually, since often AI bans mention crypto
filtered_df = df[df["type"].isin(allowed_types)]
#all types will be treated as bans
print(filtered_df['coordinates'])
filtered_df = filtered_df[["stateOrProvince", "city", "coordinates","projectName"]]


computed_counties = filtered_df

def get_county(latitude, longitude, counties):
    try:
        point = gpd.GeoDataFrame(
            geometry=[Point(longitude, latitude)],
            crs="EPSG:4326"
        )
        
        match = gpd.sjoin(
            point,
            counties,
            predicate="within",
            how="left"
        )
    except:
        return "", ""

    row = match.iloc[0]
    return row["NAME"], row["GEOID"]

counties = gpd.read_file("raw-target-data/tl_2025_us_county.zip")

# Save the resulting table
computed_counties[["county", "county_geoid"]] = computed_counties.apply(
    lambda row: get_county(
        row["coordinates"]['latitude'],
        row["coordinates"]["longitude"],
        counties
    ),
    axis=1,
    result_type="expand"
)
computed_counties = computed_counties[["stateOrProvince", "city","projectName", "county_geoid"]]

# ---------------------------------------------------------------------------
# Fill missing county_geoid values from the hand-made rejection_counties_manual.csv
#
# A value is "missing" if the coordinate lookup returned NaN or "".
# Existing (computed) values are never overwritten.
# Match order for each missing row:
#   1. (stateOrProvince, city, projectName)
#   2. (stateOrProvince, city), but only if the manual file lists a single
#      project for that city (project names were edited by hand, so exact
#      matches can fail)
# The manual file lists one row per county, so a project that spans several
# counties expands into several rows here (like the multi-county case above).
# Rows with no manual match stay missing and are reported.
# ---------------------------------------------------------------------------
KEY = ["stateOrProvince", "city", "projectName"]
manual = pd.read_csv("processed-target-data/rejection_counties_manual.csv")
manual = manual.dropna(subset=["county_geoid"])
manual["county_geoid"] = manual["county_geoid"].astype(int)


def unique_geoids(group):
    return list(dict.fromkeys(group["county_geoid"]))


by_project = {k: unique_geoids(g) for k, g in manual.groupby(KEY)}
by_city = {}
for k, g in manual.groupby(["stateOrProvince", "city"]):
    if g["projectName"].nunique() == 1:  # unambiguous: one project in this city
        by_city[k] = unique_geoids(g)


def is_missing(value):
    return pd.isna(value) or value == ""


computed_counties = computed_counties.reset_index(drop=True)
filled_rows, still_missing, n_filled = [], [], 0
for _, row in computed_counties.iterrows():
    if not is_missing(row["county_geoid"]):
        filled_rows.append(row.to_dict())
        continue
    geoids = (by_project.get((row["stateOrProvince"], row["city"], row["projectName"]))
              or by_city.get((row["stateOrProvince"], row["city"])))
    if not geoids:
        filled_rows.append(row.to_dict())
        still_missing.append(row)
        continue
    n_filled += 1
    for g in geoids:
        filled_rows.append({**row.to_dict(), "county_geoid": g})

computed_counties = pd.DataFrame(filled_rows)
# Duplicated source rows (same project listed twice) would otherwise repeat
# the same filled county; keep one copy of each filled (project, county) pair.
has_geoid = computed_counties["county_geoid"].map(lambda v: not is_missing(v))
computed_counties = pd.concat([computed_counties[has_geoid].drop_duplicates(),
                               computed_counties[~has_geoid]]).sort_index()
computed_counties["county_geoid"] = pd.to_numeric(
    computed_counties["county_geoid"], errors="coerce").astype("Int64")

print(f"Filled {n_filled} rows from rejection_counties_manual.csv; "
      f"{len(still_missing)} rows still have no county_geoid:")
for r in still_missing:
    print(f"  {r['stateOrProvince']} | {r['city']}")

computed_counties.to_csv("processed-target-data/rejection_counties.csv", index=False)
print(computed_counties)