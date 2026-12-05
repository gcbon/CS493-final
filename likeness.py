import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

'''
Inputs: data_center_counties.csv, rejection_counties_manual.csv
Output: likeness.csv
'''

# Load the data
df_rej = pd.read_csv("processed-target-data/rejection_counties_manual.csv")
df_proj = pd.read_csv("processed-target-data/data_center_counties.csv")

# GEOID is stored as float (e.g. 1089.0) and has blanks, so dtype=int fails.
# Drop rows with no GEOID, then cast to int.
df_proj = df_proj.dropna(subset=["GEOID"])
df_proj["GEOID"] = df_proj["GEOID"].astype(int)
df_rej = df_rej.dropna(subset=["county_geoid"])
df_rej["county_geoid"] = df_rej["county_geoid"].astype(int)

# Remove Connecticut (state FIPS 09 -> GEOIDs 9000-9999 once stored as int)
df_proj = df_proj[df_proj["GEOID"] // 1000 != 9]
df_rej = df_rej[df_rej["county_geoid"] // 1000 != 9]

#prune to relevant data
df_rej = df_rej[["county_geoid"]].drop_duplicates()  # one row per county, however many bans
df_proj = df_proj[["status","GEOID"]]

#convert df_proj to likeness values
df_proj = pd.crosstab(df_proj["GEOID"], df_proj["status"]).reset_index()
df_proj["likeness"] = (df_proj["expansion"] + df_proj["operational"]+1)/(df_proj["canceled"] + df_proj["expansion"] + df_proj["operational"] + 2)
df_proj = df_proj[["GEOID", "canceled", "expansion", "operational", "likeness"]]
df_proj["in_rej"] = df_proj["GEOID"].isin(df_rej["county_geoid"])

#remove items in df_proj from df_rej
df_rej = df_rej[~(df_rej["county_geoid"].isin(df_proj["GEOID"]))]

#shape df_rej to look like df_proj
df_rej = df_rej.rename(columns={"county_geoid": "GEOID"})

df_rej["canceled"] = 0
df_rej["expansion"] = 0
df_rej["operational"] = 0
df_rej["likeness"] = 0
df_rej["in_rej"] = True

print(df_proj)
#concat
df_proj = pd.concat([
    df_proj,
    df_rej
], ignore_index=True)

df_proj.loc[df_proj["in_rej"], "likeness"] = 0

df_proj = df_proj[["GEOID","canceled","expansion","operational","in_rej","likeness"]]
df_proj = df_proj.rename(columns={"in_rej": "Ban or Moratorium?"})

print(df_proj)
df_proj = df_proj[["GEOID", "likeness"]]



df_proj.to_csv("processed-target-data/likenesses.csv", index=False)