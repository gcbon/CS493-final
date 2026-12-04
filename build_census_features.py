"""Build a county feature CSV from merged-data/merged_census.csv.

Columns follow census-data-instruction.txt. Run merge_census.py first.
Shares are fractions of 100 (percent), computed from ACS 5-year 2024 counts.
Suppressed / non-numeric census values become blanks.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "merged-data" / "merged_census.csv"
OUT = ROOT / "merged-data" / "census_features.csv"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(part, whole):
    return None if part is None or not whole else round(100 * part / whole, 3)


def total(row, cols):
    vals = [num(row[c]) for c in cols]
    return None if any(v is None for v in vals) else sum(vals)


# (output name, numerator column(s), denominator column)
AGE = [("pct_under_30", [f"S0101_C01_{i:03d}E" for i in range(2, 8)]),
       ("pct_65_plus", ["S0101_C01_030E"])]
AGE_DEN = "S0101_C01_001E"

RACE_DEN = "B02001_001E"
RACE = [("pct_white", "B02001_002E"),
        ("pct_black", "B02001_003E"),
        ("pct_american_indian_alaska_native", "B02001_004E"),
        ("pct_asian", "B02001_005E"),
        ("pct_pacific_islander", "B02001_006E"),
        ("pct_other_race", "B02001_007E"),
        ("pct_two_races_incl_other", "B02001_009E"),
        ("pct_two_races_excl_other_or_3plus", "B02001_010E")]

# DP04 tenure percentages are already % of occupied units
HOUSING = [("pct_owner_occupied", "DP04_0046PE"),
           ("pct_renter_occupied", "DP04_0047PE")]

# DP03 industry percentages are already % of civilian employed 16+
SECTORS = [("emp_pct_agriculture_mining", "DP03_0033PE"),
           ("emp_pct_construction", "DP03_0034PE"),
           ("emp_pct_manufacturing", "DP03_0035PE"),
           ("emp_pct_wholesale_trade", "DP03_0036PE"),
           ("emp_pct_retail_trade", "DP03_0037PE"),
           ("emp_pct_transportation_utilities", "DP03_0038PE"),
           ("emp_pct_information", "DP03_0039PE"),
           ("emp_pct_finance_real_estate", "DP03_0040PE"),
           ("emp_pct_professional_management", "DP03_0041PE"),
           ("emp_pct_education_health", "DP03_0042PE"),
           ("emp_pct_arts_food_accommodation", "DP03_0043PE"),
           ("emp_pct_other_services", "DP03_0044PE"),
           ("emp_pct_public_administration", "DP03_0045PE")]

EDU_DEN = "S1501_C01_006E"  # population 25 and over
EDU = [("edu_pct_less_than_9th_grade", "S1501_C01_007E"),
       ("edu_pct_9th_12th_no_diploma", "S1501_C01_008E"),
       ("edu_pct_high_school_grad", "S1501_C01_009E"),
       ("edu_pct_some_college", "S1501_C01_010E"),
       ("edu_pct_associates", "S1501_C01_011E"),
       ("edu_pct_bachelors", "S1501_C01_012E"),
       ("edu_pct_graduate_professional", "S1501_C01_013E")]

header = (["GEOID", "population"] + [n for n, _ in AGE]
          + ["income_per_capita", "poverty_rate"]
          + [n for n, _ in RACE] + [n for n, _ in HOUSING]
          + ["unemployment_rate"] + [n for n, _ in SECTORS]
          + [n for n, _ in EDU])

n_rows = 0
with open(SRC, newline="", encoding="utf-8") as fin, \
        open(OUT, "w", newline="", encoding="utf-8") as fout:
    w = csv.writer(fout)
    w.writerow(header)
    for row in csv.DictReader(fin):
        pop = num(row[AGE_DEN])
        out = [row["GEOID"], pop]
        out += [pct(total(row, cols), pop) for _, cols in AGE]
        out += [num(row["DP03_0088E"]), num(row["DP03_0128PE"])]
        race_den = num(row[RACE_DEN])
        out += [pct(num(row[c]), race_den) for _, c in RACE]
        out += [num(row[c]) for _, c in HOUSING]
        out += [num(row["DP03_0009PE"])]
        out += [num(row[c]) for _, c in SECTORS]
        edu_den = num(row[EDU_DEN])
        out += [pct(num(row[c]), edu_den) for _, c in EDU]
        w.writerow(["" if v is None else v for v in out])
        n_rows += 1

print(f"Wrote {n_rows} counties x {len(header)} columns to {OUT}")
