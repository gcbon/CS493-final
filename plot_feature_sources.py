"""Draw a chart of the model's feature columns, grouped by where they come from.

    python plot_feature_sources.py

Output: paper/feature_sources.png        full table for the paper
        paper/feature_sources_slide.png  16:9 summary for a slide (fills the slide)

The groups and source codes mirror build_census_features.py (ACS columns) and
add_density_and_vote.py (land area, density, vote share). Edit FEATURE_GROUPS
here if either script changes.
"""
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

OUT = Path("paper") / "feature_sources.png"

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
# one color per source dataset (categorical slots 1-3)
SOURCES = {
    "ACS": ("#257de0", "American Community Survey 2024 5-year estimates (U.S. Census Bureau)"),
    "Gazetteer": ("#f47230", "2023 Census Gazetteer county file (U.S. Census Bureau)"),
    "Election": ("#00b894", "County presidential returns 2000-2024 (MIT Election Data + Science Lab)"),
}

# source, group, columns, source table, how the value is computed
# a "†" marks columns dropped from the "no population/density/area" feature set
FEATURE_GROUPS = [
    ("ACS", "Population", "population†",
     "S0101 Age and Sex\n(S0101_C01_001E)",
     "Total population (count); log-transformed for modeling"),
    ("ACS", "Age", "pct_under_30, pct_65_plus",
     "S0101 Age and Sex",
     "% of total population: ages 0-29 summed from six 5-year bands; ages 65+"),
    ("ACS", "Income and poverty", "income_per_capita, poverty_rate",
     "DP03 Selected Economic\nCharacteristics",
     "Per-capita income in dollars (log-transformed); % of people below the "
     "poverty level"),
    ("ACS", "Race", "pct_white, pct_black, pct_american_indian_alaska_native, "
     "pct_asian, pct_pacific_islander, pct_other_race, pct_two_races_incl_other, "
     "pct_two_races_excl_other_or_3plus",
     "B02001 Race",
     "% of total population, one column per race category"),
    ("ACS", "Housing tenure", "pct_owner_occupied, pct_renter_occupied",
     "DP04 Selected Housing\nCharacteristics",
     "% of occupied housing units (used as published)"),
    ("ACS", "Unemployment", "unemployment_rate",
     "DP03 Selected Economic\nCharacteristics",
     "% of the civilian labor force that is unemployed"),
    ("ACS", "Employment by industry", "emp_pct_ + agriculture_mining, construction, "
     "manufacturing, wholesale_trade, retail_trade, transportation_utilities, "
     "information, finance_real_estate, professional_management, education_health, "
     "arts_food_accommodation, other_services, public_administration",
     "DP03 Selected Economic\nCharacteristics",
     "% of employed civilians 16+ working in each of 13 industry sectors"),
    ("ACS", "Educational attainment", "edu_pct_ + less_than_9th_grade, "
     "9th_12th_no_diploma, high_school_grad, some_college, associates, bachelors, "
     "graduate_professional",
     "S1501 Educational\nAttainment",
     "% of adults 25+ whose highest level is each of 7 categories"),
    ("Gazetteer", "Land area and density", "land_area_sqmi†, pop_density_per_sqmi†",
     "Gazetteer county file\n(ALAND_SQMI column)",
     "Land area in square miles; density = population / land area "
     "(both log-transformed)"),
    ("Election", "Partisanship", "pct_dem_2024",
     "countypres_2000-2024.csv",
     "Democratic votes / all votes for president in 2024, as a %"),
]

# column layout: (header, x position in figure fraction, wrap width in characters)
COLS = [("Feature group", 0.035, 22), ("Columns", 0.205, 52),
        ("Source table", 0.55, 24), ("How the value is computed", 0.725, 40)]
FONT = 9
LINE_H = 0.17  # inches per text line
PAD = 0.12     # inches of padding above and below each row


def wrap(text, width):
    return "\n".join(textwrap.fill(part, width) for part in text.split("\n"))


def main():
    rows = []
    for src, group, cols, table, how in FEATURE_GROUPS:
        n = len(cols.split(","))
        cells = [f"{group} ({n})", cols, table, how]
        cells = [wrap(c, w) for c, (_, _, w) in zip(cells, COLS)]
        n_lines = max(c.count("\n") + 1 for c in cells)
        rows.append((src, cells, n_lines * LINE_H + 2 * PAD))

    top, header_h, bottom = 0.7, 0.35, 0.95  # inches
    height = top + header_h + sum(h for *_, h in rows) + bottom
    fig = plt.figure(figsize=(13, height))
    to_y = lambda inches: 1 - inches / height  # inches from top -> figure fraction

    total = sum(len(cols.split(",")) for _, _, cols, _, _ in FEATURE_GROUPS)
    fig.text(0.01, to_y(0.3), f"Model features: {total} columns per county, by source",
             color=TEXT, fontsize=13, va="top")
    fig.legend(handles=[Patch(color=c, label=name) for name, (c, _) in SOURCES.items()],
               frameon=False, ncols=len(SOURCES), loc="upper right",
               bbox_to_anchor=(0.99, 1 - 0.22 / height), fontsize=FONT)

    y = top
    for header, x, _ in COLS:
        fig.text(x, to_y(y + header_h / 2), header, color=TEXT, fontsize=FONT,
                 fontweight="bold", va="center")
    y += header_h
    fig.add_artist(plt.Line2D([0.01, 0.99], [to_y(y)] * 2, color=TEXT_2, lw=1))

    for src, cells, h in rows:
        color = SOURCES[src][0]
        # colored stripe at the left of the row marks the source dataset
        fig.add_artist(Rectangle((0.012, to_y(y + h - 0.05)), 0.008,
                                 (h - 0.1) / height, color=color))
        for cell, (_, x, _) in zip(cells, COLS):
            fig.text(x, to_y(y + PAD), cell, color=TEXT, fontsize=FONT, va="top",
                     linespacing=1.35, family="monospace" if x == COLS[1][1] else None)
        y += h
        fig.add_artist(plt.Line2D([0.01, 0.99], [to_y(y)] * 2, color=GRID, lw=0.8))

    notes = ["Sources: " + "; ".join(f"{name} = {desc}" for name, (_, desc)
                                      in SOURCES.items()) + ".",
             "Every column is joined to counties by 5-digit GEOID. Connecticut and Puerto "
             "Rico are excluded. Census values that are suppressed become blanks.",
             "† dropped from the \"no population/density/area\" feature set."]
    fig.text(0.01, to_y(y + 0.2), "\n".join(textwrap.fill(n, 175) for n in notes),
             color=TEXT_2, fontsize=8, va="top", linespacing=1.5)

    fig.savefig(OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


# Slide version: fewer words, bigger type, 16:9. Column names are left out;
# the paper figure has them.
SLIDE_OUT = Path("paper") / "feature_sources_slide.png"
SLIDE_ROWS = [  # source, group, source table, what it measures
    ("ACS", "Population†", "S0101", "Total residents"),
    ("ACS", "Age", "S0101", "% under 30, % 65 and over"),
    ("ACS", "Income and poverty", "DP03", "Income per person, % in poverty"),
    ("ACS", "Race", "B02001", "% of residents in each race category"),
    ("ACS", "Housing tenure", "DP04", "% of homes owned vs. rented"),
    ("ACS", "Unemployment", "DP03", "% of the labor force without a job"),
    ("ACS", "Employment by industry", "DP03", "% of workers in each of 13 sectors"),
    ("ACS", "Educational attainment", "S1501", "% of adults at each of 7 levels"),
    ("Gazetteer", "Land area and density†", "Gazetteer", "Square miles; people per square mile"),
    ("Election", "Partisanship", "MIT Election Lab", "Democratic share of 2024 presidential vote"),
]
SLIDE_SOURCES = {"ACS": "Census ACS 2024", "Gazetteer": "Census Gazetteer",
                 "Election": "2024 election returns"}


def main_slide():
    counts = {group.split(" (")[0]: len(cols.split(","))
              for _, group, cols, _, _ in FEATURE_GROUPS}
    width, height = 13.333, 7.5  # inches, standard 16:9 slide
    fig = plt.figure(figsize=(width, height))
    to_y = lambda inches: 1 - inches / height
    left = 0.4 / width

    total = sum(counts.values())
    fig.text(left, to_y(0.45), f"{total} county features from three public sources",
             color=TEXT, fontsize=26, va="top")
    fig.legend(handles=[Patch(color=SOURCES[k][0], label=v)
                        for k, v in SLIDE_SOURCES.items()],
               frameon=False, ncols=3, loc="upper left", fontsize=14,
               bbox_to_anchor=(left - 0.008, to_y(1.05)), handlelength=1.2)

    cols = [("Feature group", left + 0.025), ("Count", 0.36),
            ("Source", 0.44), ("What it measures", 0.6)]
    y, row_h = 1.85, 0.48
    for header, x in cols:
        fig.text(x, to_y(y), header, color=TEXT_2, fontsize=14, va="center")
    y += 0.3
    fig.add_artist(plt.Line2D([left, 1 - left], [to_y(y)] * 2, color=TEXT_2, lw=1.2))
    for src, group, table, what in SLIDE_ROWS:
        n = counts[group.rstrip("†")]
        mid = to_y(y + row_h / 2)
        fig.add_artist(Rectangle((left, to_y(y + row_h - 0.07)), 0.009,
                                 (row_h - 0.14) / height, color=SOURCES[src][0]))
        for text, (_, x) in zip([group, str(n), table, what], cols):
            fig.text(x, mid, text, color=TEXT, fontsize=16, va="center")
        y += row_h
        fig.add_artist(plt.Line2D([left, 1 - left], [to_y(y)] * 2, color=GRID, lw=1))

    fig.text(left, to_y(y + 0.3), "† Left out of the \"no population/density/area\" "
             "feature set.  ACS = American Community Survey 5-year estimates.",
             color=TEXT_2, fontsize=12, va="top")
    fig.savefig(SLIDE_OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {SLIDE_OUT}")


if __name__ == "__main__":
    main()
    main_slide()
