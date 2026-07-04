"""
Task 4 - Location-based Analysis
Cognifyz Technologies Machine Learning Internship

Performs geographical analysis of restaurants by city and locality and creates
a self-contained HTML map-style visualization from latitude/longitude data.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("Dataset.csv")
OUTPUT_DIR = Path("task4_outputs")


def split_primary_cuisine(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    cuisines = [item.strip() for item in str(value).split(",") if item.strip()]
    return cuisines[0] if cuisines else "Unknown"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for column in ["City", "Locality", "Cuisines", "Currency"]:
        cleaned[column] = cleaned[column].fillna("Unknown").astype(str)
    cleaned["Currency"] = (
        cleaned["Currency"]
        .str.replace("\ufffd\ufffd", "GBP", regex=False)
        .str.replace("\ufffd", "", regex=False)
    )
    cleaned["Primary Cuisine"] = cleaned["Cuisines"].apply(split_primary_cuisine)
    for column in [
        "Latitude",
        "Longitude",
        "Aggregate rating",
        "Average Cost for two",
        "Price range",
        "Votes",
    ]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned["Aggregate rating"] = cleaned["Aggregate rating"].fillna(0)
    cleaned["Average Cost for two"] = cleaned["Average Cost for two"].fillna(0)
    cleaned["Price range"] = cleaned["Price range"].fillna(cleaned["Price range"].median())
    cleaned["Votes"] = cleaned["Votes"].fillna(0)
    return cleaned


def mode_or_unknown(series: pd.Series) -> str:
    mode = series.dropna().mode()
    return str(mode.iloc[0]) if not mode.empty else "Unknown"


def build_city_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("City")
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Average_Rating=("Aggregate rating", "mean"),
            Average_Cost_for_Two=("Average Cost for two", "mean"),
            Median_Price_Range=("Price range", "median"),
            Total_Votes=("Votes", "sum"),
            Average_Latitude=("Latitude", "mean"),
            Average_Longitude=("Longitude", "mean"),
            Top_Cuisine=("Primary Cuisine", mode_or_unknown),
        )
        .reset_index()
        .sort_values("Restaurant_Count", ascending=False)
    )
    return summary


def build_locality_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["City", "Locality"])
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Average_Rating=("Aggregate rating", "mean"),
            Average_Cost_for_Two=("Average Cost for two", "mean"),
            Median_Price_Range=("Price range", "median"),
            Total_Votes=("Votes", "sum"),
            Top_Cuisine=("Primary Cuisine", mode_or_unknown),
        )
        .reset_index()
        .sort_values("Restaurant_Count", ascending=False)
    )
    return summary


def build_top_cuisine_by_city(df: pd.DataFrame) -> pd.DataFrame:
    cuisine_counts = (
        df.groupby(["City", "Primary Cuisine"])
        .size()
        .reset_index(name="Restaurant_Count")
        .sort_values(["City", "Restaurant_Count"], ascending=[True, False])
    )
    return cuisine_counts.groupby("City").head(3).reset_index(drop=True)


def valid_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.dropna(subset=["Latitude", "Longitude"]).copy()
    valid = valid[
        valid["Latitude"].between(-90, 90)
        & valid["Longitude"].between(-180, 180)
        & ~((valid["Latitude"] == 0) & (valid["Longitude"] == 0))
    ]
    return valid


def rating_color(rating: float) -> str:
    if rating >= 4.2:
        return "#217a57"
    if rating >= 3.5:
        return "#d89b25"
    if rating > 0:
        return "#b24a3b"
    return "#6b7280"


def write_location_map(city_summary: pd.DataFrame, path: Path) -> None:
    cities = city_summary.dropna(subset=["Average_Latitude", "Average_Longitude"]).copy()
    cities = cities[
        cities["Average_Latitude"].between(-90, 90)
        & cities["Average_Longitude"].between(-180, 180)
        & ~((cities["Average_Latitude"] == 0) & (cities["Average_Longitude"] == 0))
    ]

    min_lon, max_lon = cities["Average_Longitude"].min(), cities["Average_Longitude"].max()
    min_lat, max_lat = cities["Average_Latitude"].min(), cities["Average_Latitude"].max()
    width, height = 1080, 620
    pad = 56

    def project(lon: float, lat: float) -> tuple[float, float]:
        x = pad + (lon - min_lon) / (max_lon - min_lon or 1) * (width - 2 * pad)
        y = height - pad - (lat - min_lat) / (max_lat - min_lat or 1) * (height - 2 * pad)
        return x, y

    max_count = cities["Restaurant_Count"].max() or 1
    points = []
    labels = []
    for _, row in cities.iterrows():
        x, y = project(row["Average_Longitude"], row["Average_Latitude"])
        radius = 4 + np.sqrt(row["Restaurant_Count"] / max_count) * 22
        color = rating_color(row["Average_Rating"])
        title = (
            f"{row['City']} | Restaurants: {int(row['Restaurant_Count'])} | "
            f"Avg rating: {row['Average_Rating']:.2f} | Top cuisine: {row['Top_Cuisine']}"
        )
        points.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{color}" '
            f'fill-opacity="0.72" stroke="#1f2937" stroke-width="1"><title>{escape(title)}</title></circle>'
        )

    for _, row in cities.head(18).iterrows():
        x, y = project(row["Average_Longitude"], row["Average_Latitude"])
        labels.append(
            f'<text x="{x + 10:.2f}" y="{y - 8:.2f}" font-size="12" '
            f'fill="#111827">{escape(row["City"])}</text>'
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Restaurant Location Analysis</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #f8fafc; color: #111827; }}
    main {{ max-width: 1160px; margin: 0 auto; padding: 28px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    p {{ margin: 0 0 18px; color: #4b5563; }}
    svg {{ width: 100%; height: auto; background: #ffffff; border: 1px solid #d1d5db; }}
    .legend {{ display: flex; gap: 18px; flex-wrap: wrap; margin-top: 14px; font-size: 14px; }}
    .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }}
  </style>
</head>
<body>
<main>
  <h1>Restaurant Location Analysis</h1>
  <p>Each circle represents a city. Circle size shows restaurant concentration; color shows average rating. Hover a circle for details.</p>
  <svg viewBox="0 0 {width} {height}" role="img" aria-label="City restaurant distribution map">
    <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" />
    <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#cbd5e1" />
    <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#cbd5e1" />
    {''.join(points)}
    {''.join(labels)}
  </svg>
  <div class="legend">
    <span><span class="swatch" style="background:#217a57"></span>Average rating 4.2+</span>
    <span><span class="swatch" style="background:#d89b25"></span>Average rating 3.5-4.19</span>
    <span><span class="swatch" style="background:#b24a3b"></span>Average rating below 3.5</span>
  </div>
</main>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    headers = df.columns.tolist()
    rows = ["| " + " | ".join(headers) + " |"]
    rows.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.2f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_report(
    path: Path,
    total_rows: int,
    valid_coord_rows: int,
    city_summary: pd.DataFrame,
    locality_summary: pd.DataFrame,
) -> None:
    top_cities = city_summary.head(10)
    best_large_cities = city_summary[city_summary["Restaurant_Count"] >= 20].sort_values(
        "Average_Rating", ascending=False
    ).head(5)
    dense_localities = locality_summary.head(10)

    report = f"""# Task 4: Location-based Analysis

## Objective
Perform a geographical analysis of restaurants in the dataset.

## Dataset
- Total rows: {total_rows}
- Rows with usable latitude/longitude: {valid_coord_rows}

## City Concentration
Top cities by restaurant count:

{markdown_table(top_cities[["City", "Restaurant_Count", "Average_Rating", "Median_Price_Range", "Top_Cuisine"]])}

## Highest-Rated Larger Cities
Cities with at least 20 restaurants, ranked by average rating:

{markdown_table(best_large_cities[["City", "Restaurant_Count", "Average_Rating", "Top_Cuisine"]])}

## Dense Localities
Top localities by restaurant count:

{markdown_table(dense_localities[["City", "Locality", "Restaurant_Count", "Average_Rating", "Top_Cuisine"]])}

## Insights
- Restaurant concentration is heavily skewed toward a small number of cities, especially large Indian metro areas.
- Average rating varies by location; some smaller international cities show high average ratings, while very dense cities include a wider quality spread.
- Locality-level grouping is useful because large cities contain multiple restaurant clusters with different cuisine and price patterns.
- Price range and average cost differ strongly by city/currency, so location should be considered before comparing cost directly.

## Output Files
- `city_location_summary.csv`
- `locality_location_summary.csv`
- `top_cuisines_by_city.csv`
- `restaurant_location_map.html`
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = clean_data(pd.read_csv(DATA_PATH))
    valid = valid_coordinates(df)

    city_summary = build_city_summary(df)
    locality_summary = build_locality_summary(df)
    top_cuisines = build_top_cuisine_by_city(df)

    city_summary.to_csv(OUTPUT_DIR / "city_location_summary.csv", index=False)
    locality_summary.to_csv(OUTPUT_DIR / "locality_location_summary.csv", index=False)
    top_cuisines.to_csv(OUTPUT_DIR / "top_cuisines_by_city.csv", index=False)
    write_location_map(build_city_summary(valid), OUTPUT_DIR / "restaurant_location_map.html")
    write_report(
        OUTPUT_DIR / "TASK4_REPORT.md",
        total_rows=len(df),
        valid_coord_rows=len(valid),
        city_summary=city_summary,
        locality_summary=locality_summary,
    )

    print("Task 4 complete")
    print(city_summary.head(10)[["City", "Restaurant_Count", "Average_Rating"]].to_string(index=False))
    print(f"Report: {(OUTPUT_DIR / 'TASK4_REPORT.md').resolve()}")


if __name__ == "__main__":
    main()
