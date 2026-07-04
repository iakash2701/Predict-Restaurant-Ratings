"""
Build a simple HTML dashboard for viewing the Cognifyz task outputs.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd


ROOT = Path(".")
DASHBOARD = ROOT / "index.html"


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


def table_html(df: pd.DataFrame, max_rows: int = 10) -> str:
    df = df.head(max_rows).copy()
    headers = "".join(f"<th>{escape(str(col))}</th>" for col in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                text = f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
            else:
                text = str(value)
            cells.append(f"<td>{escape(text)}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def metric_card(label: str, value: str, note: str = "") -> str:
    return f"""
    <article class="metric-card">
      <span>{escape(label)}</span>
      <strong>{escape(value)}</strong>
      <small>{escape(note)}</small>
    </article>
    """


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def rating_color(rating: float) -> str:
    if rating >= 4.2:
        return "#25745f"
    if rating >= 3.5:
        return "#c58a1d"
    if rating > 0:
        return "#b34d3f"
    return "#637083"


def location_svg(city_df: pd.DataFrame) -> str:
    cities = city_df.dropna(subset=["Average_Latitude", "Average_Longitude"]).copy()
    cities = cities[
        cities["Average_Latitude"].between(-90, 90)
        & cities["Average_Longitude"].between(-180, 180)
        & ~((cities["Average_Latitude"] == 0) & (cities["Average_Longitude"] == 0))
    ]

    width, height, pad = 920, 390, 36
    min_lon, max_lon = cities["Average_Longitude"].min(), cities["Average_Longitude"].max()
    min_lat, max_lat = cities["Average_Latitude"].min(), cities["Average_Latitude"].max()
    max_count = cities["Restaurant_Count"].max()

    def project(lon: float, lat: float) -> tuple[float, float]:
        x = pad + (lon - min_lon) / (max_lon - min_lon or 1) * (width - 2 * pad)
        y = height - pad - (lat - min_lat) / (max_lat - min_lat or 1) * (height - 2 * pad)
        return x, y

    points = []
    for _, row in cities.iterrows():
        x, y = project(row["Average_Longitude"], row["Average_Latitude"])
        radius = 3 + (row["Restaurant_Count"] / max_count) ** 0.5 * 18
        title = (
            f"{row['City']} - {int(row['Restaurant_Count'])} restaurants, "
            f"avg rating {row['Average_Rating']:.2f}"
        )
        points.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" '
            f'fill="{rating_color(row["Average_Rating"])}" fill-opacity=".78" '
            f'stroke="#172033" stroke-width=".8"><title>{escape(title)}</title></circle>'
        )

    labels = []
    for _, row in cities.head(14).iterrows():
        x, y = project(row["Average_Longitude"], row["Average_Latitude"])
        labels.append(
            f'<text x="{x + 8:.1f}" y="{y - 7:.1f}" font-size="11" fill="#172033">'
            f'{escape(str(row["City"]))}</text>'
        )

    return f"""
    <svg viewBox="0 0 {width} {height}" role="img" aria-label="City restaurant distribution">
      <rect width="{width}" height="{height}" rx="6" fill="#ffffff" />
      <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#dce2ea" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#dce2ea" />
      {''.join(points)}
      {''.join(labels)}
    </svg>
    """


def build_html() -> str:
    task1 = read_csv("task1_outputs/model_metrics.csv")
    task2 = read_csv("task2_outputs/sample_quality_summary.csv")
    task3 = read_csv("task3_outputs/classification_summary.csv")
    task3_classes = read_csv("task3_outputs/classification_report_by_cuisine.csv")
    task4_cities = read_csv("task4_outputs/city_location_summary.csv")
    task4_localities = read_csv("task4_outputs/locality_location_summary.csv")
    recommendations = read_csv("task2_outputs/sample_1_recommendations.csv")

    best_rating_model = task1.sort_values("R2", ascending=False).iloc[0]
    cuisine_summary = task3.iloc[0]
    top_city = task4_cities.iloc[0]
    best_city = (
        task4_cities[task4_cities["Restaurant_Count"] >= 20]
        .sort_values("Average_Rating", ascending=False)
        .iloc[0]
    )

    metrics = "".join(
        [
            metric_card("Task 1 Best Model", str(best_rating_model["Model"]), f"R2 {best_rating_model['R2']:.3f}"),
            metric_card("Rating RMSE", f"{best_rating_model['RMSE']:.3f}", "Lower is better"),
            metric_card("Task 2 Avg Score", f"{task2['Average Recommendation Score'].mean():.3f}", "Across sample users"),
            metric_card("Task 3 Accuracy", percent(cuisine_summary["Accuracy"]), "Cuisine classifier"),
            metric_card("Task 4 Top City", str(top_city["City"]), f"{int(top_city['Restaurant_Count'])} restaurants"),
            metric_card("Best Large City", str(best_city["City"]), f"Avg rating {best_city['Average_Rating']:.2f}"),
        ]
    )

    task2_table = task2[
        [
            "Profile",
            "Average Recommendation Score",
            "Average Rating",
            "Cuisine Match Rate",
            "City Match Rate",
            "Price Match Rate",
        ]
    ]
    task3_table = task3_classes.sort_values("Support", ascending=False)
    task4_city_table = task4_cities[
        ["City", "Restaurant_Count", "Average_Rating", "Median_Price_Range", "Top_Cuisine"]
    ]
    locality_table = task4_localities[
        ["City", "Locality", "Restaurant_Count", "Average_Rating", "Top_Cuisine"]
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Cognifyz ML Tasks Output</title>
  <style>
    :root {{
      --bg: #f6f7fb;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #637083;
      --line: #dce2ea;
      --green: #25745f;
      --blue: #315f9d;
      --red: #b34d3f;
      --gold: #c58a1d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: "Segoe UI", Arial, sans-serif;
      line-height: 1.5;
    }}
    header {{
      background: #10233f;
      color: #fff;
      padding: 28px 32px;
      border-bottom: 5px solid var(--green);
    }}
    header h1 {{ margin: 0; font-size: 30px; font-weight: 700; }}
    header p {{ margin: 6px 0 0; max-width: 820px; color: #d9e3ee; }}
    main {{ max-width: 1220px; margin: 0 auto; padding: 24px; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .metric-card, section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 10px 24px rgba(23, 32, 51, 0.05);
    }}
    .metric-card {{ padding: 16px; min-height: 112px; }}
    .metric-card span {{ display: block; color: var(--muted); font-size: 13px; }}
    .metric-card strong {{ display: block; margin-top: 8px; font-size: 25px; line-height: 1.15; }}
    .metric-card small {{ display: block; margin-top: 8px; color: var(--muted); }}
    section {{ margin-top: 18px; overflow: hidden; }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      padding: 18px 20px;
      border-bottom: 1px solid var(--line);
      align-items: center;
    }}
    .section-head h2 {{ margin: 0; font-size: 20px; }}
    .section-head p {{ margin: 4px 0 0; color: var(--muted); }}
    .links a {{
      display: inline-block;
      margin-left: 8px;
      color: var(--blue);
      font-weight: 600;
      text-decoration: none;
    }}
    .body {{ padding: 18px 20px 22px; }}
    .two-col {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 9px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #eef3f8;
      color: #2c384b;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .02em;
    }}
    .chart-wrap {{
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
    }}
    .chart-wrap img, .chart-wrap svg {{
      width: 100%;
      display: block;
    }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      background: #e9f4ef;
      color: var(--green);
      font-size: 12px;
      font-weight: 700;
    }}
    @media (max-width: 860px) {{
      header {{ padding: 22px 18px; }}
      main {{ padding: 14px; }}
      .metrics, .two-col {{ grid-template-columns: 1fr; }}
      .section-head {{ display: block; }}
      .links {{ margin-top: 10px; }}
      .links a {{ margin: 0 10px 0 0; }}
      table {{ font-size: 13px; }}
      th, td {{ padding: 8px 6px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Cognifyz Machine Learning Tasks</h1>
    <p>Restaurant dataset analysis covering rating prediction, recommendation, cuisine classification, and location insights.</p>
  </header>
  <main>
    <div class="metrics">{metrics}</div>

    <section>
      <div class="section-head">
        <div>
          <h2>Task 1: Predict Restaurant Ratings <span class="badge">Regression</span></h2>
          <p>Ridge regression gave the best score among the tested models.</p>
        </div>
        <div class="links">
          <a href="task1_outputs/TASK1_REPORT.md">Report</a>
          <a href="task1_outputs/model_metrics.csv">Metrics</a>
        </div>
      </div>
      <div class="body two-col">
        <div>{table_html(task1)}</div>
        <div class="chart-wrap"><img src="task1_outputs/feature_importance.svg" alt="Feature importance chart" /></div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>Task 2: Restaurant Recommendation <span class="badge">Content Based</span></h2>
          <p>Sample user profiles were tested using cuisine, city, price, rating, and service preferences.</p>
        </div>
        <div class="links">
          <a href="task2_outputs/TASK2_REPORT.md">Report</a>
          <a href="task2_outputs/sample_1_recommendations.csv">Sample CSV</a>
        </div>
      </div>
      <div class="body two-col">
        <div>{table_html(task2_table)}</div>
        <div>{table_html(recommendations[["Restaurant Name", "City", "Cuisines", "Aggregate rating", "Recommendation Score"]], 8)}</div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>Task 3: Cuisine Classification <span class="badge">Naive Bayes</span></h2>
          <p>The classifier works best for frequent cuisines and location-linked cuisine patterns.</p>
        </div>
        <div class="links">
          <a href="task3_outputs/TASK3_REPORT.md">Report</a>
          <a href="task3_outputs/classification_report_by_cuisine.csv">Class Metrics</a>
        </div>
      </div>
      <div class="body two-col">
        <div>{table_html(task3)}</div>
        <div>{table_html(task3_table, 10)}</div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>Task 4: Location Based Analysis <span class="badge">Geo Summary</span></h2>
          <p>City and locality summaries show where restaurants are concentrated and how ratings vary.</p>
        </div>
        <div class="links">
          <a href="task4_outputs/TASK4_REPORT.md">Report</a>
          <a href="task4_outputs/restaurant_location_map.html">Map</a>
        </div>
      </div>
      <div class="body">
        <div class="chart-wrap">{location_svg(task4_cities)}</div>
        <div class="two-col" style="margin-top:18px;">
          <div>{table_html(task4_city_table)}</div>
          <div>{table_html(locality_table)}</div>
        </div>
      </div>
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    DASHBOARD.write_text(build_html(), encoding="utf-8")
    print(f"Dashboard created: {DASHBOARD.resolve()}")


if __name__ == "__main__":
    main()
