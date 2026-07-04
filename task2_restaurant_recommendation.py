"""
Task 2 - Restaurant Recommendation
Cognifyz Technologies Machine Learning Internship

Creates a content-based restaurant recommendation system from user preferences
such as cuisine, city, price range, online delivery, and table booking.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("Dataset.csv")
OUTPUT_DIR = Path("task2_outputs")


SAMPLE_PREFERENCES = [
    {
        "profile": "North Indian casual dining in New Delhi",
        "preferred_cuisines": ["North Indian", "Mughlai"],
        "city": "New Delhi",
        "price_range": 2,
        "has_online_delivery": "Yes",
        "min_rating": 3.8,
    },
    {
        "profile": "Japanese premium dining in Makati City",
        "preferred_cuisines": ["Japanese", "Sushi"],
        "city": "Makati City",
        "price_range": 4,
        "has_table_booking": "Yes",
        "min_rating": 4.0,
    },
    {
        "profile": "Desserts and bakery options in Gurgaon",
        "preferred_cuisines": ["Desserts", "Bakery"],
        "city": "Gurgaon",
        "price_range": 2,
        "has_online_delivery": "Yes",
        "min_rating": 3.5,
    },
]


def split_cuisines(value: object) -> list[str]:
    if pd.isna(value):
        return ["Unknown"]
    cuisines = [item.strip() for item in str(value).split(",") if item.strip()]
    return cuisines or ["Unknown"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    text_columns = ["Restaurant Name", "City", "Locality", "Cuisines", "Currency"]
    for column in text_columns:
        cleaned[column] = cleaned[column].fillna("Unknown").astype(str)

    cleaned["Currency"] = (
        cleaned["Currency"]
        .str.replace("\ufffd\ufffd", "GBP", regex=False)
        .str.replace("\ufffd", "", regex=False)
    )
    cleaned["Cuisine List"] = cleaned["Cuisines"].apply(split_cuisines)
    cleaned["Primary Cuisine"] = cleaned["Cuisine List"].str[0]

    for column in ["Has Table booking", "Has Online delivery"]:
        cleaned[column] = cleaned[column].fillna("No").astype(str)

    numeric_defaults = {
        "Price range": cleaned["Price range"].median(),
        "Aggregate rating": 0,
        "Votes": 0,
        "Average Cost for two": cleaned["Average Cost for two"].median(),
    }
    for column, default in numeric_defaults.items():
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(default)

    cleaned["Log Votes"] = np.log1p(cleaned["Votes"].clip(lower=0))
    cleaned["Rating Quality"] = cleaned["Aggregate rating"].clip(0, 5) / 5
    max_log_votes = cleaned["Log Votes"].max() or 1
    cleaned["Vote Confidence"] = cleaned["Log Votes"] / max_log_votes
    return cleaned


def cuisine_similarity(row_cuisines: list[str], preferred: list[str]) -> float:
    if not preferred:
        return 0.0
    restaurant = {cuisine.lower() for cuisine in row_cuisines}
    wanted = {cuisine.lower() for cuisine in preferred}
    return len(restaurant & wanted) / len(wanted)


def yes_no_similarity(actual: str, desired: str | None) -> float:
    if desired is None:
        return 0.0
    return 1.0 if str(actual).lower() == str(desired).lower() else 0.0


def recommend_restaurants(
    df: pd.DataFrame,
    preferences: dict[str, object],
    top_n: int = 10,
) -> pd.DataFrame:
    preferred_cuisines = preferences.get("preferred_cuisines") or []
    preferred_city = preferences.get("city")
    preferred_price = preferences.get("price_range")
    preferred_delivery = preferences.get("has_online_delivery")
    preferred_booking = preferences.get("has_table_booking")
    min_rating = float(preferences.get("min_rating", 0))

    candidates = df[df["Aggregate rating"] >= min_rating].copy()
    if candidates.empty:
        candidates = df.copy()

    candidates["Cuisine Match"] = candidates["Cuisine List"].apply(
        lambda cuisines: cuisine_similarity(cuisines, preferred_cuisines)
    )
    candidates["City Match"] = (
        candidates["City"].str.lower() == str(preferred_city).lower()
    ).astype(float) if preferred_city else 0.0
    candidates["Price Match"] = (
        1 - (candidates["Price range"] - float(preferred_price)).abs() / 3
    ).clip(0, 1) if preferred_price else 0.0
    candidates["Delivery Match"] = candidates["Has Online delivery"].apply(
        lambda value: yes_no_similarity(value, preferred_delivery)
    )
    candidates["Booking Match"] = candidates["Has Table booking"].apply(
        lambda value: yes_no_similarity(value, preferred_booking)
    )

    weights = {
        "Cuisine Match": 0.35 if preferred_cuisines else 0,
        "City Match": 0.20 if preferred_city else 0,
        "Price Match": 0.15 if preferred_price else 0,
        "Delivery Match": 0.05 if preferred_delivery else 0,
        "Booking Match": 0.05 if preferred_booking else 0,
        "Rating Quality": 0.15,
        "Vote Confidence": 0.05,
    }
    total_weight = sum(weights.values()) or 1
    candidates["Recommendation Score"] = sum(
        candidates[column] * weight for column, weight in weights.items()
    ) / total_weight

    columns = [
        "Restaurant Name",
        "City",
        "Locality",
        "Cuisines",
        "Price range",
        "Aggregate rating",
        "Votes",
        "Has Online delivery",
        "Has Table booking",
        "Cuisine Match",
        "City Match",
        "Price Match",
        "Recommendation Score",
    ]
    return (
        candidates.sort_values(
            ["Recommendation Score", "Aggregate rating", "Votes"], ascending=False
        )
        .head(top_n)
        [columns]
        .reset_index(drop=True)
    )


def evaluate_recommendations(
    recommendations: pd.DataFrame, preferences: dict[str, object]
) -> dict[str, float | str]:
    preferred_city = preferences.get("city")
    preferred_price = preferences.get("price_range")
    delivery = preferences.get("has_online_delivery")
    booking = preferences.get("has_table_booking")

    result: dict[str, float | str] = {
        "Profile": str(preferences["profile"]),
        "Average Recommendation Score": recommendations["Recommendation Score"].mean(),
        "Average Rating": recommendations["Aggregate rating"].mean(),
        "Average Votes": recommendations["Votes"].mean(),
        "Cuisine Match Rate": (recommendations["Cuisine Match"] > 0).mean(),
    }
    if preferred_city:
        result["City Match Rate"] = (recommendations["City"] == preferred_city).mean()
    if preferred_price:
        result["Price Match Rate"] = (
            recommendations["Price range"] == preferred_price
        ).mean()
    if delivery:
        result["Delivery Match Rate"] = (
            recommendations["Has Online delivery"] == delivery
        ).mean()
    if booking:
        result["Booking Match Rate"] = (
            recommendations["Has Table booking"] == booking
        ).mean()
    return result


def write_report(
    path: Path,
    row_count: int,
    quality_summary: pd.DataFrame,
    recommendation_files: list[str],
) -> None:
    table_rows = [
        "| Profile | Avg Score | Avg Rating | Cuisine Match | City Match | Price Match |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in quality_summary.iterrows():
        city_match = row.get("City Match Rate", np.nan)
        price_match = row.get("Price Match Rate", np.nan)
        table_rows.append(
            f"| {row['Profile']} | {row['Average Recommendation Score']:.3f} | "
            f"{row['Average Rating']:.2f} | {row['Cuisine Match Rate']:.0%} | "
            f"{city_match:.0%} | {price_match:.0%} |"
        )

    report = f"""# Task 2: Restaurant Recommendation

## Objective
Create a content-based restaurant recommendation system based on user preferences.

## Dataset and Preprocessing
- Source file: `Dataset.csv`
- Rows processed: {row_count}
- Filled missing text values such as city, locality, cuisine, and currency.
- Parsed comma-separated cuisine strings into cuisine lists.
- Encoded preference criteria into comparable match features: cuisine, city, price range, online delivery, and table booking.
- Added quality signals from aggregate rating and vote confidence.

## Recommendation Criteria
The recommender accepts:
- Preferred cuisines
- City
- Price range
- Online delivery preference
- Table booking preference
- Minimum rating

## Content-Based Filtering Approach
Each restaurant is scored by similarity to the user's stated preferences. Cuisine match receives the highest weight, followed by city, price range, service preferences, rating quality, and vote confidence. Restaurants are ranked by the final recommendation score.

## Sample Preference Tests
{chr(10).join(table_rows)}

## Output Files
{chr(10).join(f"- `{name}`" for name in recommendation_files)}
- `sample_quality_summary.csv`

## Evaluation Notes
The top results generally match cuisine and city preferences when enough restaurants are available. Recommendation quality is strongest for common cuisines and large cities. Niche preferences may return fewer exact cuisine matches, so rating and vote confidence help keep the fallback recommendations useful.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = clean_data(pd.read_csv(DATA_PATH))

    recommendation_files: list[str] = []
    quality_rows = []
    for i, preferences in enumerate(SAMPLE_PREFERENCES, start=1):
        recommendations = recommend_restaurants(df, preferences)
        filename = f"sample_{i}_recommendations.csv"
        recommendations.to_csv(OUTPUT_DIR / filename, index=False)
        recommendation_files.append(filename)
        quality_rows.append(evaluate_recommendations(recommendations, preferences))

    quality_summary = pd.DataFrame(quality_rows)
    quality_summary.to_csv(OUTPUT_DIR / "sample_quality_summary.csv", index=False)
    write_report(
        OUTPUT_DIR / "TASK2_REPORT.md",
        row_count=len(df),
        quality_summary=quality_summary,
        recommendation_files=recommendation_files,
    )

    print("Task 2 complete")
    print(quality_summary.to_string(index=False))
    print(f"Report: {(OUTPUT_DIR / 'TASK2_REPORT.md').resolve()}")


if __name__ == "__main__":
    main()
