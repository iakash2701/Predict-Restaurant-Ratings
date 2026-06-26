"""
Task 1 - Predict Restaurant Ratings
Cognifyz Technologies Machine Learning Internship

This script builds a regression model to predict a restaurant's aggregate
rating from the non-target restaurant features in Dataset.csv.

It intentionally avoids target-leak columns such as Rating color and
Rating text because those are derived from the rating itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("Dataset.csv")
OUTPUT_DIR = Path("task1_outputs")
RANDOM_STATE = 42

TARGET = "Aggregate rating"
NUMERIC_FEATURES = [
    "Country Code",
    "Longitude",
    "Latitude",
    "Log Average Cost for two",
    "Price range",
    "Log Votes",
    "Cuisine Count",
]
BINARY_FEATURES = [
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
]
CATEGORICAL_FEATURES = ["City", "Currency", "Primary Cuisine"]
TOP_CATEGORY_LIMITS = {
    "City": 35,
    "Currency": 10,
    "Primary Cuisine": 35,
}


@dataclass
class FeatureSpec:
    top_categories: dict[str, list[str]]
    numeric_means: pd.Series
    feature_means: pd.Series
    feature_stds: pd.Series
    columns: list[str]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path.resolve()}")
    return pd.read_csv(path)


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned["Currency"] = (
        cleaned["Currency"]
        .fillna("Unknown")
        .astype(str)
        .str.replace("\ufffd\ufffd", "GBP", regex=False)
        .str.replace("\ufffd", "", regex=False)
    )
    cleaned["Cuisines"] = cleaned["Cuisines"].fillna("Unknown")
    cleaned["Cuisine Count"] = cleaned["Cuisines"].str.split(",").str.len()
    cleaned["Primary Cuisine"] = (
        cleaned["Cuisines"].str.split(",").str[0].str.strip().replace("", "Unknown")
    )

    for column in BINARY_FEATURES:
        cleaned[column] = cleaned[column].map({"Yes": 1, "No": 0}).fillna(0)

    cleaned["Log Votes"] = np.log1p(cleaned["Votes"].clip(lower=0))
    cleaned["Log Average Cost for two"] = np.log1p(
        cleaned["Average Cost for two"].clip(lower=0)
    )

    cleaned = cleaned.dropna(subset=[TARGET])

    # Rows with 0 votes are marked as 0.0 / Not rated in this dataset. For a
    # real rating model, train on restaurants that have received user votes.
    cleaned = cleaned[cleaned["Votes"] > 0].reset_index(drop=True)

    return cleaned


def train_test_split(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    test_count = int(round(len(df) * test_size))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return df.iloc[train_indices].reset_index(drop=True), df.iloc[test_indices].reset_index(
        drop=True
    )


def fit_feature_spec(train_df: pd.DataFrame) -> FeatureSpec:
    top_categories: dict[str, list[str]] = {}
    for column in CATEGORICAL_FEATURES:
        top_n = TOP_CATEGORY_LIMITS[column]
        values = (
            train_df[column]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
            .head(top_n)
            .index.tolist()
        )
        top_categories[column] = values

    numeric_means = train_df[NUMERIC_FEATURES].mean(numeric_only=True)
    raw_train = build_raw_features(train_df, top_categories, numeric_means)
    feature_means = raw_train.mean()
    feature_stds = raw_train.std(ddof=0).replace(0, 1)

    return FeatureSpec(
        top_categories=top_categories,
        numeric_means=numeric_means,
        feature_means=feature_means,
        feature_stds=feature_stds,
        columns=raw_train.columns.tolist(),
    )


def build_raw_features(
    df: pd.DataFrame,
    top_categories: dict[str, list[str]],
    numeric_means: pd.Series,
) -> pd.DataFrame:
    features = df[NUMERIC_FEATURES + BINARY_FEATURES].copy()
    features[NUMERIC_FEATURES] = features[NUMERIC_FEATURES].fillna(numeric_means)
    features[BINARY_FEATURES] = features[BINARY_FEATURES].fillna(0)

    categorical = pd.DataFrame(index=df.index)
    for column in CATEGORICAL_FEATURES:
        allowed = set(top_categories[column])
        values = df[column].fillna("Unknown").astype(str)
        categorical[column] = values.where(values.isin(allowed), "Other")

    encoded = pd.get_dummies(categorical, prefix=CATEGORICAL_FEATURES, dtype=float)
    combined = pd.concat([features.astype(float), encoded], axis=1)
    return combined


def transform_features(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    raw = build_raw_features(df, spec.top_categories, spec.numeric_means)
    raw = raw.reindex(columns=spec.columns, fill_value=0)
    return (raw - spec.feature_means) / spec.feature_stds


def add_intercept(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.shape[0]), x])


def fit_ordinary_least_squares(x_train: pd.DataFrame, y_train: pd.Series) -> np.ndarray:
    x_design = add_intercept(x_train.to_numpy())
    coefficients, *_ = np.linalg.lstsq(x_design, y_train.to_numpy(), rcond=None)
    return coefficients


def fit_ridge_regression(
    x_train: pd.DataFrame, y_train: pd.Series, alpha: float = 10.0
) -> np.ndarray:
    x_design = add_intercept(x_train.to_numpy())
    penalty = np.eye(x_design.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(
        x_design.T @ x_design + alpha * penalty, x_design.T @ y_train.to_numpy()
    )


def predict(x: pd.DataFrame, coefficients: np.ndarray) -> np.ndarray:
    return add_intercept(x.to_numpy()) @ coefficients


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    actual = y_true.to_numpy()
    residuals = actual - y_pred
    mse = float(np.mean(residuals**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    total_variance = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1 - float(np.sum(residuals**2)) / total_variance
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def build_feature_importance(
    coefficients: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    coef = coefficients[1:]
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coef,
            "absolute_importance": np.abs(coef),
            "direction": np.where(coef >= 0, "positive", "negative"),
        }
    )
    return importance.sort_values("absolute_importance", ascending=False).reset_index(
        drop=True
    )


def write_feature_importance_svg(importance: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    chart = importance.head(top_n).iloc[::-1].reset_index(drop=True)
    width = 1000
    height = 520
    margin_left = 330
    margin_right = 80
    margin_top = 50
    bar_height = 22
    gap = 10
    max_value = chart["absolute_importance"].max()
    usable_width = width - margin_left - margin_right

    rows = []
    for i, row in chart.iterrows():
        y = margin_top + i * (bar_height + gap)
        bar_width = 0 if max_value == 0 else (row["absolute_importance"] / max_value) * usable_width
        color = "#2f6f6d" if row["coefficient"] >= 0 else "#b24a3b"
        rows.append(
            f'<text x="{margin_left - 14}" y="{y + 16}" text-anchor="end" '
            f'font-size="13" fill="#202124">{escape(row["feature"])}</text>'
        )
        rows.append(
            f'<rect x="{margin_left}" y="{y}" width="{bar_width:.2f}" '
            f'height="{bar_height}" rx="3" fill="{color}" />'
        )
        rows.append(
            f'<text x="{margin_left + bar_width + 8:.2f}" y="{y + 16}" '
            f'font-size="12" fill="#202124">{row["coefficient"]:.3f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{margin_left}" y="28" font-size="20" font-weight="700" fill="#202124">Top Feature Influences for Restaurant Rating</text>
  <text x="{margin_left}" y="{height - 24}" font-size="12" fill="#5f6368">Positive coefficients increase predicted rating; negative coefficients reduce it. Coefficients use standardized features.</text>
  {''.join(rows)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def format_metrics_table(metrics: pd.DataFrame) -> str:
    rows = ["| Model | MSE | RMSE | MAE | R2 |", "| --- | ---: | ---: | ---: | ---: |"]
    for _, row in metrics.iterrows():
        rows.append(
            f"| {row['Model']} | {row['MSE']:.4f} | {row['RMSE']:.4f} | "
            f"{row['MAE']:.4f} | {row['R2']:.4f} |"
        )
    return "\n".join(rows)


def write_report(
    path: Path,
    original_rows: int,
    cleaned_rows: int,
    train_rows: int,
    test_rows: int,
    metrics: pd.DataFrame,
    best_model: str,
    importance: pd.DataFrame,
) -> None:
    top_features = importance.head(10)
    feature_lines = [
        f"- {row.feature}: coefficient {row.coefficient:.3f} ({row.direction})"
        for row in top_features.itertuples(index=False)
    ]

    positive = importance[importance["coefficient"] > 0].head(5)
    negative = importance[importance["coefficient"] < 0].head(5)
    positive_text = ", ".join(positive["feature"].tolist())
    negative_text = ", ".join(negative["feature"].tolist())

    report = f"""# Task 1: Predict Restaurant Ratings

## Objective
Build a machine learning regression model to predict the aggregate rating of a restaurant based on the other available restaurant features.

## Dataset
- Source file: `Dataset.csv`
- Original rows: {original_rows}
- Rows used for modelling: {cleaned_rows}
- Training rows: {train_rows}
- Testing rows: {test_rows}

Rows with zero votes were excluded because this dataset records them as `0.0` / not rated, which is different from a real customer rating. The model therefore learns from restaurants that have received votes.

## Preprocessing
- Filled missing cuisine values with `Unknown`.
- Created `Primary Cuisine`, `Cuisine Count`, `Log Votes`, and `Log Average Cost for two`.
- Encoded Yes/No service columns as binary values.
- One-hot encoded frequent `City`, `Currency`, and `Primary Cuisine` values, grouping rare categories as `Other`.
- Excluded target-leak columns: `Rating color` and `Rating text`.
- Split the data into 80% training and 20% testing sets.

## Model Performance
{format_metrics_table(metrics)}

Best model by R2 score: **{best_model}**.

## Influential Features
The strongest standardized feature effects were:

{chr(10).join(feature_lines)}

Overall, the most positive signals were {positive_text}. The most negative signals were {negative_text}. Because the features are standardized, larger absolute coefficient values indicate stronger influence on the prediction.

## Output Files
- `model_metrics.csv`: regression metrics for baseline, ordinary linear regression, and ridge regression.
- `feature_importance.csv`: standardized ridge coefficients sorted by absolute importance.
- `feature_importance.svg`: chart of the top feature influences.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)
    cleaned = clean_and_engineer(df)
    train_df, test_df = train_test_split(cleaned)

    spec = fit_feature_spec(train_df)
    x_train = transform_features(train_df, spec)
    x_test = transform_features(test_df, spec)
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    baseline_pred = np.full(len(y_test), y_train.mean())
    ols_coefficients = fit_ordinary_least_squares(x_train, y_train)
    ridge_coefficients = fit_ridge_regression(x_train, y_train, alpha=10.0)

    predictions = {
        "Baseline Mean": baseline_pred,
        "Ordinary Linear Regression": predict(x_test, ols_coefficients),
        "Ridge Regression": predict(x_test, ridge_coefficients),
    }

    metrics = pd.DataFrame(
        [{"Model": name, **regression_metrics(y_test, pred)} for name, pred in predictions.items()]
    )
    metrics = metrics.sort_values("R2", ascending=False).reset_index(drop=True)
    best_model = metrics.iloc[0]["Model"]

    importance = build_feature_importance(ridge_coefficients, spec.columns)

    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    write_feature_importance_svg(importance, OUTPUT_DIR / "feature_importance.svg")
    write_report(
        OUTPUT_DIR / "TASK1_REPORT.md",
        original_rows=len(df),
        cleaned_rows=len(cleaned),
        train_rows=len(train_df),
        test_rows=len(test_df),
        metrics=metrics,
        best_model=best_model,
        importance=importance,
    )

    print("Task 1 complete")
    print(f"Rows used: {len(cleaned)}")
    print(metrics.to_string(index=False))
    print(f"Report: {(OUTPUT_DIR / 'TASK1_REPORT.md').resolve()}")
    print(f"Feature chart: {(OUTPUT_DIR / 'feature_importance.svg').resolve()}")


if __name__ == "__main__":
    main()
