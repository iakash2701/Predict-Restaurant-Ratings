"""
Task 3: Cuisine Classification

Predicts the primary cuisine of a restaurant using a simple categorical
Naive Bayes classifier built with pandas and NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("Dataset.csv")
OUTPUT_DIR = Path("task3_outputs")
RANDOM_STATE = 42
TOP_CLASSES = 12

SERVICE_COLUMNS = [
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
]


@dataclass
class TokenSpec:
    top_values: dict[str, set[str]]
    cost_edges: np.ndarray
    vote_edges: np.ndarray


@dataclass
class NaiveBayesModel:
    classes: np.ndarray
    token_index: dict[str, int]
    log_priors: np.ndarray
    log_token_probs: np.ndarray


def primary_cuisine(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    items = [item.strip() for item in str(value).split(",") if item.strip()]
    return items[0] if items else "Unknown"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in ["City", "Locality", "Currency"]:
        df[column] = df[column].fillna("Unknown").astype(str)

    df["Currency"] = (
        df["Currency"]
        .str.replace("\ufffd\ufffd", "GBP", regex=False)
        .str.replace("\ufffd", "", regex=False)
    )
    df["Primary Cuisine"] = df["Cuisines"].apply(primary_cuisine)

    top = df["Primary Cuisine"].value_counts().head(TOP_CLASSES).index
    df["Cuisine Class"] = df["Primary Cuisine"].where(
        df["Primary Cuisine"].isin(top), "Other"
    )

    for column in SERVICE_COLUMNS:
        df[column] = df[column].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    for column in ["Average Cost for two", "Votes", "Aggregate rating", "Price range"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Average Cost for two"] = df["Average Cost for two"].fillna(
        df["Average Cost for two"].median()
    )
    df["Votes"] = df["Votes"].fillna(0)
    df["Aggregate rating"] = df["Aggregate rating"].fillna(0)
    df["Price range"] = df["Price range"].fillna(df["Price range"].median())
    return df.reset_index(drop=True)


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    train_parts, test_parts = [], []

    for _, group in df.groupby("Cuisine Class"):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        test_count = max(1, round(len(indices) * 0.2))
        test_parts.append(df.loc[indices[:test_count]])
        train_parts.append(df.loc[indices[test_count:]])

    train = pd.concat(train_parts).sample(frac=1, random_state=RANDOM_STATE)
    test = pd.concat(test_parts).sample(frac=1, random_state=RANDOM_STATE)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_token_spec(train_df: pd.DataFrame) -> TokenSpec:
    return TokenSpec(
        top_values={
            "City": set(train_df["City"].value_counts().head(80).index.astype(str)),
            "Locality": set(train_df["Locality"].value_counts().head(250).index.astype(str)),
            "Currency": set(train_df["Currency"].value_counts().head(12).index.astype(str)),
        },
        cost_edges=np.quantile(train_df["Average Cost for two"], [0, 0.25, 0.5, 0.75, 1]),
        vote_edges=np.quantile(train_df["Votes"], [0, 0.25, 0.5, 0.75, 1]),
    )


def bucket(value: float, edges: np.ndarray) -> str:
    edges = np.unique(edges)
    if len(edges) <= 1:
        return "0"
    return str(np.searchsorted(edges[1:-1], value, side="right"))


def capped(column: str, value: object, spec: TokenSpec) -> str:
    value = str(value)
    return value if value in spec.top_values[column] else "Other"


def rating_bucket(rating: float) -> str:
    if rating == 0:
        return "unrated"
    if rating < 3:
        return "low"
    if rating < 4:
        return "good"
    return "excellent"


def make_tokens(row: pd.Series, spec: TokenSpec) -> list[str]:
    return [
        f"city={capped('City', row['City'], spec)}",
        f"locality={capped('Locality', row['Locality'], spec)}",
        f"country={int(row['Country Code'])}",
        f"currency={capped('Currency', row['Currency'], spec)}",
        f"price={int(row['Price range'])}",
        f"table={row['Has Table booking']}",
        f"online={row['Has Online delivery']}",
        f"delivering={row['Is delivering now']}",
        f"menu={row['Switch to order menu']}",
        f"rating={rating_bucket(float(row['Aggregate rating']))}",
        f"cost={bucket(float(row['Average Cost for two']), spec.cost_edges)}",
        f"votes={bucket(float(row['Votes']), spec.vote_edges)}",
    ]


def train_model(train_df: pd.DataFrame) -> tuple[NaiveBayesModel, TokenSpec]:
    spec = fit_token_spec(train_df)
    classes = np.array(sorted(train_df["Cuisine Class"].unique()))
    class_index = {name: i for i, name in enumerate(classes)}

    token_rows = [make_tokens(row, spec) for _, row in train_df.iterrows()]
    tokens = sorted({token for row in token_rows for token in row})
    token_index = {token: i for i, token in enumerate(tokens)}

    counts = np.ones((len(classes), len(tokens)))
    class_counts = np.zeros(len(classes))

    for row_tokens, cuisine_class in zip(token_rows, train_df["Cuisine Class"]):
        ci = class_index[cuisine_class]
        class_counts[ci] += 1
        for token in row_tokens:
            counts[ci, token_index[token]] += 1

    return (
        NaiveBayesModel(
            classes=classes,
            token_index=token_index,
            log_priors=np.log(class_counts / class_counts.sum()),
            log_token_probs=np.log(counts / counts.sum(axis=1, keepdims=True)),
        ),
        spec,
    )


def predict(model: NaiveBayesModel, spec: TokenSpec, df: pd.DataFrame) -> np.ndarray:
    predictions = []
    for _, row in df.iterrows():
        scores = model.log_priors.copy()
        for token in make_tokens(row, spec):
            index = model.token_index.get(token)
            if index is not None:
                scores += model.log_token_probs[:, index]
        predictions.append(model.classes[int(np.argmax(scores))])
    return np.array(predictions)


def classification_report(y_true: pd.Series, y_pred: np.ndarray) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    actual = y_true.to_numpy()

    for cuisine_class in sorted(y_true.unique()):
        tp = np.sum((actual == cuisine_class) & (y_pred == cuisine_class))
        fp = np.sum((actual != cuisine_class) & (y_pred == cuisine_class))
        fn = np.sum((actual == cuisine_class) & (y_pred != cuisine_class))
        support = np.sum(actual == cuisine_class)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        rows.append(
            {
                "Cuisine Class": cuisine_class,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Support": support,
            }
        )

    report = pd.DataFrame(rows)
    weighted = report[["Precision", "Recall", "F1"]].multiply(report["Support"], axis=0).sum()
    weighted = weighted / report["Support"].sum()
    summary = {
        "Accuracy": float(np.mean(actual == y_pred)),
        "Macro Precision": float(report["Precision"].mean()),
        "Macro Recall": float(report["Recall"].mean()),
        "Macro F1": float(report["F1"].mean()),
        "Weighted Precision": float(weighted["Precision"]),
        "Weighted Recall": float(weighted["Recall"]),
        "Weighted F1": float(weighted["F1"]),
    }
    return report, summary


def write_report(
    path: Path,
    total_rows: int,
    train_rows: int,
    test_rows: int,
    summary: dict[str, float],
    per_class: pd.DataFrame,
) -> None:
    metrics = "\n".join(
        ["| Metric | Value |", "| --- | ---: |"]
        + [f"| {name} | {value:.4f} |" for name, value in summary.items()]
    )
    class_lines = "\n".join(
        f"- {row['Cuisine Class']}: precision {row['Precision']:.2f}, "
        f"recall {row['Recall']:.2f}, support {int(row['Support'])}"
        for _, row in per_class.sort_values("Support", ascending=False).iterrows()
    )
    weak = ", ".join(per_class.sort_values("Recall").head(5)["Cuisine Class"])

    text = f"""# Task 3: Cuisine Classification

## Objective
Classify restaurants by their primary cuisine.

## Preprocessing
- Missing city, locality, and currency values were filled.
- The first cuisine in the cuisine list was used as the primary cuisine.
- The top {TOP_CLASSES} cuisines were kept as separate classes; the rest were grouped as `Other`.
- Categorical model tokens were created from location, price, rating, vote, and service columns.
- The data was split into 80% training and 20% testing using stratified sampling.

## Model
A categorical Naive Bayes classifier was used because most useful signals in this dataset are categorical: city, locality, price range, delivery, table booking, and rating bucket.

## Dataset Split
- Total rows: {total_rows}
- Training rows: {train_rows}
- Testing rows: {test_rows}

## Evaluation
{metrics}

## Class-wise Performance
{class_lines}

## Observation
The model performs better for common cuisines like North Indian and for cuisines strongly connected to specific locations. The weakest recall classes were {weak}, mainly because the dataset is imbalanced and several cuisines share similar price and location patterns.

## Output Files
- `classification_summary.csv`
- `classification_report_by_cuisine.csv`
- `sample_predictions.csv`
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = clean_data(pd.read_csv(DATA_PATH))
    train_df, test_df = stratified_split(df)

    model, spec = train_model(train_df)
    predictions = predict(model, spec, test_df)
    per_class, summary = classification_report(test_df["Cuisine Class"], predictions)

    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "classification_summary.csv", index=False)
    per_class.to_csv(OUTPUT_DIR / "classification_report_by_cuisine.csv", index=False)

    sample = test_df[
        ["Restaurant Name", "City", "Cuisines", "Price range", "Aggregate rating", "Votes"]
    ].copy()
    sample["Actual Cuisine Class"] = test_df["Cuisine Class"]
    sample["Predicted Cuisine Class"] = predictions
    sample.head(30).to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)

    write_report(
        OUTPUT_DIR / "TASK3_REPORT.md",
        total_rows=len(df),
        train_rows=len(train_df),
        test_rows=len(test_df),
        summary=summary,
        per_class=per_class,
    )

    print("Task 3 complete")
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Report: {(OUTPUT_DIR / 'TASK3_REPORT.md').resolve()}")


if __name__ == "__main__":
    main()
