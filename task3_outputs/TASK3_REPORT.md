# Task 3: Cuisine Classification

## Objective
Classify restaurants by their primary cuisine.

## Preprocessing
- Missing city, locality, and currency values were filled.
- The first cuisine in the cuisine list was used as the primary cuisine.
- The top 12 cuisines were kept as separate classes; the rest were grouped as `Other`.
- Categorical model tokens were created from location, price, rating, vote, and service columns.
- The data was split into 80% training and 20% testing using stratified sampling.

## Model
A categorical Naive Bayes classifier was used because most useful signals in this dataset are categorical: city, locality, price range, delivery, table booking, and rating bucket.

## Dataset Split
- Total rows: 9551
- Training rows: 7643
- Testing rows: 1908

## Evaluation
| Metric | Value |
| --- | ---: |
| Accuracy | 0.3145 |
| Macro Precision | 0.1867 |
| Macro Recall | 0.2251 |
| Macro F1 | 0.1740 |
| Weighted Precision | 0.3206 |
| Weighted Recall | 0.3145 |
| Weighted F1 | 0.2810 |

## Class-wise Performance
- North Indian: precision 0.41, recall 0.63, support 598
- Other: precision 0.54, recall 0.18, support 414
- Chinese: precision 0.19, recall 0.06, support 171
- Fast Food: precision 0.10, recall 0.10, support 134
- Bakery: precision 0.15, recall 0.16, support 124
- Cafe: precision 0.35, recall 0.21, support 123
- American: precision 0.25, recall 0.38, support 56
- South Indian: precision 0.00, recall 0.00, support 52
- Mithai: precision 0.17, recall 0.55, support 49
- Continental: precision 0.15, recall 0.60, support 47
- Italian: precision 0.00, recall 0.00, support 47
- Street Food: precision 0.12, recall 0.06, support 47
- Pizza: precision 0.00, recall 0.00, support 46

## Observation
The model performs better for common cuisines like North Indian and for cuisines strongly connected to specific locations. The weakest recall classes were Italian, South Indian, Pizza, Chinese, Street Food, mainly because the dataset is imbalanced and several cuisines share similar price and location patterns.

## Output Files
- `classification_summary.csv`
- `classification_report_by_cuisine.csv`
- `sample_predictions.csv`
