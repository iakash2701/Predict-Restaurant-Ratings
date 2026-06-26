# Task 1: Predict Restaurant Ratings

## Objective
Build a machine learning regression model to predict the aggregate rating of a restaurant based on the other available restaurant features.

## Dataset
- Source file: `Dataset.csv`
- Original rows: 9551
- Rows used for modelling: 8457
- Training rows: 6766
- Testing rows: 1691

Rows with zero votes were excluded because this dataset records them as `0.0` / not rated, which is different from a real customer rating. The model therefore learns from restaurants that have received votes.

## Preprocessing
- Filled missing cuisine values with `Unknown`.
- Created `Primary Cuisine`, `Cuisine Count`, `Log Votes`, and `Log Average Cost for two`.
- Encoded Yes/No service columns as binary values.
- One-hot encoded frequent `City`, `Currency`, and `Primary Cuisine` values, grouping rare categories as `Other`.
- Excluded target-leak columns: `Rating color` and `Rating text`.
- Split the data into 80% training and 20% testing sets.

## Model Performance
| Model | MSE | RMSE | MAE | R2 |
| --- | ---: | ---: | ---: | ---: |
| Ridge Regression | 0.6128 | 0.7828 | 0.6335 | 0.6086 |
| Ordinary Linear Regression | 0.6128 | 0.7828 | 0.6337 | 0.6086 |
| Baseline Mean | 1.5662 | 1.2515 | 0.8710 | -0.0004 |

Best model by R2 score: **Ridge Regression**.

## Influential Features
The strongest standardized feature effects were:

- Log Votes: coefficient 0.968 (positive)
- Country Code: coefficient -0.225 (negative)
- Currency_Indian Rupees(Rs.): coefficient -0.158 (negative)
- Currency_Brazilian Real(R$): coefficient 0.108 (positive)
- Currency_NewZealand($): coefficient 0.083 (positive)
- Latitude: coefficient 0.079 (positive)
- Currency_Pounds(GBP): coefficient 0.072 (positive)
- Currency_Dollar($): coefficient 0.071 (positive)
- Currency_Rand(R): coefficient 0.065 (positive)
- City_Ankara: coefficient 0.057 (positive)

Overall, the most positive signals were Log Votes, Currency_Brazilian Real(R$), Currency_NewZealand($), Latitude, Currency_Pounds(GBP). The most negative signals were Country Code, Currency_Indian Rupees(Rs.), City_Noida, Primary Cuisine_American, Has Table booking. Because the features are standardized, larger absolute coefficient values indicate stronger influence on the prediction.

## Output Files
- `model_metrics.csv`: regression metrics for baseline, ordinary linear regression, and ridge regression.
- `feature_importance.csv`: standardized ridge coefficients sorted by absolute importance.
- `feature_importance.svg`: chart of the top feature influences.
