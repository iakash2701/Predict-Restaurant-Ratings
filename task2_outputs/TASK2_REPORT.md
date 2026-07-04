# Task 2: Restaurant Recommendation

## Objective
Create a content-based restaurant recommendation system based on user preferences.

## Dataset and Preprocessing
- Source file: `Dataset.csv`
- Rows processed: 9551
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
| Profile | Avg Score | Avg Rating | Cuisine Match | City Match | Price Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| North Indian casual dining in New Delhi | 0.948 | 4.10 | 100% | 100% | 100% |
| Japanese premium dining in Makati City | 0.711 | 4.49 | 100% | 20% | 60% |
| Desserts and bakery options in Gurgaon | 0.929 | 3.76 | 100% | 100% | 90% |

## Output Files
- `sample_1_recommendations.csv`
- `sample_2_recommendations.csv`
- `sample_3_recommendations.csv`
- `sample_quality_summary.csv`

## Evaluation Notes
The top results generally match cuisine and city preferences when enough restaurants are available. Recommendation quality is strongest for common cuisines and large cities. Niche preferences may return fewer exact cuisine matches, so rating and vote confidence help keep the fallback recommendations useful.
