# Task 4: Location-based Analysis

## Objective
Perform a geographical analysis of restaurants in the dataset.

## Dataset
- Total rows: 9551
- Rows with usable latitude/longitude: 9054

## City Concentration
Top cities by restaurant count:

| City | Restaurant_Count | Average_Rating | Median_Price_Range | Top_Cuisine |
| --- | --- | --- | --- | --- |
| New Delhi | 5473 | 2.44 | 1.00 | North Indian |
| Gurgaon | 1118 | 2.65 | 2.00 | North Indian |
| Noida | 1080 | 2.04 | 1.00 | North Indian |
| Faridabad | 251 | 1.87 | 1.00 | North Indian |
| Ghaziabad | 25 | 2.85 | 2.00 | North Indian |
| Bhubaneshwar | 21 | 3.98 | 2.00 | Cafe |
| Lucknow | 21 | 4.20 | 3.00 | Cafe |
| Guwahati | 21 | 4.19 | 2.00 | Cafe |
| Ahmedabad | 21 | 4.16 | 3.00 | North Indian |
| Amritsar | 21 | 3.69 | 2.00 | North Indian |

## Highest-Rated Larger Cities
Cities with at least 20 restaurants, ranked by average rating:

| City | Restaurant_Count | Average_Rating | Top_Cuisine |
| --- | --- | --- | --- |
| London | 20 | 4.54 | Indian |
| Orlando | 20 | 4.47 | American |
| Tampa Bay | 20 | 4.41 | American |
| Rest of Hawaii | 20 | 4.41 | American |
| Bangalore | 20 | 4.38 | Continental |

## Dense Localities
Top localities by restaurant count:

| City | Locality | Restaurant_Count | Average_Rating | Top_Cuisine |
| --- | --- | --- | --- | --- |
| New Delhi | Connaught Place | 122 | 3.69 | North Indian |
| New Delhi | Rajouri Garden | 99 | 3.59 | North Indian |
| New Delhi | Shahdara | 87 | 1.41 | North Indian |
| New Delhi | Defence Colony | 86 | 3.21 | North Indian |
| New Delhi | Pitampura | 85 | 2.87 | North Indian |
| New Delhi | Mayur Vihar Phase 1 | 84 | 2.03 | North Indian |
| New Delhi | Malviya Nagar | 84 | 3.42 | North Indian |
| New Delhi | Rajinder Nagar | 81 | 2.94 | North Indian |
| New Delhi | Safdarjung | 80 | 2.80 | North Indian |
| New Delhi | Satyaniketan | 79 | 3.48 | Cafe |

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
