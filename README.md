# House Price Prediction – Turkey Apartment Listings

A machine learning project that predicts apartment prices in Turkey from listing features
such as location, gross area, number of rooms and building age.

## Project Overview

| | |
|---|---|
| **Task** | Regression (predicting a numerical value: price) |
| **Dataset** | 119,883 apartment listings, 32 cities, 407 districts, 3,284 neighborhoods |
| **Best Model** | Gradient Boosting (HistGradientBoostingRegressor) |
| **Test Performance** | R² = 0.787, MAPE = 18.0% |

## Workflow

1. **Data Exploration:** Dataset shape, data types, missing values, descriptive statistics.
2. **Visualization:** Price distribution, area vs price, median price by city, price by rooms and building age, correlation heatmap.
3. **Data Cleaning:**
   - Dropped unnecessary columns (`Unnamed: 0`, `Property Type`)
   - Removed 3,318 duplicate records
   - Removed unrealistic values (e.g. 1000 m² apartments, 99-floor buildings)
   - Converted building age ranges to numerical values
   - Filled missing values (`Unknown` for categorical, most frequent value for numerical)
4. **Preprocessing:**
   - 80% training / 20% testing split
   - Log-transformed target variable to reduce skewness
   - `StandardScaler` for numerical, `OneHotEncoder` for categorical and `TargetEncoder` for high-cardinality features (district, neighborhood)
5. **Model Training:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
6. **Evaluation:** R², MAE, RMSE, MAPE, actual vs predicted plot, error distribution and permutation feature importance.

## Results

| Model | R² | MAE (TL) | RMSE (TL) | MAPE (%) |
|---|---|---|---|---|
| Linear Regression | 0.7133 | 653,271 | 1,112,392 | 21.09 |
| Decision Tree | 0.7099 | 671,114 | 1,118,968 | 21.82 |
| Random Forest | 0.7813 | 563,688 | 971,396 | 18.21 |
| **Gradient Boosting** | **0.7869** | **560,574** | **958,970** | **17.99** |

![Model Comparison](images/model_comparison.png)

### Actual vs Predicted Price

![Actual vs Predicted](images/actual_vs_predicted.png)

- 38% of predictions are within 10% of the actual price
- 66% of predictions are within 20% of the actual price
- 83% of predictions are within 30% of the actual price

### Feature Importance

The most important features are **district, neighborhood, gross area, city and building age**.

![Feature Importance](images/feature_importance.png)

### Example: Same Apartment, Different Locations

Predicted prices for a 3-room, 120 m², 10-year-old apartment:

| Location | Predicted Price |
|---|---|
| İstanbul / Kadıköy | 9,641,316 TL |
| İzmir / Bornova | 3,053,699 TL |
| Ankara / Çankaya | 2,955,574 TL |
| Samsun / Atakum | 1,770,414 TL |

## Project Structure

```
HousePricePrediction/
├── House_Price_Prediction.ipynb    # Full code, outputs and visualizations
├── data/
│   └── dataset.csv                 # Dataset
├── models/
│   └── house_price_model.joblib    # Trained model pipeline
├── images/                         # Plots used in README
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/<your-username>/HousePricePrediction.git
cd HousePricePrediction
pip install -r requirements.txt
jupyter notebook House_Price_Prediction.ipynb
```

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
