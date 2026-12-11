# Used Car Price Prediction — Multiple Linear Regression

Predicting the price of a used car (INR) from its characteristics using multiple linear regression.

## Data

`cars.csv` — 100 car listings, 13 columns: brand, model, year, kilometers driven, fuel type, transmission, owner type, mileage (km/l), engine (cc), power (bhp), seats, and the target `Price`.

## Approach

- **Split:** 80/20 train/test (`random_state=12`)
- **Encoding:**
  - Binary mapping for `Fuel_Type` and `Transmission`
  - One-hot encoding for `Brand`
  - Ordinal encoding for `Owner_Type` (First < Second < Third)
- **EDA:** correlation analysis; the strongest correlates of price are `Power` (0.85), `Engine` (0.71), `Transmission` (0.68), and `Mileage` (−0.64)
- **Modeling:**
  - Baseline `LinearRegression` (scikit-learn)
  - Standardized features to compare coefficients
  - `statsmodels` OLS with p-value–based feature selection (p < 0.05 and p < 0.25)

## Results

| Model | Features | R² | Adj. R² | F-statistic |
|---|---|---|---|---|
| All features | 21 | 0.959 | 0.945 | 68.35 |
| p < 0.05 | 12 | 0.951 | 0.943 | 109.4 |
| **p < 0.25 (selected)** | 14 | 0.955 | **0.945** | 98.58 |

Baseline RMSE: **~210K INR** (train) / **~258K INR** (test).

The selected model keeps the same Adj. R² as the full model while using fewer features and achieving a much higher F-statistic.

**Key price drivers:** engine power, premium brands (Mercedes, BMW, Audi), and automatic transmission push the price up. Higher fuel consumption figures (mileage), more kilometers driven, and petrol fuel type push it down.

## Tech Stack

Python · pandas · NumPy · scikit-learn · statsmodels · Plotly · Matplotlib
