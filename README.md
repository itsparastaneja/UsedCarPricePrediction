# Used Car Price Predictor 🚗

A machine learning project that predicts the resale price of a used car in India based on details like brand, model, age, mileage, transmission, and fuel type. It also includes a simple, standalone web UI where you can enter a car's details and get an instant price estimate.

## What's in here

- **`project1.py`** – the main ML pipeline: loads the data, cleans it, trains 16 different regression models, compares them, and generates visualizations.
- **`used_cars_dataset.csv`** – ~15,000 used car listings with brand, model, year, age, kilometers driven, transmission, owner, fuel type, and asking price.
- **`app.html`** – a self-contained web page with a price prediction form. It doesn't call the trained Python model directly — it runs its own lightweight rule-based pricing formula in JavaScript (brand base price × age/mileage/transmission/fuel adjustments), so it works instantly in any browser without a backend. Think of it as a quick, presentable demo of what the model's output *feels* like, rather than a live inference endpoint.

## The approach

1. **Clean the data** — drop `PostedDate` and `Owner` (not used for training), remove rows with missing values.
2. **Encode categoricals** — `Brand`, `model`, `Transmission`, and `FuelType` are label-encoded.
3. **Split** — 80/20 train-test split (`random_state=42` for reproducibility).
4. **Scale where it matters** — SVR, KNN, and the neural net get standardized features; tree-based and boosting models use the raw encoded features.
5. **Train a wide sweep of models**, grouped by family:
   - **Linear**: Linear Regression, Ridge, Lasso, ElasticNet
   - **Trees**: Decision Tree, Random Forest, Extra Trees, Gradient Boosting
   - **Boosting**: XGBoost, LightGBM, CatBoost
   - **Distance/scaling-based**: SVR, KNN, MLP (neural network)
   - **Ensembles**: a Voting Regressor and a Stacking Regressor (RF + XGBoost + LightGBM + CatBoost, stacked with a Ridge meta-model)
6. **Evaluate** every model on R², MAE, and RMSE on the held-out test set, plus 3-fold cross-validation for a sanity check on stability.
7. **Visualize** — a bar chart ranking the top 10 models by R², actual-vs-predicted scatter plots for the top 2 models, and a feature importance chart from Random Forest.
8. **Optional hyperparameter tuning** — a `GridSearchCV` sweep for XGBoost is included but turned off by default (`RUN_TUNING = False`) since it takes a few minutes to run.

## Getting started

**Requirements:**
```bash
pip install pandas numpy matplotlib scikit-learn xgboost lightgbm catboost
```

**Run it:**
```bash
python project1.py
```

Make sure `used_cars_dataset.csv` is in the same folder as the script — it's loaded with a relative path.

**Try the demo UI:**
Just open `app.html` in any browser. No server needed — fill in the form and hit predict.

## What's next

- Wire `app.html` up to the actual trained model (e.g., serve it via a Flask/FastAPI endpoint) instead of the rule-based JS formula, so the demo reflects real predictions.
- Turn on `RUN_TUNING` and expand the grid search to more models beyond XGBoost.
- Add more feature engineering (e.g., brand-segment tiers, regional price trends) to see if it moves the needle on R².
- Package the best model with `joblib`/`pickle` for reuse without retraining.

---
Built as part of my AI/ML learning — feedback and suggestions welcome.
