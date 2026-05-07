

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Data preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Linear models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

# Tree-based models
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.ensemble import VotingRegressor, StackingRegressor

# Advanced boosting models
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# Other models
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

# 1. LOAD AND PREPROCESS DATA


print("="*60)
print("STEP 1: Loading and Preparing Data")
print("="*60)

# Load data
df = pd.read_csv('used_cars_dataset.csv')

# Drop unnecessary columns
df = df.drop(columns=['PostedDate', 'Owner'], errors='ignore')

# Drop rows with missing values
initial_rows = len(df)
df = df.dropna()
print(f"Dropped {initial_rows - len(df)} rows with missing values")
print(f"Remaining rows: {len(df)}")

# Encode categorical variables
label_cols = ['Brand', 'model', 'Transmission', 'FuelType']
le_dict = {}  # Store encoders for potential future use

for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f"Encoded {col}: {len(le.classes_)} unique values")


# 2. SPLIT DATA


X = df.drop('AskPrice', axis=1)
y = df['AskPrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale data for models that need it (SVR, KNN, MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. EVALUATION FUNCTION


def evaluate_model(name, model, X_train, X_test, y_train, y_test, scaled=False):
    """Train and evaluate a model, return metrics"""
    
    if scaled:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
    
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    
    # 3-fold cross-validation for robustness
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='r2')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
    except:
        cv_mean = None
        cv_std = None
    
    return {
        'name': name, 
        'r2': r2, 
        'mae': mae, 
        'rmse': rmse,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'predictions': pred
    }

# 
# 4. TRAIN ALL MODELS

print("\n" + "="*60)
print("STEP 2: Training Models")
print("="*60)

results = []

# ----- 1. BASELINE LINEAR MODELS -----
print("\n--- Training Linear Models ---")

results.append(evaluate_model("Linear Regression", LinearRegression(), 
                            X_train, X_test, y_train, y_test))

ridge = Ridge(alpha=1.0)
results.append(evaluate_model("Ridge Regression", ridge, 
                            X_train, X_test, y_train, y_test))

lasso = Lasso(alpha=0.001, max_iter=5000)
results.append(evaluate_model("Lasso Regression", lasso, 
                            X_train, X_test, y_train, y_test))

elastic = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)
results.append(evaluate_model("Elastic Net", elastic, 
                            X_train, X_test, y_train, y_test))

# ----- 2. TREE-BASED MODELS -----
print("\n--- Training Tree-Based Models ---")

dt = DecisionTreeRegressor(max_depth=15, min_samples_split=10, random_state=42)
results.append(evaluate_model("Decision Tree", dt, 
                            X_train, X_test, y_train, y_test))

rf = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
results.append(evaluate_model("Random Forest", rf, 
                            X_train, X_test, y_train, y_test))

et = ExtraTreesRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
results.append(evaluate_model("Extra Trees", et, 
                            X_train, X_test, y_train, y_test))

gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
results.append(evaluate_model("Gradient Boosting", gb, 
                            X_train, X_test, y_train, y_test))

# ----- 3. ADVANCED BOOSTING MODELS -----
print("\n--- Training Advanced Boosting Models ---")

xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                   subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0, n_jobs=-1)
results.append(evaluate_model("XGBoost", xgb, 
                            X_train, X_test, y_train, y_test))

lgbm = LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=7,
                     num_leaves=31, subsample=0.8, colsample_bytree=0.8, 
                     random_state=42, verbose=-1, n_jobs=-1)
results.append(evaluate_model("LightGBM", lgbm, 
                            X_train, X_test, y_train, y_test))

cat = CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6,
                        random_seed=42, verbose=0, thread_count=-1)
results.append(evaluate_model("CatBoost", cat, 
                            X_train, X_test, y_train, y_test))

# ----- 4. SCALING-DEPENDENT MODELS -----
print("\n--- Training Scaling-Dependent Models ---")

svr = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
results.append(evaluate_model("SVR", svr, 
                            X_train_scaled, X_test_scaled, y_train, y_test, scaled=True))

knn = KNeighborsRegressor(n_neighbors=10, weights='distance', n_jobs=-1)
results.append(evaluate_model("KNN", knn, 
                            X_train_scaled, X_test_scaled, y_train, y_test, scaled=True))

mlp = MLPRegressor(hidden_layer_sizes=(100, 50, 25), activation='relu',
                   solver='adam', max_iter=500, random_state=42, early_stopping=True,
                   validation_fraction=0.1, verbose=False)
results.append(evaluate_model("Neural Network", mlp, 
                            X_train_scaled, X_test_scaled, y_train, y_test, scaled=True))

# ----- 5. ENSEMBLE MODELS -----
print("\n--- Training Ensemble Models ---")

# Voting Regressor
voting_reg = VotingRegressor([
    ('rf', RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)),
    ('xgb', XGBRegressor(n_estimators=200, learning_rate=0.05, verbosity=0, random_state=42)),
    ('lgbm', LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42))
], n_jobs=-1)
results.append(evaluate_model("Voting Ensemble", voting_reg, 
                            X_train, X_test, y_train, y_test))

# Stacking Regressor
stacking_reg = StackingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)),
        ('xgb', XGBRegressor(n_estimators=200, learning_rate=0.05, verbosity=0, random_state=42)),
        ('lgbm', LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42)),
        ('cat', CatBoostRegressor(iterations=200, learning_rate=0.05, verbose=0, random_seed=42))
    ],
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    n_jobs=-1
)
results.append(evaluate_model("Stacking Ensemble", stacking_reg, 
                            X_train, X_test, y_train, y_test))

# ============================================
# 5. RESULTS COMPARISON
# ============================================

print("\n" + "="*60)
print("STEP 3: Model Performance Comparison")
print("="*60)

# Create results dataframe
results_df = pd.DataFrame([{
    'Model': r['name'],
    'R² Score': r['r2'],
    'MAE (₹)': r['mae'],
    'RMSE (₹)': r['rmse'],
    'CV R²': r['cv_mean'] if r['cv_mean'] else 0
} for r in results])

results_df = results_df.sort_values('R² Score', ascending=False)
results_df['MAE (₹)'] = results_df['MAE (₹)'].apply(lambda x: f"₹{x:,.0f}")
results_df['RMSE (₹)'] = results_df['RMSE (₹)'].apply(lambda x: f"₹{x:,.0f}")

print("\n", results_df.to_string(index=False))

# ============================================
# 6. VISUALIZATIONS
# ============================================

print("\n" + "="*60)
print("STEP 4: Generating Visualizations")
print("="*60)

# Get top 3 models
top_3 = results_df.head(3)['Model'].tolist()
print(f"\nTop 3 Models: {', '.join(top_3)}")

# Create comparison plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: R² Scores
ax1 = axes[0]
top_10_r2 = results_df.head(10)
bars = ax1.barh(top_10_r2['Model'], top_10_r2['R² Score'].astype(float), color='steelblue')
ax1.set_xlabel('R² Score')
ax1.set_title('Top 10 Models by R² Score')
ax1.invert_yaxis()
for bar, val in zip(bars, top_10_r2['R² Score'].astype(float)):
    ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}', va='center')

# Plot 2: Actual vs Predicted - Best Model
ax2 = axes[1]
best_model_name = results_df.iloc[0]['Model']
best_result = next(r for r in results if r['name'] == best_model_name)
ax2.scatter(y_test, best_result['predictions'], alpha=0.3, s=10, color='green')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_xlabel('Actual Price (₹)')
ax2.set_ylabel('Predicted Price (₹)')
ax2.set_title(f'Best Model: {best_model_name}\nR² = {best_result["r2"]:.4f}')
ax2.text(0.05, 0.95, f'MAE = ₹{best_result["mae"]:,.0f}', 
         transform=ax2.transAxes, verticalalignment='top')

# Plot 3: Second Best Model
ax3 = axes[2]
if len(results_df) > 1:
    second_best = results_df.iloc[1]['Model']
    second_result = next(r for r in results if r['name'] == second_best)
    ax3.scatter(y_test, second_result['predictions'], alpha=0.3, s=10, color='orange')
    ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax3.set_xlabel('Actual Price (₹)')
    ax3.set_ylabel('Predicted Price (₹)')
    ax3.set_title(f'Second Best: {second_best}\nR² = {second_result["r2"]:.4f}')
    ax3.text(0.05, 0.95, f'MAE = ₹{second_result["mae"]:,.0f}', 
             transform=ax3.transAxes, verticalalignment='top')

plt.tight_layout()
plt.show()

# ============================================
# 7. FEATURE IMPORTANCE (from Random Forest)
# ============================================

print("\n" + "="*60)
print("STEP 5: Feature Importance Analysis")
print("="*60)

# Train a Random Forest for feature importance if not already done
feature_importance_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
feature_importance_model.fit(X_train, y_train)

importances = feature_importance_model.feature_importances_
features = X.columns

fi_df = pd.DataFrame({'Feature': features, 'Importance': importances})
fi_df = fi_df.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(fi_df['Feature'][:10], fi_df['Importance'][:10], color='teal')
plt.xlabel('Importance Score')
plt.title('Top 10 Most Important Features')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\nTop 10 Feature Importances:")
for i, row in fi_df.head(10).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")

# ============================================
# 8. HYPERPARAMETER TUNING (Optional - can be slow)
# ============================================

print("\n" + "="*60)
print("STEP 6: Hyperparameter Tuning for Best Model")
print("="*60)

# Tune only if you want - set RUN_TUNING = True to enable
RUN_TUNING = False  # Set to True if you want to run tuning (takes time)

if RUN_TUNING:
    print("\nRunning Grid Search for XGBoost... (this may take a few minutes)")
    
    param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [5, 7],
        'learning_rate': [0.03, 0.05],
        'subsample': [0.8]
    }
    
    xgb_tuned = XGBRegressor(random_state=42, verbosity=0, n_jobs=-1)
    grid_search = GridSearchCV(xgb_tuned, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV R²: {grid_search.best_score_:.4f}")
    
    # Compare with untuned
    tuned_pred = grid_search.best_estimator_.predict(X_test)
    print(f"Tuned XGBoost Test R²: {r2_score(y_test, tuned_pred):.4f}")
    print(f"Improvement: {(r2_score(y_test, tuned_pred) - results_df[results_df['Model'] == 'XGBoost']['R² Score'].values[0]):.4f}")
else:
    print("\nSkipping hyperparameter tuning (set RUN_TUNING = True to enable)")
    print("Tuning takes 2-5 minutes but can improve R² by 2-5%")

# ============================================
# 9. FINAL SUMMARY
# ============================================

print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"\n✅ Total Models Trained: {len(results)}")
print(f"✅ Best Model: {best_model_name}")
print(f"✅ Best R² Score: {results_df.iloc[0]['R² Score']:.4f}")
print(f"✅ Best MAE: {results_df.iloc[0]['MAE (₹)']}")

# Recommend best simple model vs best ensemble
simple_best = results_df[~results_df['Model'].str.contains('Ensemble|Voting|Stacking')].iloc[0]
ensemble_best = results_df[results_df['Model'].str.contains('Ensemble|Voting|Stacking')]

print(f"\n📌 Recommendation:")
print(f"   - Best Single Model: {simple_best['Model']} (R² = {simple_best['R² Score']:.4f})")
if len(ensemble_best) > 0:
    print(f"   - Best Ensemble Model: {ensemble_best.iloc[0]['Model']} (R² = {ensemble_best.iloc[0]['R² Score']:.4f})")

print("\n" + "="*60)
print("✅ ANALYSIS COMPLETE!")
print("="*60)