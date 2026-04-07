import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    print("Loading data and keeping feature engineering lean...")
    df = pd.read_csv('Housing.csv')
    
    # Keeping only the most valuable engineered feature: Spaciousness
    df['area_per_bedroom'] = df['area'] / df['bedrooms']

    X = df.drop('price', axis=1)
    y = df['price']

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
        ])
    
    # REVERTED: No Log Transformation. Just straight to Gradient Boosting.
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', GradientBoostingRegressor(random_state=42))
    ])

    print("Running Grid Search to find the absolute sweet spot...")
    param_grid = {
        'model__n_estimators': [100, 150, 200],
        'model__learning_rate': [0.05, 0.075, 0.1],
        'model__max_depth': [3, 4],
        'model__subsample': [0.7, 0.8, 0.9]
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"Winning Parameters: {grid_search.best_params_}")

    y_pred = best_model.predict(X_test)

    print("\n--- Final Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test, y_pred):,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")
    print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")

if __name__ == "__main__":
    main()