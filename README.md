# House Price Prediction: Optimized ML Pipeline

## 📌 Project Overview
This repository contains a high-performance Machine Learning pipeline designed to predict residential real estate prices. Using a dataset of 545 properties, we developed a robust regression model that balances complex feature interactions with model generalizability.

The project demonstrates a professional-grade approach to:
* **Automated Preprocessing:** Handling mixed data types via `scikit-learn` Pipelines.
* **Iterative Optimization:** A data-driven journey from a baseline model to a highly tuned "Golden" configuration.
* **Feature Engineering:** Deriving structural insights like "Spaciousness" to improve predictive power.

## 🚀 Final Performance Metrics
Through rigorous testing and feature pruning, the final **Gradient Boosting** model achieved:

| Metric | Result |
| :--- | :--- |
| **R-Squared ($R^2$)** | **0.6642** |
| **Mean Absolute Error (MAE)** | **$959,718.20** |
| **Root Mean Squared Error (RMSE)** | **$1,302,816.41** |

---

## 🛠️ The "Golden" Architecture
The final script (`house_price_model.py`) implements the following logic:

### 1. Feature Engineering (Occam's Razor)
We discovered that adding too many synthetic features (like "Luxury Scores") caused overfitting on a small dataset. The final model uses a lean approach:
* **`area_per_bedroom`**: Captures the geometric "spaciousness" of a home, which was identified as a top-tier price driver.
* **Feature Pruning**: Removed low-impact variables (e.g., `furnishingstatus`, `basement`) identified via feature importance plots to reduce noise.

### 2. Robust Pipeline
We utilized a `ColumnTransformer` to ensure zero data leakage:
* **Numerical:** Scaled using `StandardScaler`.
* **Categorical:** Encoded using `OneHotEncoder(drop='first')` to prevent the dummy variable trap.

### 3. Hyperparameter Tuning
Optimized using a 5-fold Cross-Validated Grid Search:
* `learning_rate`: 0.05
* `max_depth`: 4
* `n_estimators`: 100
* `subsample`: 0.7

---

## 📈 Visual Insights
The pipeline generates two critical diagnostic plots:
* **Actual vs. Predicted**: Shows the model's alignment with ground truth.
* **Feature Importances**: Ranks which property attributes (Area, Bathrooms, Stories) dictate the price.




---

## 💻 Installation & Usage

### Prerequisites
* Python 3.10+
* Virtual Environment (recommended)

### Setup
1. Clone the repository and navigate to the directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt