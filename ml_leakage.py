import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

#  Set seed for reproducibility
np.random.seed(42)

#  Create synthetic dataset (50+ records)
n = 60

data = pd.DataFrame({
    "area_sqft": np.random.randint(500, 3000, n),
    "num_bedrooms": np.random.randint(1, 5, n),
    "age_years": np.random.randint(0, 30, n)
})

#  Create target (price in lakhs)
# price depends on area (+), bedrooms (+), age (-) + noise
data["price_lakhs"] = (
    data["area_sqft"] * 0.02 +
    data["num_bedrooms"] * 5 -
    data["age_years"] * 0.5 +
    np.random.normal(0, 5, n)
)

#  Features and target
X = data[["area_sqft", "num_bedrooms", "age_years"]]
y = data["price_lakhs"]


#  Train model
model = LinearRegression()
model.fit(X, y)
print("Intercept:", model.intercept_)

coefficients = pd.Series(model.coef_, index=X.columns)
print("\nCoefficients:")
print(coefficients)
# Predictions
y_pred = model.predict(X)

# Create comparison DataFrame
comparison = pd.DataFrame({
    "Actual": y,
    "Predicted": y_pred
})

print("\nFirst 5 Actual vs Predicted:")
print(comparison.head())

#Task 2 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

#  Predictions (already computed earlier, but just in case)
y_pred = model.predict(X)

#  Calculate metrics
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
r2 = r2_score(y, y_pred)

#  Print results
print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)

#  Explanation (as required in task)
# MAE shows the average absolute error in predictions (how far predictions are from actual values on average).
# RMSE penalizes larger errors more heavily, so it highlights if the model makes big mistakes.
# R² indicates how much variance in the target variable is explained by the model (closer to 1 is better).

#Task 3
import matplotlib.pyplot as plt

#  Compute residuals
residuals = y - y_pred

#  Plot histogram
plt.figure()
plt.hist(residuals, bins=20)

# Labels and title
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Histogram of Residuals")

plt.show()

#  Explanation (add as comment or markdown)
# Residual = Actual value - Predicted value. It represents the error for each prediction.
# If the histogram is roughly symmetric and centered around zero, it suggests the model is unbiased.
# If it is skewed or widely spread, it indicates systematic errors or poor model fit.