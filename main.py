# 1. Import Libraries
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score

# 2. Load Dataset
df = pd.read_csv("california_housing_test.csv")

# 3. Feature Selection
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("Linear Regression R2:", r2_score(y_test, y_pred_lr))
print("Linear Regression MSE:", mean_squared_error(y_test, y_pred_lr))

# 6. Decision Tree
dt = DecisionTreeRegressor(max_depth=5,random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("Decision Tree R2:", r2_score(y_test, y_pred_dt))
print("Decision Tree MSE:", mean_squared_error(y_test, y_pred_dt))

print("DT Train R2:", dt.score(X_train, y_train))
print("DT Test R2:", dt.score(X_test, y_test))


# Cross-validation for Linear Regression
cv_lr = cross_val_score(lr, X, y, cv=5, scoring="r2")
print("Linear Regression CV R2 scores:", cv_lr)
print("Linear Regression CV Mean:", cv_lr.mean())

# Cross-validation for Decision Tree
cv_dt = cross_val_score(dt, X, y, cv=5, scoring="r2")
print("Decision Tree CV R2 scores:", cv_dt)
print("Decision Tree CV Mean:", cv_dt.mean())

# 7. Custom Prediction
new_house = pd.DataFrame(
    [[-122.23, 37.88, 41, 880, 129, 322, 126, 8.3252]],
    columns=X.columns
)

prediction = lr.predict(new_house)
print("Predicted House Price:", prediction[0])

joblib.dump(lr, "best_model.pkl")
print("Model saved as best_model.pkl")