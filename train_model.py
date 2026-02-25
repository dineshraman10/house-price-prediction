# ==========================================
# TRAIN MODEL, SHOW GRAPH, SAVE PKL
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("sample.csv")

features = ["Gr Liv Area", "Bedroom AbvGr", "Full Bath"]
target = "SalePrice"

X = data[features]
y = data[target]

# Handle missing values
X = X.fillna(X.mean())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("✅ Model trained successfully!")

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
r2 = r2_score(y_test, y_pred)
print("📊 R2 Score:", round(r2, 3))

# ==========================================
# VISUAL GRAPH
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linestyle='--')

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()

# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(model, "house_price_model.pkl")

print("💾 Model saved as house_price_model.pkl")
