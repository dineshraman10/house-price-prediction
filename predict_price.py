# ==========================================
# LOAD SAVED MODEL AND PREDICT PRICE
# ==========================================

import joblib

# Load saved model
model = joblib.load("house_price_model.pkl")

print("✅ Model loaded successfully!\n")

# User input
area = float(input("Enter house area (sq ft): "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

# Predict
new_house = [[area, bedrooms, bathrooms]]

predicted_price = model.predict(new_house)

print("\n🏠 Predicted House Price: $", round(predicted_price[0], 2))
