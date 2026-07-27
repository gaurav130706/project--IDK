import joblib
import pandas as pd

# Load Trained Model

try:
    model = joblib.load("laptop_price_model.joblib")
    print("Model Loaded Successfully!")

except Exception as e:
    print(f"Error Loading Model: {e}")
    exit()

# Sample Laptop Details

laptop = pd.DataFrame([
    {
        "Company": "Dell",
        "TypeName": "Notebook",
        "Inches": 15.6,
        "ScreenResolution": "Full HD 1920x1080",
        "Cpu": "Intel Core i5 8250U 1.6GHz",
        "Ram": "8GB",
        "Memory": "256GB SSD",
        "Gpu": "Intel UHD Graphics 620",
        "OpSys": "Windows 11",
        "Weight": "2.0kg"
    }
])

# Predict Price

try:
    prediction = model.predict(laptop)[0]

    print("\nLaptop Price Prediction")
    print("-" * 40)
    print(f"Predicted Price : ₹ {prediction:,.2f}")

except Exception as e:
    print(f"Prediction Error: {e}")