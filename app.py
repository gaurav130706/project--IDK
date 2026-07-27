from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(
    title="Laptop Price Prediction API",
    version="1.0"
)

# Load Model

try:
    model = joblib.load("laptop_price_model.joblib")
    print("Model Loaded Successfully!")

except Exception as e:
    raise RuntimeError(f"Error Loading Model: {e}")


# Request Body

class Laptop(BaseModel):
    Company: str
    TypeName: str
    Inches: float
    ScreenResolution: str
    Cpu: str
    Ram: str
    Memory: str
    Gpu: str
    OpSys: str
    Weight: str


# Home Route

@app.get("/")
def home():
    return {
        "message": "Laptop Price Prediction API",
        "status": "Running"
    }


# Prediction Route

@app.post("/predict")
def predict(laptop: Laptop):

    try:

        data = pd.DataFrame([laptop.model_dump()])

        prediction = model.predict(data)[0]

        return {
            "success": True,
            "predicted_price": round(float(prediction), 2)
        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid Input: {str(e)}"
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction Failed: {str(e)}"
        )