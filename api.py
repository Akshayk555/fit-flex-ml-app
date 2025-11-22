from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os
import gdown

app = FastAPI()

MODEL_PATH = "bodyfat_model.pkl"
DRIVE_URL = "https://drive.google.com/uc?export=download&id=1NyinGU-zRZioFi-YcUwvc-e-DULYRF4k"

if not os.path.exists(MODEL_PATH):
    gdown.download(DRIVE_URL, MODEL_PATH, quiet=False)

model = joblib.load(MODEL_PATH)

class InputData(BaseModel):
    gender: int
    age: float
    height_cm: float
    weight_kg: float
    neck_cm: float
    waist_cm: float
    hip_cm: float

@app.post("/predict")
def predict(data: InputData):
    X = np.array([[data.gender, data.age, data.height_cm, data.weight_kg,
                   data.neck_cm, data.waist_cm, data.hip_cm]])

    pred = float(model.predict(X)[0])
    return {"bodyfat": pred}
