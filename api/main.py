import joblib
import pandas as pd
from fastapi import FastAPI
from .schemas import GameStats

app = FastAPI(title="NBA Win Predictor")

model = joblib.load("models/nba_model.pkl")

@app.get("/")
def home():
    return {"message": "NBA Tahmin API'sine Hoşgeldiniz"}

@app.post("/predict")
def predict_game(stats: GameStats):
    data = pd.DataFrame([stats.dict()])
    
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]
    
    result = "Ev Sahibi Kazanır" if prediction == 1 else "Deplasman Kazanır"
    
    return {
        "prediction": int(prediction),
        "result": result,
        "home_win_probability": float(probability)
    }