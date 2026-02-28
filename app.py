from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
import numpy as np
from nrl_predictor.data_loader import NRLDataLoader
from nrl_predictor.model import NRLNet
from nrl_predictor.trainer import NRLTrainer
import os
import sys

app = FastAPI(title="NRL Predictor API")

# PyInstaller compatibility for static files
if getattr(sys, 'frozen', False):
    # If the application is run as a bundle, the PyInstaller bootloader
    # extends the sys module by a flag frozen=True and sets the app 
    # path into variable _MEIPASS'.
    base_dir = sys._MEIPASS
else:
    # If we're not frozen, use the directory of this file
    base_dir = os.path.dirname(os.path.abspath(__file__))

static_dir = os.path.join(base_dir, "static")

# Mount static files
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Constants
URL = "https://www.aussportsbetting.com/historical_data/nrl.xlsx"
MODEL_PATH = "model.pth"
PRE_PATH = "preprocessors.pkl"

# Initialize loader and model
loader = NRLDataLoader("nrl.xlsx")

def initialize_system():
    # Sync and train if needed
    was_updated = loader.sync_data(URL)
    needs_training = was_updated or not os.path.exists(MODEL_PATH) or not os.path.exists(PRE_PATH)
    
    if needs_training:
        loader.engineer_features()
        X_train, X_test, y_train, y_test = loader.get_train_test_split()
        input_size = X_train.shape[1]
        model = NRLNet(input_size)
        trainer = NRLTrainer(model)
        trainer.train(X_train, y_train, epochs=100)
        trainer.save_model(MODEL_PATH)
        loader.save_preprocessors(PRE_PATH)
    else:
        loader.load_data()
        loader.engineer_features()
        loader.load_preprocessors(PRE_PATH)
        input_size = loader.get_train_test_split()[0].shape[1]
        model = NRLNet(input_size)
        model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        model.eval()
    
    return model

# Load model at startup
try:
    predictor_model = initialize_system()
except Exception as e:
    print(f"Failed to initialize predictor: {e}")
    predictor_model = None

class PredictionRequest(BaseModel):
    home_team: str
    away_team: str
    home_odds: float = 2.0
    away_odds: float = 2.0
    venue: str = None

@app.get("/teams")
def get_teams():
    return {"teams": loader.get_current_teams()}

@app.get("/venues")
def get_venues():
    # Return sorted list of known venues
    venues = sorted(list(loader.VENUE_CITY_MAP.keys()))
    return {"venues": venues}

@app.post("/predict")
def predict(request: PredictionRequest):
    if not predictor_model:
        raise HTTPException(status_code=500, detail="Model not initialized")
    
    try:
        raw_feat, scaled_feat = loader.get_prediction_features(
            request.home_team, 
            request.away_team,
            home_odds=request.home_odds,
            away_odds=request.away_odds,
            venue=request.venue
        )
        
        with torch.no_grad():
            input_t = torch.FloatTensor(scaled_feat)
            cls_out, reg_out = predictor_model(input_t)
            probs = torch.softmax(cls_out, dim=1).numpy()[0]
            total_points = float(reg_out.item())
            
        results = ['Home Win', 'Away Win', 'Draw']
        
        return {
            "prediction": results[np.argmax(probs)],
            "confidence": float(np.max(probs)),
            "projected_total_points": round(total_points, 1),
            "probabilities": {
                "home_win": float(probs[0]),
                "away_win": float(probs[1]),
                "draw": float(probs[2])
            },
            "insights": {
                "home_form": {"scored": float(raw_feat[0, 2]), "conceded": float(raw_feat[0, 3])},
                "away_form": {"scored": float(raw_feat[0, 4]), "conceded": float(raw_feat[0, 5])},
                "h2h_win_rate": float(raw_feat[0, 6])
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/")
def read_root():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(static_dir, 'index.html'))

class RoundPredictionRequest(BaseModel):
    games: list[PredictionRequest]

@app.post("/predict_round")
def predict_round(request: RoundPredictionRequest):
    if not predictor_model:
        raise HTTPException(status_code=503, detail="Model not initialized")

    results_list = []
    
    for game in request.games:
        try:
            raw_feat, scaled_feat = loader.get_prediction_features(
                game.home_team, 
                game.away_team,
                home_odds=game.home_odds,
                away_odds=game.away_odds,
                venue=game.venue
            )
            
            with torch.no_grad():
                input_t = torch.FloatTensor(scaled_feat)
                cls_out, reg_out = predictor_model(input_t)
                probs = torch.softmax(cls_out, dim=1).numpy()[0]
                total_points = float(reg_out.item())
                
            results = ['Home Win', 'Away Win', 'Draw']
            
            results_list.append({
                "game": f"{game.home_team} vs {game.away_team}",
                "prediction": results[np.argmax(probs)],
                "confidence": float(np.max(probs)),
                "projected_total_points": round(total_points, 1),
                "home_odds": game.home_odds,
                "away_odds": game.away_odds
            })
            
        except Exception as e:
            results_list.append({
                "game": f"{game.home_team} vs {game.away_team}",
                "error": str(e)
            })
            
    return {"round_predictions": results_list}
