import torch
import numpy as np
import os
from nrl_predictor.data_loader import NRLDataLoader
from nrl_predictor.model import NRLNet
from nrl_predictor.trainer import NRLTrainer

URL = "https://www.aussportsbetting.com/historical_data/nrl.xlsx"
MODEL_PATH = "model.pth"
PRE_PATH = "preprocessors.pkl"

def main():
    print("=== NRL Match Predictor (PyTorch Modular) ===")
    
    loader = NRLDataLoader("nrl.xlsx")
    
    # 1. Sync Data
    was_updated = loader.sync_data(URL)
    
    # 2. Check if we need to train
    needs_training = was_updated or not os.path.exists(MODEL_PATH) or not os.path.exists(PRE_PATH)
    
    if needs_training:
        print("Retraining model...")
        try:
            loader.engineer_features()
            X_train, X_test, y_train, y_test = loader.get_train_test_split()
            
            input_size = X_train.shape[1]
            model = NRLNet(input_size)
            
            trainer = NRLTrainer(model)
            trainer.train(X_train, y_train, epochs=100)
            trainer.evaluate(X_test, y_test)
            
            # Save state
            trainer.save_model(MODEL_PATH)
            loader.save_preprocessors(PRE_PATH)
        except Exception as e:
            print(f"Error during training: {e}")
            return
    else:
        print("Using cached model and preprocessors.")
        try:
            loader.load_data() # Need some data to initialize logic if needed
            loader.engineer_features() # Re-engineer for current state lookup
            loader.load_preprocessors(PRE_PATH)
            
            input_size = loader.get_train_test_split()[0].shape[1]
            model = NRLNet(input_size)
            trainer = NRLTrainer(model)
            trainer.load_model(MODEL_PATH)
            
            # Always evaluate to show performance
            X_train, X_test, y_train, y_test = loader.get_train_test_split()
            trainer.evaluate(X_test, y_test)
        except Exception as e:
            print(f"Error loading cached state: {e}. Retrying with training...")
            # Fallback (optional, for robustness)
            return

    # 3. Prediction Interface
    def run_prediction(home, away):
        try:
            _, features = loader.get_prediction_features(home, away)
            
            model.eval()
            with torch.no_grad():
                input_t = torch.FloatTensor(features)
                cls_out, reg_out = model(input_t)
                probs = torch.softmax(cls_out, dim=1)
                total_points = reg_out.item()
                
            results = ['Home Win', 'Away Win', 'Draw']
            pred_idx = torch.argmax(probs).item()
            
            print(f"\nPrediction for {home} vs {away}:")
            print(f"Result: {results[pred_idx]} (Confidence: {probs[0][pred_idx].item()*100:.2f}%)")
            print(f"Projected Total Points: {total_points:.1f}")
            print(f"Probabilities: Home: {probs[0][0]:.2f}, Away: {probs[0][1]:.2f}, Draw: {probs[0][2]:.2f}")
        
        except Exception as e:
            print(f"Could not predict game: {e}")

    # Example: Recent Matchup
    last_game = loader.df.iloc[-1]
    run_prediction(last_game['Home Team'], last_game['Away Team'])

if __name__ == "__main__":
    main()
