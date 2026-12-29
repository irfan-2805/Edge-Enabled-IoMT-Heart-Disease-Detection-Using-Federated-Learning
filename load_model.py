"""
Model Loading Utility for FastAPI Backend
Loads and caches the global model with auto-reload on file change
"""

import os
import time
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
import sys

# Add server directory to path for model imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_DIR = os.path.join(PROJECT_ROOT, "server")
sys.path.insert(0, SERVER_DIR)

from model import HeartDiseaseModel, FEATURE_NAMES

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOBAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "server", "global_model", "global_model.pt")


class ModelManager:
    """
    Manages the global model with caching and auto-reload.
    Checks file modification time to reload when model is updated.
    """
    
    def __init__(self):
        self.model = None
        self.last_modified = None
        self.model_version = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Standard scaler for input normalization
        # Using approximate mean/std from UCI Heart Disease dataset
        self.feature_means = np.array([
            54.37, 0.68, 0.97, 131.62, 246.26, 0.15, 0.53, 149.65, 
            0.33, 1.04, 1.40, 0.73, 2.31
        ])
        self.feature_stds = np.array([
            9.08, 0.47, 1.03, 17.54, 51.83, 0.36, 0.53, 22.91,
            0.47, 1.16, 0.62, 1.02, 0.61
        ])
    
    def _check_model_update(self) -> bool:
        """Check if the model file has been updated."""
        if not os.path.exists(GLOBAL_MODEL_PATH):
            return False
        
        current_modified = os.path.getmtime(GLOBAL_MODEL_PATH)
        
        if self.last_modified is None or current_modified > self.last_modified:
            return True
        
        return False
    
    def load_model(self) -> bool:
        """Load or reload the model if updated."""
        if not os.path.exists(GLOBAL_MODEL_PATH):
            print(f"Model file not found: {GLOBAL_MODEL_PATH}")
            return False
        
        if self._check_model_update():
            try:
                print(f"Loading model from {GLOBAL_MODEL_PATH}")
                
                self.model = HeartDiseaseModel()
                self.model.load_state_dict(
                    torch.load(GLOBAL_MODEL_PATH, map_location=self.device, weights_only=True)
                )
                self.model.to(self.device)
                self.model.eval()
                
                self.last_modified = os.path.getmtime(GLOBAL_MODEL_PATH)
                self.model_version += 1
                
                print(f"Model loaded successfully (version {self.model_version})")
                return True
                
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        
        return self.model is not None
    
    def predict(self, features: dict) -> dict:
        """
        Make prediction on input features.
        
        Args:
            features: Dictionary with feature names as keys
        
        Returns:
            Dictionary with probability, risk_level, and model info
        """
        if not self.load_model():
            raise RuntimeError("Model not available. Please run federated learning first.")
        
        # Convert features to numpy array in correct order
        feature_values = np.array([features[name] for name in FEATURE_NAMES])
        
        # Normalize
        normalized = (feature_values - self.feature_means) / self.feature_stds
        
        # Convert to tensor
        input_tensor = torch.FloatTensor(normalized).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            probability = self.model(input_tensor).item()
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        return {
            "probability": probability,
            "risk_level": risk_level,
            "model_version": self.model_version,
            "last_updated": time.strftime("%Y-%m-%d %H:%M:%S", 
                                         time.localtime(self.last_modified)) if self.last_modified else None
        }
    
    def get_status(self) -> dict:
        """Get current model status."""
        model_exists = os.path.exists(GLOBAL_MODEL_PATH)
        
        return {
            "model_available": model_exists and self.model is not None,
            "model_version": self.model_version,
            "model_path": GLOBAL_MODEL_PATH,
            "last_modified": time.strftime("%Y-%m-%d %H:%M:%S", 
                                          time.localtime(self.last_modified)) if self.last_modified else None,
            "device": str(self.device)
        }


# Global model manager instance
model_manager = ModelManager()
