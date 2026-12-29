"""
FastAPI Backend for IoMT Heart Disease Detection
Provides REST API and WebSocket endpoints for the frontend
"""

import os
import sys
import json
import asyncio
from datetime import datetime
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.load_model import model_manager
from backend.groq_service import generate_patient_suggestions, generate_client_training_suggestions
from backend.orchestrator import orchestrator

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_PATH = os.path.join(PROJECT_ROOT, "server", "metrics.json")


# Pydantic Models
class PredictionInput(BaseModel):
    """Input features for heart disease prediction."""
    age: float = Field(..., description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex (1=male, 0=female)")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: float = Field(..., description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: float = Field(..., description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise induced angina")
    oldpeak: float = Field(..., description="ST depression induced by exercise")
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-4)")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia (0-3)")


class PredictionResponse(BaseModel):
    """Response from prediction endpoint."""
    probability: float
    risk_level: str
    model_version: int
    last_updated: Optional[str]


class SuggestionsInput(BaseModel):
    """Input for generating health suggestions."""
    prediction: PredictionResponse
    features: PredictionInput


class ClientSuggestionsInput(BaseModel):
    """Input for generating client training suggestions."""
    client_id: str
    accuracy: float
    loss: float
    dataset_size: int
    round: int


# WebSocket connection manager
class ConnectionManager:
    """Manages WebSocket connections for real-time updates."""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"WebSocket connected. Active connections: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"WebSocket disconnected. Active connections: {len(self.active_connections)}")
    
    async def broadcast(self, message: dict):
        """Send message to all connected clients."""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error sending to WebSocket: {e}")


manager = ConnectionManager()


# Background task for metrics broadcasting
async def broadcast_metrics():
    """Periodically broadcast metrics to all connected clients."""
    last_metrics = None
    
    while True:
        try:
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, 'r') as f:
                    metrics = json.load(f)
                
                # Only broadcast if metrics changed
                if metrics != last_metrics:
                    await manager.broadcast({
                        "type": "metrics_update",
                        "data": metrics
                    })
                    last_metrics = metrics.copy()
            
            await asyncio.sleep(2)  # Check every 2 seconds
            
        except Exception as e:
            print(f"Error in broadcast_metrics: {e}")
            await asyncio.sleep(5)


# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    print("Starting FastAPI backend...")
    task = asyncio.create_task(broadcast_metrics())
    yield
    # Shutdown
    task.cancel()
    print("FastAPI backend shutdown")


# FastAPI App
app = FastAPI(
    title="IoMT Heart Disease Detection API",
    description="Backend API for Edge-Enabled IoMT Heart Disease Detection using Federated Learning",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# REST Endpoints
@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "IoMT Heart Disease Detection API",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/status")
async def get_status():
    """Get current model and system status."""
    model_status = model_manager.get_status()
    
    # Check if FL training is in progress
    training_active = False
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)
            training_active = metrics.get("status") != "completed"
    
    return {
        **model_status,
        "training_active": training_active,
        "api_version": "1.0.0"
    }


@app.get("/metrics")
async def get_metrics():
    """Get current FL training metrics."""
    if not os.path.exists(METRICS_PATH):
        return {
            "current_round": 0,
            "total_rounds": 5,
            "accuracy": 0.0,
            "loss": 0.0,
            "status": "not_started",
            "message": "No training session found. Start the FL server and clients first."
        }
    
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    
    return metrics


@app.get("/metrics/history")
async def get_metrics_history():
    """Get all rounds metrics history."""
    if not os.path.exists(METRICS_PATH):
        return {"history": [], "message": "No training history available."}
    
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    
    return {
        "history": metrics.get("history", []),
        "total_rounds": metrics.get("total_rounds", 5),
        "current_round": metrics.get("current_round", 0)
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: PredictionInput):
    """Make heart disease prediction using the global model."""
    try:
        features = input_data.model_dump()
        result = model_manager.predict(features)
        return PredictionResponse(**result)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/suggestions")
async def get_suggestions(input_data: SuggestionsInput):
    """Generate AI-powered health suggestions for a patient."""
    prediction = {
        "probability": input_data.prediction.probability,
        "risk_level": input_data.prediction.risk_level
    }
    features = input_data.features.model_dump()
    
    suggestions = await generate_patient_suggestions(prediction, features)
    
    return {
        "suggestions": suggestions,
        "generated_at": datetime.now().isoformat()
    }


@app.post("/client-suggestions")
async def get_client_suggestions(input_data: ClientSuggestionsInput):
    """Generate AI-powered training insights for an FL client."""
    metrics = {
        "accuracy": input_data.accuracy,
        "loss": input_data.loss,
        "dataset_size": input_data.dataset_size,
        "round": input_data.round
    }
    
    suggestions = await generate_client_training_suggestions(
        input_data.client_id,
        metrics
    )
    
    return {
        "client_id": input_data.client_id,
        "suggestions": suggestions,
        "generated_at": datetime.now().isoformat()
    }


# Simulation Control Endpoints
class SimulationStartInput(BaseModel):
    """Input for starting simulation."""
    num_clients: int = Field(default=3, ge=1, le=3, description="Number of clients (1-3)")


@app.post("/simulation/start")
async def start_simulation(input_data: SimulationStartInput = SimulationStartInput()):
    """Start FL server and clients from frontend button."""
    result = orchestrator.start_simulation(num_clients=input_data.num_clients)
    
    if result["success"]:
        # Broadcast simulation started
        await manager.broadcast({
            "type": "simulation_started",
            "data": result
        })
    
    return result


@app.post("/simulation/stop")
async def stop_simulation():
    """Stop all running FL processes."""
    result = orchestrator.stop_simulation()
    
    # Broadcast simulation stopped
    await manager.broadcast({
        "type": "simulation_stopped",
        "data": result
    })
    
    return result


@app.post("/simulation/reset")
async def reset_simulation():
    """Stop simulation and entirely reset all training artifacts."""
    result = orchestrator.reset_simulation()
    
    # Broadcast simulation reset
    await manager.broadcast({
        "type": "simulation_reset",
        "data": result
    })
    
    return result


@app.get("/simulation/status")
async def get_simulation_status():
    """Get current simulation status."""
    return orchestrator.get_status()


@app.get("/simulation/logs")
async def get_simulation_logs(lines: int = 50):
    """Get recent logs from server and clients."""
    logs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    
    result = {"server": "", "clients": {}}
    
    # Read server log
    server_log = os.path.join(logs_dir, "server.log")
    if os.path.exists(server_log):
        with open(server_log, "r") as f:
            log_lines = f.readlines()
            result["server"] = "".join(log_lines[-lines:])
    
    # Read client logs
    for client_id in ["C001", "C002", "C003"]:
        client_log = os.path.join(logs_dir, f"client_{client_id}.log")
        if os.path.exists(client_log):
            with open(client_log, "r") as f:
                log_lines = f.readlines()
                result["clients"][client_id] = "".join(log_lines[-lines:])
    
    return result


# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time training updates."""
    await manager.connect(websocket)
    
    try:
        # Send initial metrics
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, 'r') as f:
                metrics = json.load(f)
            await websocket.send_json({
                "type": "initial_metrics",
                "data": metrics
            })
        
        # Keep connection alive and handle incoming messages
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0
                )
                
                # Handle ping-pong for connection keep-alive
                if data == "ping":
                    await websocket.send_text("pong")
                    
            except asyncio.TimeoutError:
                # Send ping to check if client is still connected
                try:
                    await websocket.send_text("ping")
                except:
                    break
                    
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
