"""
Flower Federated Learning Client
Loads local data, trains on global model, and sends updates to server
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import flwr as fl

# Add server directory to path for model imports
SERVER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server")
sys.path.insert(0, SERVER_DIR)

from model import HeartDiseaseModel, get_model_parameters, set_model_parameters

# Configuration
SERVER_ADDRESS = "127.0.0.1:8080"
BATCH_SIZE = 16
LOCAL_EPOCHS = 2
LEARNING_RATE = 0.001

# Paths
CLIENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))


class HeartDiseaseClient(fl.client.NumPyClient):
    """
    Flower client for heart disease prediction.
    Each client trains on their local dataset and sends only model weights.
    """
    
    def __init__(self, client_id: str):
        self.client_id = client_id
        self.model = HeartDiseaseModel()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Load and preprocess local data
        self.train_loader, self.test_loader, self.num_samples = self._load_local_data()
        
        print(f"\n{'=' * 60}")
        print(f"CLIENT {client_id} INITIALIZED")
        print(f"{'=' * 60}")
        print(f"Device: {self.device}")
        print(f"Training samples: {self.num_samples}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Local epochs: {LOCAL_EPOCHS}")
        print(f"{'=' * 60}\n")
    
    def _load_local_data(self):
        """Load and preprocess the client's local dataset."""
        data_path = os.path.join(CLIENTS_DIR, self.client_id, "local_data.csv")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Local data not found at {data_path}. "
                f"Please run 'python dataset/split_dataset.py' first."
            )
        
        # Load data
        df = pd.read_csv(data_path)
        
        # Separate features and target
        X = df.drop('target', axis=1).values
        y = df['target'].values
        
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Normalize features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create DataLoaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=BATCH_SIZE, shuffle=False
        )
        
        return train_loader, test_loader, len(X_train)
    
    def get_parameters(self, config):
        """Return current model parameters."""
        return get_model_parameters(self.model)
    
    def set_parameters(self, parameters):
        """Set model parameters from server."""
        set_model_parameters(self.model, parameters)
    
    def fit(self, parameters, config):
        """
        Train model on local data.
        This is called each round by the server.
        """
        import time
        training_start = time.time()
        
        print(f"\n[{self.client_id}] Starting local training...")
        
        # Set global model parameters
        self.set_parameters(parameters)
        
        # Training setup
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Train for local epochs
        for epoch in range(LOCAL_EPOCHS):
            epoch_loss = 0.0
            
            for batch_X, batch_y in self.train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / len(self.train_loader)
            print(f"[{self.client_id}] Epoch {epoch + 1}/{LOCAL_EPOCHS}, Loss: {avg_epoch_loss:.4f}")
            total_loss += epoch_loss
        
        # Calculate training metrics
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        train_accuracy = self._evaluate_accuracy(self.train_loader)
        
        # Calculate training time
        training_time = time.time() - training_start
        
        print(f"[{self.client_id}] Training complete. Accuracy: {train_accuracy:.4f}, Time: {training_time:.2f}s")
        
        # Save local model
        local_model_path = os.path.join(CLIENTS_DIR, self.client_id, "local_model.pt")
        torch.save(self.model.state_dict(), local_model_path)
        
        # Return updated parameters and metrics
        return (
            get_model_parameters(self.model),
            self.num_samples,
            {
                "loss": avg_loss,
                "accuracy": train_accuracy,
                "client_id": self.client_id,
                "training_time": training_time
            }
        )
    
    def evaluate(self, parameters, config):
        """Evaluate model on local test data."""
        self.set_parameters(parameters)
        
        self.model.eval()
        criterion = nn.BCELoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                total_loss += loss.item() * batch_X.size(0)
                predicted = (outputs > 0.5).float()
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)
        
        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        
        print(f"[{self.client_id}] Evaluation - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return avg_loss, total, {"accuracy": accuracy}
    
    def _evaluate_accuracy(self, data_loader):
        """Calculate accuracy on given data loader."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in data_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                predicted = (outputs > 0.5).float()
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)
        
        self.model.train()
        return correct / total if total > 0 else 0.0


def start_client(client_id: str, max_retries: int = 10, base_delay: float = 2.0):
    """
    Start a Flower client with the given ID.
    Includes retry logic for server disconnections.
    
    Args:
        client_id: Client identifier
        max_retries: Maximum number of reconnection attempts
        base_delay: Base delay in seconds between retries (exponential backoff)
    """
    
    print(f"\nStarting client {client_id}...")
    print(f"Connecting to server at {SERVER_ADDRESS}")
    
    # Create client instance once (preserves data)
    client = HeartDiseaseClient(client_id)
    
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            print(f"\n[{client_id}] Attempting to connect to server (attempt {retry_count + 1}/{max_retries})...")
            
            # Start Flower client
            fl.client.start_client(
                server_address=SERVER_ADDRESS,
                client=client.to_client()
            )
            
            # If we get here, training completed successfully
            print(f"\n[{client_id}] Training completed successfully!")
            break
            
        except Exception as e:
            retry_count += 1
            
            if retry_count >= max_retries:
                print(f"\n[{client_id}] Max retries reached. Exiting.")
                break
            
            # Exponential backoff with jitter
            import random
            delay = base_delay * (2 ** retry_count) + random.uniform(0, 1)
            delay = min(delay, 30)  # Cap at 30 seconds
            
            print(f"\n[{client_id}] Connection error: {e}")
            print(f"[{client_id}] Retrying in {delay:.1f} seconds...")
            
            import time
            time.sleep(delay)
    
    print(f"\n[{client_id}] Client disconnected from server")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Start a Federated Learning client for heart disease detection"
    )
    parser.add_argument(
        "--client_id",
        type=str,
        required=True,
        choices=["C001", "C002", "C003"],
        help="Client ID (C001, C002, or C003)"
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=10,
        help="Maximum reconnection attempts (default: 10)"
    )
    
    args = parser.parse_args()
    start_client(args.client_id, max_retries=args.max_retries)

