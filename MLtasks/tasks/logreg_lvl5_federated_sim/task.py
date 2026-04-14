"""
Logistic Regression with Federated Learning Simulation (FedAvg)
This task simulates Federated Learning with multiple virtual clients.
It implements global aggregation (FedAvg) and evaluates the global model 
on both train and validation splits.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Constants
NUM_CLIENTS = 5
LOCAL_EPOCHS = 3
GLOBAL_ROUNDS = 5
LEARNING_RATE = 0.05
BATCH_SIZE = 16

def get_task_metadata():
    return {
        'task_name': 'logreg_lvl5_federated_sim',
        'task_type': 'classification',
        'algorithm': 'Federated Learning (FedAvg)',
        'description': 'Simulated Federated Learning with Logistic Regression'
    }

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))

def build_model(input_dim=20):
    return LogisticRegressionModel(input_dim)

def make_dataloaders(n_samples=1000, n_features=20):
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_classes=2, random_state=42)
    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    # Partition train_dataset for clients
    client_indices = np.array_split(np.arange(len(train_dataset)), NUM_CLIENTS)
    client_loaders = [
        DataLoader(Subset(train_dataset, indices), batch_size=BATCH_SIZE, shuffle=True)
        for indices in client_indices
    ]
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return client_loaders, train_loader, val_loader

def train_local(model, data_loader, epochs, lr, device):
    model.train()
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
    
    return model.state_dict()

def federated_averaging(global_model, client_weights):
    global_dict = global_model.state_dict()
    for key in global_dict.keys():
        global_dict[key] = torch.stack([client_weights[i][key] for i in range(len(client_weights))], 0).mean(0)
    global_model.load_state_dict(global_dict)

def train(global_model, client_loaders, val_loader, device):
    print(f"Starting Federated Training with {NUM_CLIENTS} clients...")
    for round_idx in range(GLOBAL_ROUNDS):
        client_weights = []
        for i in range(NUM_CLIENTS):
            # Each client starts from the current global model
            local_model = build_model(20).to(device)
            local_model.load_state_dict(global_model.state_dict())
            
            weights = train_local(local_model, client_loaders[i], LOCAL_EPOCHS, LEARNING_RATE, device)
            client_weights.append(weights)
        
        # Aggregation
        federated_averaging(global_model, client_weights)
        
        # Eval after each round
        val_metrics = evaluate(global_model, val_loader)
        print(f"Round {round_idx+1}/{GLOBAL_ROUNDS}, Val Accuracy: {val_metrics['accuracy']:.4f}")
    
    return global_model

def evaluate(model, data_loader, return_predictions=True):
    model.eval()
    device = next(model.parameters()).device
    criterion = nn.BCELoss()
    
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            
            preds = (output > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'f1': f1
    }
    
    if return_predictions:
        metrics['predictions'] = np.array(all_preds)
        metrics['targets'] = np.array(all_targets)
        
    return metrics

def predict(model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    all_preds = []
    with torch.no_grad():
        for data, _ in data_loader:
            data = data.to(device)
            output = model(data)
            preds = (output > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
    return np.array(all_preds)

def save_artifacts(model, metrics, output_dir='./output'):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, 'model.pth'))
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_metrics = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()}
        json.dump(serializable_metrics, f, indent=2)
    print(f"Artifacts saved to {output_dir}")

def main():
    set_seed(42)
    device = get_device()
    
    client_loaders, train_loader, val_loader = make_dataloaders()
    
    model = build_model(20).to(device)
    
    # Train
    model = train(model, client_loaders, val_loader, device)
    
    # Evaluate on Train
    train_metrics = evaluate(model, train_loader)
    print(f"\nFinal Train Metrics:")
    print(f"Loss: {train_metrics['loss']:.4f}")
    print(f"Accuracy: {train_metrics['accuracy']:.4f}")
    
    # Evaluate on Validation
    val_metrics = evaluate(model, val_loader)
    print(f"\nFinal Validation Metrics:")
    print(f"Loss: {val_metrics['loss']:.4f}")
    print(f"Accuracy: {val_metrics['accuracy']:.4f}")
    
    # Save artifacts
    save_artifacts(model, {
        'train_acc': train_metrics['accuracy'],
        'val_acc': val_metrics['accuracy'],
        'train_loss': train_metrics['loss'],
        'val_loss': val_metrics['loss']
    })
    
    # Quality Checks
    print("\nQuality Checks:")
    passed = True
    if val_metrics['accuracy'] < 0.85:
        print(f"FAILED: Validation accuracy {val_metrics['accuracy']:.4f} < 0.85")
        passed = False
    else:
        print(f"PASSED: Validation accuracy {val_metrics['accuracy']:.4f} >= 0.85")
        
    if abs(train_metrics['accuracy'] - val_metrics['accuracy']) > 0.1:
        print(f"FAILED: Large gap between train and val accuracy: {abs(train_metrics['accuracy'] - val_metrics['accuracy']):.4f}")
        passed = False
    else:
        print(f"PASSED: Train/Val gap is small.")
        
    return 0 if passed else 1

if __name__ == '__main__':
    sys.exit(main())
