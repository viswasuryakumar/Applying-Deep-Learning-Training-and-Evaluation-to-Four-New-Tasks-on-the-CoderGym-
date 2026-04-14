"""
MLP with Stochastic Depth
This task implements an MLP where layers are randomly dropped during training 
(Stochastic Depth) to improve generalization.
Evaluates both train and validation splits.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def get_task_metadata():
    return {
        'task_name': 'mlp_lvl5_stochastic_depth',
        'task_type': 'classification',
        'algorithm': 'MLP + Stochastic Depth',
        'description': 'Deep MLP with Stochastic Depth for improved generalization'
    }

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class StochasticDepth(nn.Module):
    """
    Implements Stochastic Depth: randomly drops the main branch of a residual block.
    """
    def __init__(self, p_drop=0.2):
        super(StochasticDepth, self).__init__()
        self.p_drop = p_drop

    def forward(self, x, main_branch):
        if not self.training or self.p_drop == 0:
            return x + main_branch
        
        # Binary mask for active/inactive state
        keep_prob = 1 - self.p_drop
        mask = torch.bernoulli(torch.full((x.size(0), 1), keep_prob, device=x.device))
        
        # Scaling during training to keep expected value same
        return x + (mask / keep_prob) * main_branch

class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, p_drop=0.2):
        super(ResidualMLPBlock, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.stochastic_depth = StochasticDepth(p_drop)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.stochastic_depth(x, self.net(x)))

class DeepStochasticMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, num_blocks=6, p_drop_max=0.5):
        super(DeepStochasticMLP, self).__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        
        # Linearly increasing drop probability for deeper layers
        self.blocks = nn.ModuleList([
            ResidualMLPBlock(hidden_dim, p_drop=(i + 1) / num_blocks * p_drop_max)
            for i in range(num_blocks)
        ])
        
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)

def build_model(input_dim=50, hidden_dim=128, num_classes=5):
    return DeepStochasticMLP(input_dim, hidden_dim, num_classes)

def make_dataloaders(n_samples=2000, n_features=50, n_classes=5):
    X, y = make_blobs(n_samples=n_samples, n_features=n_features, centers=n_classes, cluster_std=3.0, random_state=42)
    X = X.astype(np.float32)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Eval loader for train (no shuffling)
    train_eval_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    
    return train_loader, val_loader, train_eval_loader

def train(model, train_loader, val_loader, epochs=30, lr=0.001, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 5 == 0:
            val_metrics = evaluate(model, val_loader)
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {total_loss/len(train_loader):.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            
    return model

def evaluate(model, data_loader, return_predictions=False):
    model.eval()
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
    metrics = {
        'loss': total_loss / len(data_loader),
        'accuracy': accuracy_score(all_targets, all_preds)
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
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
    return np.array(all_preds)

def save_artifacts(model, metrics, output_dir='./output'):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, 'model.pth'))
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Artifacts saved to {output_dir}")

def main():
    set_seed(42)
    device = get_device()
    
    train_loader, val_loader, train_eval_loader = make_dataloaders()
    
    model = build_model(input_dim=50, hidden_dim=128, num_classes=5).to(device)
    
    model = train(model, train_loader, val_loader, epochs=30, device=device)
    
    train_metrics = evaluate(model, train_eval_loader)
    val_metrics = evaluate(model, val_loader)
    
    print(f"\nFinal Train Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"Final Validation Accuracy: {val_metrics['accuracy']:.4f}")
    
    save_artifacts(model, {
        'train_acc': train_metrics['accuracy'],
        'val_acc': val_metrics['accuracy']
    })
    
    # Quality Checks
    print("\nQuality Checks:")
    passed = True
    if val_metrics['accuracy'] < 0.90:
        print(f"FAILED: Validation accuracy {val_metrics['accuracy']:.4f} < 0.90")
        passed = False
    else:
        print(f"PASSED: Validation accuracy >= 0.90")
        
    return 0 if passed else 1

if __name__ == '__main__':
    sys.exit(main())
