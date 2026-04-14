"""
Bidirectional LSTM with Self-Attention
This task implements a Bidirectional LSTM followed by a Self-Attention 
mechanism to weight important time steps in a sequence.
Evaluates both train and validation splits on a synthetic sequence task.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def get_task_metadata():
    return {
        'task_name': 'rnn_lvl5_bidirectional_attention',
        'task_type': 'classification',
        'algorithm': 'Bi-LSTM + Self-Attention',
        'description': 'Bidirectional LSTM with a self-attention layer for sequence modeling'
    }

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, encoder_outputs):
        # encoder_outputs: (batch, seq_len, hidden_dim)
        energy = self.projection(encoder_outputs) # (batch, seq_len, 1)
        weights = torch.softmax(energy, dim=1)
        outputs = (encoder_outputs * weights).sum(dim=1) # (batch, hidden_dim)
        return outputs, weights

class BiLSTMWithAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(BiLSTMWithAttention, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = SelfAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x) # (batch, seq_len, hidden_dim*2)
        attn_out, weights = self.attention(lstm_out)
        logits = self.classifier(attn_out)
        return logits, weights

def build_model(input_dim=10, hidden_dim=32, num_classes=2):
    return BiLSTMWithAttention(input_dim, hidden_dim, num_classes)

def make_dataloaders(n_samples=1000, seq_len=20, input_dim=10):
    # Synthetic task: detect if the sequence contains a specific pattern
    # Let's say if the sum of first 5 elements > sum of last 5 elements
    X = np.random.randn(n_samples, seq_len, input_dim).astype(np.float32)
    y = (X[:, :5, :].sum(axis=(1, 2)) > X[:, -5:, :].sum(axis=(1, 2))).astype(np.int64)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    train_eval_loader = DataLoader(train_ds, batch_size=32, shuffle=False)
    
    return train_loader, val_loader, train_eval_loader

def train(model, train_loader, val_loader, epochs=25, lr=0.002, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output, _ = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        val_metrics = evaluate(model, val_loader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {total_loss/len(train_loader):.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            
    return model

def evaluate(model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    all_preds = []
    all_targets = []
    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output, _ = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
    return {
        'loss': total_loss / len(data_loader),
        'accuracy': accuracy_score(all_targets, all_preds)
    }

def predict(model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    all_preds = []
    with torch.no_grad():
        for data, _ in data_loader:
            data = data.to(device)
            output, _ = model(data)
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
    return np.array(all_preds)

def save_artifacts(model, metrics, output_dir='./output'):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, 'model.pth'))
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

def main():
    set_seed(42)
    device = get_device()
    train_loader, val_loader, train_eval_loader = make_dataloaders()
    
    model = build_model(input_dim=10, hidden_dim=32, num_classes=2).to(device)
    model = train(model, train_loader, val_loader, device=device)
    
    train_metrics = evaluate(model, train_eval_loader)
    val_metrics = evaluate(model, val_loader)
    
    print(f"\nFinal Train Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"Final Validation Accuracy: {val_metrics['accuracy']:.4f}")
    
    save_artifacts(model, {
        'train_acc': train_metrics['accuracy'],
        'val_acc': val_metrics['accuracy']
    })
    
    passed = True
    if val_metrics['accuracy'] < 0.80:
        print(f"FAILED: Val Acc {val_metrics['accuracy']:.4f} < 0.80")
        passed = False
    else:
        print(f"PASSED: Val Acc >= 0.80")
        
    return 0 if passed else 1

if __name__ == '__main__':
    sys.exit(main())
