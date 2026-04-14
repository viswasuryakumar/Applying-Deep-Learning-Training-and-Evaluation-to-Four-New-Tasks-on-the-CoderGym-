"""
CNN with Squeeze-and-Excitation (SE) Blocks
This task implements SE blocks integrated into a CNN to adaptively 
recalibrate channel-wise feature responses.
Evaluates both train and validation splits on MNIST.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score

def get_task_metadata():
    return {
        'task_name': 'cnn_lvl5_squeeze_excitation',
        'task_type': 'classification',
        'algorithm': 'CNN + Squeeze-and-Excitation',
        'description': 'CNN with SE blocks for recalibrated channel features'
    }

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class SECNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SECNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            SEBlock(32),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            SEBlock(64),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def build_model(num_classes=10):
    return SECNN(num_classes)

def make_dataloaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Use a smaller subset for faster training in assessment
    full_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # Split train into train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    # For speed, we subset them
    train_ds = torch.utils.data.Subset(train_ds, range(min(5000, len(train_ds))))
    val_ds = torch.utils.data.Subset(val_ds, range(min(1000, len(val_ds))))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, train_eval_loader

def train(model, train_loader, val_loader, epochs=5, lr=0.001, device='cpu'):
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
            
        val_metrics = evaluate(model, val_loader)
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
            output = model(data)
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
            output = model(data)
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
    
    model = build_model().to(device)
    model = train(model, train_loader, val_loader, epochs=5, device=device)
    
    train_metrics = evaluate(model, train_eval_loader)
    val_metrics = evaluate(model, val_loader)
    
    print(f"\nFinal Train Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"Final Validation Accuracy: {val_metrics['accuracy']:.4f}")
    
    save_artifacts(model, {
        'train_acc': train_metrics['accuracy'],
        'val_acc': val_metrics['accuracy']
    })
    
    passed = True
    if val_metrics['accuracy'] < 0.95:
        print(f"FAILED: Val Acc {val_metrics['accuracy']:.4f} < 0.95")
        passed = False
    else:
        print(f"PASSED: Val Acc >= 0.95")
        
    return 0 if passed else 1

if __name__ == '__main__':
    sys.exit(main())
