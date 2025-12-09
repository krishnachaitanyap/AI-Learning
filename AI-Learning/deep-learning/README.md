# Deep Learning Fundamentals

Complete guide to neural networks, CNNs, RNNs, and Transformers with executable code.

## 📑 Table of Contents

1. [Neural Networks Basics](#neural-networks-basics)
2. [Convolutional Neural Networks (CNNs)](#convolutional-neural-networks-cnns)
3. [Recurrent Neural Networks (RNNs)](#recurrent-neural-networks-rnns)
4. [Transformers](#transformers)
5. [Training & Optimization](#training--optimization)
6. [Code Examples](#code-examples)

---

## 1. Neural Networks Basics

### 1.1 Perceptron

**Concept**: Single neuron that performs binary classification.

**Mathematical Formulation**:
```
y = f(wᵀx + b)
```
Where f is activation function (e.g., sigmoid, ReLU).

**Code Implementation**:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Simple Perceptron
class Perceptron(nn.Module):
    def __init__(self, input_size):
        super(Perceptron, self).__init__()
        self.linear = nn.Linear(input_size, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid(self.linear(x))

# Usage
model = Perceptron(2)
x = torch.randn(10, 2)
output = model(x)
print(f"Output shape: {output.shape}")
```

### 1.2 Multi-Layer Perceptron (MLP)

**Concept**: Stack of fully connected layers.

**Code Implementation**:

```python
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super(MLP, self).__init__()
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())
        
        # Hidden layers
        for i in range(len(hidden_sizes) - 1):
            layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))
            layers.append(nn.ReLU())
        
        # Output layer
        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# Example: 3-layer MLP
model = MLP(input_size=784, hidden_sizes=[128, 64], output_size=10)
print(model)
```

### 1.3 Backpropagation

**Concept**: Compute gradients using chain rule.

**Code Implementation**:

```python
# Manual backpropagation example
def manual_backprop():
    # Forward pass
    x = torch.tensor([2.0], requires_grad=True)
    w = torch.tensor([3.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)
    
    y = w * x + b  # Linear transformation
    z = y ** 2     # Squared
    
    # Backward pass
    z.backward()
    
    print(f"dz/dx: {x.grad}")  # Should be 2*w*x = 12
    print(f"dz/dw: {w.grad}")  # Should be 2*x*x = 8
    print(f"dz/db: {b.grad}")  # Should be 2*y = 14

manual_backprop()
```

### 1.4 Training Loop

**Complete Training Example**:

```python
from torch.utils.data import DataLoader, TensorDataset

# Generate data
X = torch.randn(1000, 10)
y = (X.sum(dim=1) > 0).float().unsqueeze(1)

# Create dataset
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Model
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
    nn.Sigmoid()
)

# Loss and optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 10
losses = []

for epoch in range(num_epochs):
    epoch_loss = 0
    for batch_X, batch_y in dataloader:
        # Forward pass
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(dataloader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Plot training loss
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.show()
```

---

## 2. Convolutional Neural Networks (CNNs)

### 2.1 Basic CNN Architecture

**Concept**: Use convolutional layers to detect spatial patterns.

**Code Implementation**:

```python
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        
        # Activation and dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # Conv block 1
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        
        # Conv block 2
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        
        # Conv block 3
        x = self.relu(self.conv3(x))
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# Example usage
model = CNN(num_classes=10)
x = torch.randn(32, 1, 32, 32)  # Batch of 32 images, 1 channel, 32x32
output = model(x)
print(f"Output shape: {output.shape}")  # [32, 10]
```

### 2.2 Transfer Learning

**Concept**: Use pre-trained models and fine-tune.

```python
import torchvision.models as models

# Load pre-trained ResNet
resnet = models.resnet18(pretrained=True)

# Freeze early layers
for param in list(resnet.parameters())[:-2]:
    param.requires_grad = False

# Replace final layer
num_classes = 10
resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)

print("Model ready for fine-tuning!")
```

---

## 3. Recurrent Neural Networks (RNNs)

### 3.1 Basic RNN

**Concept**: Process sequences with memory.

**Code Implementation**:

```python
class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        out, hidden = self.rnn(x)
        # Take last output
        out = self.fc(out[:, -1, :])
        return out

# Example: Sequence classification
model = SimpleRNN(input_size=10, hidden_size=64, output_size=2)
x = torch.randn(32, 20, 10)  # Batch=32, Seq=20, Features=10
output = model(x)
print(f"Output shape: {output.shape}")  # [32, 2]
```

### 3.2 LSTM (Long Short-Term Memory)

**Concept**: RNN with gating mechanism to handle long sequences.

```python
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Use last hidden state
        output = self.fc(h_n[-1])
        return output

# Example
model = LSTMClassifier(input_size=10, hidden_size=128, 
                      num_layers=2, output_size=5)
x = torch.randn(32, 50, 10)
output = model(x)
print(f"Output shape: {output.shape}")  # [32, 5]
```

### 3.3 GRU (Gated Recurrent Unit)

**Concept**: Simplified LSTM with fewer parameters.

```python
class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUClassifier, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                         batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        gru_out, h_n = self.gru(x)
        output = self.fc(h_n[-1])
        return output
```

---

## 4. Transformers

### 4.1 Self-Attention Mechanism

**Concept**: Compute relationships between all positions in sequence.

**Mathematical Formulation**:
```
Attention(Q, K, V) = softmax(QKᵀ/√dₖ) V
```

**Code Implementation**:

```python
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(SelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, heads, seq, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = torch.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = attn @ v
        out = out.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        
        # Projection
        out = self.proj(out)
        return out

# Example
attention = SelfAttention(embed_dim=512, num_heads=8)
x = torch.randn(32, 50, 512)  # Batch=32, Seq=50, Embed=512
out = attention(x)
print(f"Output shape: {out.shape}")  # [32, 50, 512]
```

### 4.2 Transformer Block

```python
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attention = SelfAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Self-attention with residual
        attn_out = self.attention(x)
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x
```

### 4.3 Simple Transformer Model

```python
class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, 
                 num_layers, ff_dim, max_seq_len, num_classes):
        super(SimpleTransformer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        
        self.ln = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        
        # Embeddings
        x = self.embedding(x) + self.pos_embedding(positions)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Classification
        x = self.ln(x)
        x = x[:, 0, :]  # Use [CLS] token
        x = self.fc(x)
        return x
```

---

## 5. Training & Optimization

### 5.1 Learning Rate Scheduling

```python
# Step scheduler
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# Cosine annealing
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

# Reduce on plateau
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)

# In training loop
for epoch in range(num_epochs):
    train_one_epoch()
    scheduler.step()  # or scheduler.step(val_loss)
```

### 5.2 Regularization Techniques

```python
# Dropout
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.5),  # 50% dropout
    nn.Linear(256, 10)
)

# Batch Normalization
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

# Weight decay (L2 regularization)
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
```

### 5.3 Early Stopping

```python
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

# Usage
early_stopping = EarlyStopping(patience=10)
for epoch in range(num_epochs):
    val_loss = validate()
    if early_stopping(val_loss):
        print("Early stopping!")
        break
```

---

## 📚 References

### Books
- "Deep Learning" by Goodfellow, Bengio, Courville
- "Neural Networks and Deep Learning" by Michael Nielsen

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al., 2017
- [ImageNet Classification with Deep CNNs](https://arxiv.org/abs/1512.03385) - Krizhevsky et al., 2012
- [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) - Hochreiter & Schmidhuber, 1997

### YouTube Videos
- [Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) - 3Blue1Brown
- [Deep Learning Course](https://www.youtube.com/playlist?list=PL5-TkQAf4F8nq3lRquhZ7C8fpD7iVpSw_) - Fast.ai
- [CS231n](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3DO8Gvm) - Stanford
- [Transformers](https://www.youtube.com/watch?v=U0s0f995w14) - StatQuest

---

## 💻 Code Examples

See [examples/](../examples/) directory:
- `neural_network_from_scratch.py` - Complete NN implementation
- `cnn_mnist.py` - CNN for image classification
- `lstm_sentiment.py` - LSTM for text classification
- `transformer_implementation.py` - Full transformer model

---

## 🎯 Practice Exercises

1. Implement a neural network from scratch using only NumPy
2. Build a CNN to classify CIFAR-10 images
3. Train an LSTM for text generation
4. Implement the attention mechanism from scratch
5. Fine-tune a pre-trained transformer model

---

**Next**: [NLP Tutorial](../nlp/README.md) | [Computer Vision Tutorial](../computer-vision/README.md)

