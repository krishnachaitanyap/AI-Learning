"""
Neural Network from Scratch using NumPy
Complete implementation with forward and backward pass
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

class NeuralNetwork:
    """Multi-layer neural network implemented from scratch"""
    
    def __init__(self, layers, learning_rate=0.01):
        """
        Initialize neural network
        
        Parameters:
        -----------
        layers : list
            List of layer sizes, e.g., [784, 128, 64, 10]
        learning_rate : float
            Learning rate for gradient descent
        """
        self.layers = layers
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self.activations = []
        
        # Initialize weights and biases
        for i in range(len(layers) - 1):
            # Xavier initialization
            w = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2.0 / layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid"""
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Derivative of ReLU"""
        return (x > 0).astype(float)
    
    def softmax(self, x):
        """Softmax activation for output layer"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        """Forward pass through the network"""
        self.activations = [X]
        a = X
        
        # Hidden layers with ReLU
        for i in range(len(self.weights) - 1):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            a = self.relu(z)
            self.activations.append(a)
        
        # Output layer with softmax
        z = np.dot(a, self.weights[-1]) + self.biases[-1]
        a = self.softmax(z)
        self.activations.append(a)
        
        return a
    
    def backward(self, X, y, output):
        """Backward pass (backpropagation)"""
        m = X.shape[0]
        
        # Initialize gradients
        dW = [np.zeros_like(w) for w in self.weights]
        dB = [np.zeros_like(b) for b in self.biases]
        
        # Output layer error
        dz = output - y
        
        # Backpropagate through layers
        for i in range(len(self.weights) - 1, -1, -1):
            # Gradients for weights and biases
            dW[i] = (1/m) * np.dot(self.activations[i].T, dz)
            dB[i] = (1/m) * np.sum(dz, axis=0, keepdims=True)
            
            # Error for previous layer
            if i > 0:
                dz = np.dot(dz, self.weights[i].T)
                dz = dz * self.relu_derivative(self.activations[i])
        
        return dW, dB
    
    def update_weights(self, dW, dB):
        """Update weights and biases using gradients"""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * dB[i]
    
    def train(self, X, y, epochs=1000, batch_size=32, verbose=True):
        """Train the neural network"""
        history = {'loss': [], 'accuracy': []}
        
        for epoch in range(epochs):
            epoch_loss = 0
            correct = 0
            total = 0
            
            # Mini-batch training
            for i in range(0, len(X), batch_size):
                batch_X = X[i:i+batch_size]
                batch_y = y[i:i+batch_size]
                
                # Forward pass
                output = self.forward(batch_X)
                
                # Compute loss (cross-entropy)
                loss = -np.mean(np.sum(batch_y * np.log(output + 1e-15), axis=1))
                epoch_loss += loss
                
                # Backward pass
                dW, dB = self.backward(batch_X, batch_y, output)
                self.update_weights(dW, dB)
                
                # Accuracy
                predictions = np.argmax(output, axis=1)
                labels = np.argmax(batch_y, axis=1)
                correct += np.sum(predictions == labels)
                total += len(batch_y)
            
            # Record history
            avg_loss = epoch_loss / (len(X) // batch_size)
            accuracy = correct / total
            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)
            
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return history
    
    def predict(self, X):
        """Make predictions"""
        output = self.forward(X)
        return np.argmax(output, axis=1)
    
    def evaluate(self, X, y):
        """Evaluate model on test set"""
        predictions = self.predict(X)
        labels = np.argmax(y, axis=1)
        accuracy = np.mean(predictions == labels)
        return accuracy

def one_hot_encode(y, num_classes):
    """Convert labels to one-hot encoding"""
    one_hot = np.zeros((len(y), num_classes))
    one_hot[np.arange(len(y)), y] = 1
    return one_hot

def plot_training_history(history):
    """Plot training loss and accuracy"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history['loss'])
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True)
    
    ax2.plot(history['accuracy'])
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("Neural Network from Scratch")
    print("=" * 60)
    
    # Generate classification data
    X, y = make_classification(
        n_samples=1000, n_features=20, n_classes=3,
        n_informative=15, n_redundant=5, random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Normalize features
    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)
    X_train = (X_train - X_mean) / (X_std + 1e-8)
    X_test = (X_test - X_mean) / (X_std + 1e-8)
    
    # One-hot encode labels
    y_train_onehot = one_hot_encode(y_train, num_classes=3)
    y_test_onehot = one_hot_encode(y_test, num_classes=3)
    
    # Create and train model
    print("\nInitializing neural network...")
    model = NeuralNetwork(layers=[20, 64, 32, 3], learning_rate=0.01)
    
    print("\nTraining model...")
    history = model.train(X_train, y_train_onehot, epochs=500, batch_size=32)
    
    # Evaluate
    train_accuracy = model.evaluate(X_train, y_train_onehot)
    test_accuracy = model.evaluate(X_test, y_test_onehot)
    
    print(f"\nFinal Results:")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Plot training history
    plot_training_history(history)
    
    print("\n" + "=" * 60)
    print("Key Concepts Demonstrated:")
    print("- Forward propagation through multiple layers")
    print("- Backpropagation algorithm")
    print("- Gradient descent weight updates")
    print("- Activation functions (ReLU, Softmax)")
    print("- Mini-batch training")
    print("=" * 60)

if __name__ == "__main__":
    main()

