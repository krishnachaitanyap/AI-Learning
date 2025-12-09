"""
Linear Regression from Scratch
Complete implementation with gradient descent
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

class LinearRegression:
    """Linear Regression implementation from scratch"""
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        """
        Train the linear regression model
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.n_iterations):
            # Predictions
            y_pred = X @ self.weights + self.bias
            
            # Compute gradients
            dw = (1/n_samples) * X.T @ (y_pred - y)
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Compute cost (MSE)
            cost = np.mean((y_pred - y) ** 2)
            self.cost_history.append(cost)
            
            # Print progress every 100 iterations
            if (i + 1) % 100 == 0:
                print(f"Iteration {i+1}: Cost = {cost:.4f}")
    
    def predict(self, X):
        """
        Make predictions
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        
        Returns:
        --------
        y_pred : array, shape (n_samples,)
            Predictions
        """
        return X @ self.weights + self.bias
    
    def plot_cost_history(self):
        """Plot cost function over iterations"""
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(self.cost_history)), self.cost_history)
        plt.xlabel('Iteration')
        plt.ylabel('Cost (MSE)')
        plt.title('Cost Function Over Iterations')
        plt.grid(True)
        plt.show()

def main():
    # Generate synthetic data
    print("=" * 60)
    print("Linear Regression from Scratch")
    print("=" * 60)
    
    X, y = make_regression(n_samples=100, n_features=1, 
                           noise=10, random_state=42)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    print("\nTraining model...")
    model = LinearRegression(learning_rate=0.01, n_iterations=1000)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate
    mse = np.mean((y_test - y_pred) ** 2)
    rmse = np.sqrt(mse)
    r2 = 1 - (np.sum((y_test - y_pred) ** 2) / 
              np.sum((y_test - np.mean(y_test)) ** 2))
    
    print(f"\nModel Performance:")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.2f}")
    print(f"\nWeights: {model.weights[0]:.2f}")
    print(f"Bias: {model.bias:.2f}")
    
    # Visualize
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Data and predictions
    plt.subplot(1, 2, 1)
    plt.scatter(X_test, y_test, alpha=0.5, label='Actual')
    plt.plot(X_test, y_pred, 'r-', linewidth=2, label='Predicted')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Linear Regression Predictions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Cost history
    plt.subplot(1, 2, 2)
    model.plot_cost_history()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

