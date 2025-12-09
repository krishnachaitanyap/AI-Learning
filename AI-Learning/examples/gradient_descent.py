"""
Gradient Descent Implementation
Demonstrates the core optimization algorithm used in machine learning
"""

import numpy as np
import matplotlib.pyplot as plt

def gradient_descent(f, grad_f, x0, learning_rate=0.1, max_iter=100, tolerance=1e-6):
    """
    Perform gradient descent optimization
    
    Parameters:
    -----------
    f : function
        Objective function to minimize
    grad_f : function
        Gradient function
    x0 : array
        Initial point
    learning_rate : float
        Step size (alpha)
    max_iter : int
        Maximum number of iterations
    tolerance : float
        Convergence tolerance
    
    Returns:
    --------
    x_history : list
        History of x values
    f_history : list
        History of function values
    """
    x = np.array(x0, dtype=float)
    x_history = [x.copy()]
    f_history = [f(x)]
    
    for i in range(max_iter):
        # Compute gradient
        gradient = grad_f(x)
        
        # Update x
        x = x - learning_rate * gradient
        
        # Store history
        x_history.append(x.copy())
        f_history.append(f(x))
        
        # Check convergence
        if np.linalg.norm(gradient) < tolerance:
            print(f"Converged after {i+1} iterations")
            break
    
    return x_history, f_history

# Example 1: Minimize f(x) = x^2
def f1(x):
    """Simple quadratic function"""
    return x[0]**2 + x[1]**2

def grad_f1(x):
    """Gradient of f(x) = x^2"""
    return np.array([2*x[0], 2*x[1]])

# Example 2: Minimize f(x) = (x-3)^2 + 2(y-2)^2
def f2(x):
    """Elliptical function"""
    return (x[0] - 3)**2 + 2*(x[1] - 2)**2

def grad_f2(x):
    """Gradient of elliptical function"""
    return np.array([2*(x[0] - 3), 4*(x[1] - 2)])

# Example 3: Rosenbrock function (common test function)
def rosenbrock(x):
    """Rosenbrock function: f(x,y) = (1-x)^2 + 100(y-x^2)^2"""
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

def grad_rosenbrock(x):
    """Gradient of Rosenbrock function"""
    dx = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
    dy = 200*(x[1] - x[0]**2)
    return np.array([dx, dy])

def visualize_2d(f, x_history, title="Gradient Descent"):
    """Visualize gradient descent path in 2D"""
    # Create grid
    x_range = np.linspace(-2, 5, 100)
    y_range = np.linspace(-2, 5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = f(np.array([X[i, j], Y[i, j]]))
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.contour(X, Y, Z, levels=20, alpha=0.6)
    plt.colorbar(label='Function Value')
    
    # Plot path
    x_path = [x[0] for x in x_history]
    y_path = [x[1] for x in x_history]
    plt.plot(x_path, y_path, 'ro-', markersize=4, linewidth=2, label='Gradient Descent Path')
    plt.plot(x_path[0], y_path[0], 'go', markersize=10, label='Start')
    plt.plot(x_path[-1], y_path[-1], 'bo', markersize=10, label='End')
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    print("=" * 60)
    print("Gradient Descent Examples")
    print("=" * 60)
    
    # Example 1: Simple quadratic
    print("\n1. Minimizing f(x,y) = x^2 + y^2")
    print("-" * 60)
    x0 = np.array([3.0, 4.0])
    x_history, f_history = gradient_descent(f1, grad_f1, x0, learning_rate=0.1)
    print(f"Initial point: {x0}")
    print(f"Final point: {x_history[-1]}")
    print(f"Final value: {f_history[-1]:.6f}")
    print(f"Iterations: {len(x_history) - 1}")
    
    # Example 2: Elliptical function
    print("\n2. Minimizing f(x,y) = (x-3)^2 + 2(y-2)^2")
    print("-" * 60)
    x0 = np.array([0.0, 0.0])
    x_history, f_history = gradient_descent(f2, grad_f2, x0, learning_rate=0.1)
    print(f"Initial point: {x0}")
    print(f"Final point: {x_history[-1]}")
    print(f"Final value: {f_history[-1]:.6f}")
    print(f"Iterations: {len(x_history) - 1}")
    
    # Example 3: Rosenbrock function
    print("\n3. Minimizing Rosenbrock function")
    print("-" * 60)
    x0 = np.array([-1.0, 1.0])
    x_history, f_history = gradient_descent(
        rosenbrock, grad_rosenbrock, x0, 
        learning_rate=0.001, max_iter=10000
    )
    print(f"Initial point: {x0}")
    print(f"Final point: {x_history[-1]}")
    print(f"Final value: {f_history[-1]:.6f}")
    print(f"Iterations: {len(x_history) - 1}")
    
    # Visualize (uncomment to see plots)
    # visualize_2d(f2, x_history, "Gradient Descent: Elliptical Function")
    
    print("\n" + "=" * 60)
    print("Key Concepts Demonstrated:")
    print("- Gradient points in direction of steepest ascent")
    print("- Negative gradient points in direction of steepest descent")
    print("- Learning rate controls step size")
    print("- Too large: may overshoot minimum")
    print("- Too small: slow convergence")
    print("=" * 60)

