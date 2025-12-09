# Programming Fundamentals for AI Engineers

Master the programming skills essential for AI engineering at top tech companies.

## 📑 Table of Contents

1. [Python Essentials](#python-essentials)
2. [NumPy & Scientific Computing](#numpy--scientific-computing)
3. [Data Manipulation with Pandas](#data-manipulation-with-pandas)
4. [Visualization with Matplotlib](#visualization-with-matplotlib)
5. [Object-Oriented Programming](#object-oriented-programming)
6. [Performance Optimization](#performance-optimization)
7. [Code Examples](#code-examples)

---

## 1. Python Essentials

### 1.1 Data Types & Structures

**Lists, Tuples, Dictionaries, Sets**

```python
# Lists - mutable, ordered
my_list = [1, 2, 3, 4, 5]
my_list.append(6)
my_list[0] = 10

# Tuples - immutable, ordered
my_tuple = (1, 2, 3)
# my_tuple[0] = 10  # Error!

# Dictionaries - key-value pairs
my_dict = {'name': 'Alice', 'age': 30}
my_dict['city'] = 'NYC'

# Sets - unique elements, unordered
my_set = {1, 2, 3, 3}  # {1, 2, 3}
```

### 1.2 List Comprehensions

**Efficient way to create lists**

```python
# Traditional way
squares = []
for x in range(10):
    squares.append(x**2)

# List comprehension
squares = [x**2 for x in range(10)]

# With condition
even_squares = [x**2 for x in range(10) if x % 2 == 0]

# Nested
matrix = [[i*j for j in range(3)] for i in range(3)]
```

### 1.3 Functions & Lambda

```python
# Regular function
def add(x, y):
    return x + y

# Lambda function
add_lambda = lambda x, y: x + y

# Higher-order functions
numbers = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, numbers))
evens = list(filter(lambda x: x % 2 == 0, numbers))
```

### 1.4 Generators

**Memory-efficient iteration**

```python
# Generator function
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

# Generator expression
squares_gen = (x**2 for x in range(10))
```

---

## 2. NumPy & Scientific Computing

NumPy is the foundation for numerical computing in Python.

### 2.1 Array Creation

```python
import numpy as np

# Create arrays
arr1 = np.array([1, 2, 3, 4, 5])
arr2 = np.zeros((3, 4))  # 3x4 matrix of zeros
arr3 = np.ones((2, 3))   # 2x3 matrix of ones
arr4 = np.random.randn(5, 5)  # Random normal distribution
arr5 = np.arange(0, 10, 0.5)  # Like range but with floats
arr6 = np.linspace(0, 1, 100)  # 100 evenly spaced values
```

### 2.2 Array Operations

```python
# Element-wise operations
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a + b)  # [5, 7, 9]
print(a * b)  # [4, 10, 18]
print(a ** 2)  # [1, 4, 9]

# Matrix multiplication
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)  # Matrix multiplication
print(np.dot(A, B))  # Same as above

# Broadcasting
a = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])
print(a + b)  # Broadcasting: adds b to each row
```

### 2.3 Array Indexing & Slicing

```python
arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])

# Indexing
print(arr[0, 0])  # First element
print(arr[1, :])  # Second row
print(arr[:, 2])  # Third column

# Slicing
print(arr[0:2, 1:3])  # Submatrix

# Boolean indexing
mask = arr > 5
print(arr[mask])  # All elements > 5
```

### 2.4 Linear Algebra Operations

```python
# Dot product
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
dot_product = np.dot(a, b)

# Matrix operations
A = np.random.randn(3, 3)
eigenvals, eigenvecs = np.linalg.eig(A)
determinant = np.linalg.det(A)
inverse = np.linalg.inv(A)

# SVD
U, s, Vt = np.linalg.svd(A)
```

---

## 3. Data Manipulation with Pandas

Pandas is essential for data preprocessing in ML.

### 3.1 DataFrames

```python
import pandas as pd

# Create DataFrame
data = {
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'city': ['NYC', 'LA', 'Chicago']
}
df = pd.DataFrame(data)

# Read from CSV
df = pd.read_csv('data.csv')

# Basic operations
print(df.head())  # First 5 rows
print(df.info())  # Data types and info
print(df.describe())  # Statistical summary
```

### 3.2 Data Selection & Filtering

```python
# Select columns
df['name']  # Single column
df[['name', 'age']]  # Multiple columns

# Filter rows
df[df['age'] > 30]  # Age > 30
df[(df['age'] > 30) & (df['city'] == 'NYC')]  # Multiple conditions

# iloc and loc
df.iloc[0:5, 0:2]  # Integer-based indexing
df.loc[0:5, 'name':'age']  # Label-based indexing
```

### 3.3 Data Cleaning

```python
# Handle missing values
df.dropna()  # Remove rows with NaN
df.fillna(0)  # Fill NaN with 0
df.fillna(df.mean())  # Fill with mean

# Remove duplicates
df.drop_duplicates()

# Data types
df['age'] = df['age'].astype(int)
```

### 3.4 Grouping & Aggregation

```python
# Group by
df.groupby('city')['age'].mean()  # Average age by city
df.groupby('city').agg({'age': 'mean', 'salary': 'sum'})

# Pivot tables
df.pivot_table(values='age', index='city', columns='department')
```

---

## 4. Visualization with Matplotlib

### 4.1 Basic Plotting

```python
import matplotlib.pyplot as plt
import numpy as np

# Line plot
x = np.linspace(0, 10, 100)
y = np.sin(x)
plt.plot(x, y)
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.title('Sine Wave')
plt.show()

# Scatter plot
x = np.random.randn(100)
y = np.random.randn(100)
plt.scatter(x, y, alpha=0.5)
plt.show()

# Histogram
data = np.random.randn(1000)
plt.hist(data, bins=30)
plt.show()
```

### 4.2 Subplots

```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(x, y)
axes[0, 1].scatter(x, y)
axes[1, 0].hist(data)
axes[1, 1].bar(['A', 'B', 'C'], [1, 2, 3])
plt.tight_layout()
plt.show()
```

---

## 5. Object-Oriented Programming

### 5.1 Classes & Objects

```python
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weights1 = np.random.randn(input_size, hidden_size)
        self.weights2 = np.random.randn(hidden_size, output_size)
    
    def forward(self, x):
        self.hidden = np.tanh(x @ self.weights1)
        output = self.hidden @ self.weights2
        return output
    
    def backward(self, x, y, output):
        # Backpropagation logic
        pass

# Usage
nn = NeuralNetwork(10, 5, 2)
output = nn.forward(np.random.randn(1, 10))
```

---

## 6. Performance Optimization

### 6.1 Vectorization

```python
# Slow: Python loops
result = []
for i in range(1000000):
    result.append(i * 2)

# Fast: NumPy vectorization
result = np.arange(1000000) * 2
```

### 6.2 Caching

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
```

---

## 📚 References

### Books
- "Python for Data Analysis" by Wes McKinney
- "Effective Python" by Brett Slatkin

### Documentation
- [Python Official Docs](https://docs.python.org/3/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

### YouTube Videos
- [Python for Everybody](https://www.youtube.com/playlist?list=PLlRFEj9H3Oj7Bp8-DfGpfAfDBiblRfl5p) - University of Michigan
- [NumPy Tutorial](https://www.youtube.com/watch?v=QUT1VHiLmmI) - Corey Schafer
- [Pandas Tutorial](https://www.youtube.com/watch?v=vmEHCJofslg) - Corey Schafer

---

## 💻 Code Examples

See [examples/](./examples/) directory for executable Jupyter notebooks:
- `python_basics.ipynb` - Python fundamentals
- `numpy_tutorial.ipynb` - NumPy operations
- `pandas_tutorial.ipynb` - Data manipulation
- `visualization.ipynb` - Matplotlib examples

---

## 🎯 Practice Exercises

1. Implement a matrix multiplication function using only Python lists
2. Create a DataFrame from a dictionary and perform data cleaning
3. Visualize a dataset with multiple plot types
4. Build a simple neural network class from scratch

---

**Next**: [ML Fundamentals Tutorial](../ml-fundamentals/README.md)

