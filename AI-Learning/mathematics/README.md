# Mathematics for AI Engineers

This comprehensive guide covers the mathematical foundations essential for AI and machine learning.

## 📑 Table of Contents

1. [Linear Algebra](#linear-algebra)
2. [Calculus](#calculus)
3. [Optimization](#optimization)

---

## 1. Linear Algebra

Linear algebra is the foundation of machine learning. Neural networks are essentially matrix operations!

### 1.1 Vectors

**Definition**: A vector is an ordered collection of numbers (scalars).

```
v = [v₁, v₂, v₃, ..., vₙ]
```

**Geometric Representation**:
```
     y
     ↑
     |     • (x, y)
     |    /
     |   /
     |  /
     | /
     └─────────→ x
```

**Key Operations**:

1. **Vector Addition**:
   ```
   u + v = [u₁+v₁, u₂+v₂, ..., uₙ+vₙ]
   ```
   ```
   u = [2, 3]
   v = [1, 4]
   u + v = [3, 7]
   ```

2. **Scalar Multiplication**:
   ```
   c·v = [c·v₁, c·v₂, ..., c·vₙ]
   ```
   ```
   3·[2, 3] = [6, 9]
   ```

3. **Dot Product (Inner Product)**:
   ```
   u · v = u₁v₁ + u₂v₂ + ... + uₙvₙ = Σᵢ uᵢvᵢ
   ```
   ```
   [2, 3] · [1, 4] = 2·1 + 3·4 = 2 + 12 = 14
   ```

   **Geometric Meaning**: 
   - `u · v = ||u|| ||v|| cos(θ)`
   - Measures how aligned two vectors are
   - If `u · v = 0`, vectors are orthogonal (perpendicular)

4. **Vector Norm (Magnitude)**:
   ```
   ||v|| = √(v₁² + v₂² + ... + vₙ²) = √(v · v)
   ```
   ```
   ||[3, 4]|| = √(9 + 16) = √25 = 5
   ```

### 1.2 Matrices

**Definition**: A matrix is a rectangular array of numbers arranged in rows and columns.

```
A = [a₁₁  a₁₂  ...  a₁ₙ]
    [a₂₁  a₂₂  ...  a₂ₙ]
    [...  ...  ...  ...]
    [aₘ₁  aₘ₂  ...  aₘₙ]
```

**Dimensions**: An m×n matrix has m rows and n columns.

**Key Operations**:

1. **Matrix Addition** (same dimensions):
   ```
   (A + B)ᵢⱼ = Aᵢⱼ + Bᵢⱼ
   ```

2. **Matrix Multiplication**:
   ```
   C = A × B
   Cᵢⱼ = Σₖ Aᵢₖ · Bₖⱼ
   ```
   
   **Important**: 
   - A (m×n) × B (n×p) = C (m×p)
   - Number of columns of A must equal rows of B
   
   **Example**:
   ```
   [1 2]   [5 6]   [1·5+2·7  1·6+2·8]   [19 22]
   [3 4] × [7 8] = [3·5+4·7  3·6+4·8] = [43 50]
   ```

3. **Matrix Transpose**:
   ```
   (Aᵀ)ᵢⱼ = Aⱼᵢ
   ```
   ```
   [1 2 3]ᵀ   [1 4]
   [4 5 6]  = [2 5]
              [3 6]
   ```

4. **Matrix-Vector Multiplication**:
   ```
   y = Ax
   yᵢ = Σⱼ Aᵢⱼ · xⱼ
   ```
   
   This is fundamental in neural networks! Each layer computes `y = Wx + b`.

### 1.3 Special Matrices

1. **Identity Matrix** (I):
   ```
   I = [1  0  0]
       [0  1  0]
       [0  0  1]
   ```
   - Property: `AI = IA = A`

2. **Diagonal Matrix**:
   ```
   D = [d₁  0   0 ]
       [0   d₂  0 ]
       [0   0   d₃]
   ```

3. **Symmetric Matrix**: `A = Aᵀ`

4. **Orthogonal Matrix**: `AᵀA = AAᵀ = I`
   - Columns are orthonormal vectors
   - Preserves distances and angles

### 1.4 Determinant

**Definition**: The determinant is a scalar value that encodes information about a square matrix.

For 2×2 matrix:
```
det([a b]) = ad - bc
    [c d])
```

**Geometric Meaning**: 
- Absolute value = area (2D) or volume (3D) of parallelepiped formed by column vectors
- Sign indicates orientation

**Properties**:
- `det(AB) = det(A) · det(B)`
- `det(Aᵀ) = det(A)`
- If `det(A) = 0`, matrix is **singular** (not invertible)

### 1.5 Matrix Inverse

**Definition**: For square matrix A, the inverse A⁻¹ satisfies:
```
A · A⁻¹ = A⁻¹ · A = I
```

**Existence**: A⁻¹ exists if and only if `det(A) ≠ 0` (A is non-singular).

For 2×2 matrix:
```
A⁻¹ = (1/det(A)) · [ d  -b]
                   [-c   a]
```

**Use Case**: Solving linear systems `Ax = b`:
```
x = A⁻¹b
```

### 1.6 Eigenvalues and Eigenvectors

**Definition**: For matrix A, if there exists vector v and scalar λ such that:
```
Av = λv
```
Then:
- λ is an **eigenvalue**
- v is an **eigenvector**

**How to Find**:
1. Solve: `det(A - λI) = 0` (characteristic equation)
2. For each eigenvalue λ, solve: `(A - λI)v = 0`

**Example**:
```
A = [2 1]
    [0 3]

det([2-λ  1 ]) = (2-λ)(3-λ) = 0
    [0    3-λ])

Eigenvalues: λ₁ = 2, λ₂ = 3

For λ₁ = 2:
[0 1][v₁] = [0]  →  v₁ = [1]
[0 1][v₂]   [0]          [0]

For λ₂ = 3:
[-1 1][v₁] = [0]  →  v₂ = [1]
[0  0][v₂]   [0]          [1]
```

**Applications in AI**:
- **PCA (Principal Component Analysis)**: Uses eigenvectors of covariance matrix
- **PageRank**: Uses dominant eigenvector
- **Neural Networks**: Understanding gradient flow

### 1.7 Singular Value Decomposition (SVD)

**Definition**: Any matrix A (m×n) can be decomposed as:
```
A = UΣVᵀ
```

Where:
- U: m×m orthogonal matrix (left singular vectors)
- Σ: m×n diagonal matrix (singular values)
- V: n×n orthogonal matrix (right singular vectors)

**Visual Representation**:
```
A = U × Σ × Vᵀ
     ↓   ↓   ↓
   [u₁] [σ₁] [v₁]
   [u₂] [σ₂] [v₂]
   [u₃] [σ₃] [v₃]
```

**Applications**:
- **Dimensionality Reduction**: Keep top k singular values
- **Matrix Compression**: Approximate A with fewer terms
- **Image Processing**: Denoising, compression
- **Recommendation Systems**: Collaborative filtering

### 1.8 Matrix Rank

**Definition**: The rank of a matrix is the maximum number of linearly independent rows (or columns).

**Properties**:
- `rank(A) ≤ min(m, n)`
- `rank(A) = rank(Aᵀ)`
- If `rank(A) = min(m, n)`, matrix is **full rank**

**Geometric Meaning**: Dimension of the vector space spanned by columns/rows.

### 1.9 Applications in Neural Networks

**Forward Pass**:
```
Layer 1: h₁ = ReLU(W₁x + b₁)
Layer 2: h₂ = ReLU(W₂h₁ + b₂)
Output:  y = W₃h₂ + b₃
```

Where:
- W₁, W₂, W₃ are weight matrices
- b₁, b₂, b₃ are bias vectors
- Matrix multiplication: `Wx` computes linear combination

**Backward Pass (Gradient Computation)**:
```
∂L/∂W = (∂L/∂y) · (∂y/∂W)
```

Uses chain rule and matrix calculus!

---

## 2. Calculus

Calculus is essential for optimization in machine learning, especially gradient descent.

### 2.1 Derivatives

**Definition**: The derivative measures the rate of change of a function.

```
f'(x) = lim(h→0) [f(x+h) - f(x)] / h
```

**Geometric Meaning**: Slope of the tangent line at point x.

```
     f(x)
      |
      |     ╱
      |    ╱
      |   ╱
      |  ╱
      | ╱
      └─────────→ x
```

**Common Derivatives**:

| Function | Derivative |
|----------|-----------|
| xⁿ | nxⁿ⁻¹ |
| eˣ | eˣ |
| ln(x) | 1/x |
| sin(x) | cos(x) |
| cos(x) | -sin(x) |

**Rules**:

1. **Sum Rule**: `(f + g)' = f' + g'`
2. **Product Rule**: `(fg)' = f'g + fg'`
3. **Quotient Rule**: `(f/g)' = (f'g - fg')/g²`
4. **Chain Rule**: `(f(g(x)))' = f'(g(x)) · g'(x)`

**Example**:
```
f(x) = (x² + 1)³
f'(x) = 3(x² + 1)² · 2x = 6x(x² + 1)²
```

### 2.2 Partial Derivatives

**Definition**: For function f(x₁, x₂, ..., xₙ), the partial derivative with respect to xᵢ:
```
∂f/∂xᵢ = lim(h→0) [f(x₁, ..., xᵢ+h, ..., xₙ) - f(x₁, ..., xᵢ, ..., xₙ)] / h
```

**Example**:
```
f(x, y) = x²y + 3xy²
∂f/∂x = 2xy + 3y²
∂f/∂y = x² + 6xy
```

### 2.3 Gradient

**Definition**: The gradient is a vector of all partial derivatives.

```
∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]ᵀ
```

**Example**:
```
f(x, y) = x² + y²
∇f = [2x, 2y]ᵀ
```

**Geometric Meaning**: 
- Points in direction of steepest ascent
- Magnitude = rate of change in that direction
- Perpendicular to level curves (contour lines)

```
     y
     ↑
     |    ╱╱╱
     |   ╱╱╱╱
     |  ╱╱╱╱╱
     | ╱╱╱╱╱╱
     └─────────→ x
     Contour lines (level curves)
```

### 2.4 Chain Rule for Multivariable Functions

For `f(g(x))` where f: ℝᵐ → ℝ and g: ℝⁿ → ℝᵐ:

```
∂f/∂xᵢ = Σⱼ (∂f/∂gⱼ) · (∂gⱼ/∂xᵢ)
```

**Matrix Form**:
```
∇ₓf = (∇gf)ᵀ · Jg
```

Where Jg is the Jacobian matrix of g.

### 2.5 Jacobian Matrix

**Definition**: For function f: ℝⁿ → ℝᵐ, the Jacobian is:
```
J = [∂f₁/∂x₁  ∂f₁/∂x₂  ...  ∂f₁/∂xₙ]
    [∂f₂/∂x₁  ∂f₂/∂x₂  ...  ∂f₂/∂xₙ]
    [...      ...      ...  ...     ]
    [∂fₘ/∂x₁  ∂fₘ/∂x₂  ...  ∂fₘ/∂xₙ]
```

**Example**:
```
f(x, y) = [x²y]
          [x + y²]

J = [2xy  x²]
    [1    2y]
```

### 2.6 Hessian Matrix

**Definition**: For function f: ℝⁿ → ℝ, the Hessian is the matrix of second partial derivatives:

```
H = [∂²f/∂x₁²    ∂²f/∂x₁∂x₂  ...  ∂²f/∂x₁∂xₙ]
    [∂²f/∂x₂∂x₁  ∂²f/∂x₂²    ...  ∂²f/∂x₂∂xₙ]
    [...         ...          ...  ...        ]
    [∂²f/∂xₙ∂x₁  ∂²f/∂xₙ∂x₂  ...  ∂²f/∂xₙ²  ]
```

**Properties**:
- Symmetric (if f is twice continuously differentiable)
- Used in second-order optimization methods (Newton's method)

**Example**:
```
f(x, y) = x²y + xy²
H = [2y  2x+2y]
    [2x+2y  2x]
```

### 2.7 Critical Points and Optimization

**Critical Point**: Where `∇f = 0` (all partial derivatives are zero).

**Second Derivative Test**:
- If H is **positive definite** (all eigenvalues > 0): **Local minimum**
- If H is **negative definite** (all eigenvalues < 0): **Local maximum**
- If H has mixed signs: **Saddle point**

**Visual Representation**:
```
Minimum:        Maximum:        Saddle:
    ╱╲              ╲╱              ╱╲
   ╱  ╲            ╱  ╲            ╱  ╲
  ╱    ╲          ╱    ╲          ╱    ╲
```

### 2.8 Gradient Descent

**Algorithm**: Iteratively move in direction opposite to gradient.

```
xₙ₊₁ = xₙ - α · ∇f(xₙ)
```

Where:
- α (alpha) is the **learning rate**
- Negative sign moves in direction of steepest descent

**Visualization**:
```
     f(x)
      |
      |     ╱╲
      |    ╱  ╲
      |   ╱    ╲
      |  ╱      ╲
      | ╱        ╲
      └────────────→ x
      
      Start → → → → → Minimum
```

**In Neural Networks**:
```
θₙ₊₁ = θₙ - α · ∇L(θₙ)
```

Where:
- θ = model parameters (weights, biases)
- L = loss function
- α = learning rate

**Variants**:
- **SGD (Stochastic Gradient Descent)**: Use random subset of data
- **Momentum**: Add velocity term
- **Adam**: Adaptive learning rate

### 2.9 Backpropagation

**Chain Rule Application**: Compute gradients through neural network layers.

**Forward Pass**:
```
z₁ = W₁x + b₁
a₁ = σ(z₁)
z₂ = W₂a₁ + b₂
a₂ = σ(z₂)
L = loss(a₂, y)
```

**Backward Pass**:
```
∂L/∂a₂ = ∂loss/∂a₂
∂L/∂z₂ = (∂L/∂a₂) · σ'(z₂)
∂L/∂W₂ = (∂L/∂z₂) · a₁ᵀ
∂L/∂a₁ = W₂ᵀ · (∂L/∂z₂)
∂L/∂z₁ = (∂L/∂a₁) · σ'(z₁)
∂L/∂W₁ = (∂L/∂z₁) · xᵀ
```

This is the **backpropagation algorithm**!

---

## 3. Optimization

Optimization is at the heart of machine learning - we optimize loss functions to train models.

### 3.1 Unconstrained Optimization

**Problem**: Find `x*` that minimizes `f(x)`.

**Necessary Condition**: `∇f(x*) = 0`

**Sufficient Condition**: `∇f(x*) = 0` and `H(x*)` is positive definite.

### 3.2 Constrained Optimization

**Problem**: Minimize `f(x)` subject to `g(x) = 0` and `h(x) ≤ 0`.

**Lagrange Multipliers**:

For equality constraints `g(x) = 0`:
```
L(x, λ) = f(x) - λᵀg(x)
```

Solve: `∇ₓL = 0` and `∇λL = 0`

**KKT Conditions** (for inequality constraints):

1. Stationarity: `∇f(x*) = Σᵢ λᵢ∇gᵢ(x*) + Σⱼ μⱼ∇hⱼ(x*)`
2. Primal feasibility: `g(x*) = 0`, `h(x*) ≤ 0`
3. Dual feasibility: `μⱼ ≥ 0`
4. Complementary slackness: `μⱼhⱼ(x*) = 0`

### 3.3 Convex Optimization

**Convex Function**: For all x, y and λ ∈ [0, 1]:
```
f(λx + (1-λ)y) ≤ λf(x) + (1-λ)f(y)
```

**Visual Representation**:
```
Convex:          Non-convex:
    ╱╲              ╱╲╱
   ╱  ╲            ╱  ╲
  ╱    ╲          ╱    ╲
```

**Properties**:
- Any local minimum is a global minimum
- Gradient descent converges to global minimum
- Many ML loss functions are convex (MSE, cross-entropy)

### 3.4 Common Optimization Algorithms

1. **Gradient Descent**:
   ```
   xₙ₊₁ = xₙ - α∇f(xₙ)
   ```

2. **Momentum**:
   ```
   vₙ₊₁ = βvₙ + α∇f(xₙ)
   xₙ₊₁ = xₙ - vₙ₊₁
   ```

3. **Adam** (Adaptive Moment Estimation):
   ```
   mₙ = β₁mₙ₋₁ + (1-β₁)∇f(xₙ)
   vₙ = β₂vₙ₋₁ + (1-β₂)(∇f(xₙ))²
   m̂ₙ = mₙ / (1-β₁ⁿ)
   v̂ₙ = vₙ / (1-β₂ⁿ)
   xₙ₊₁ = xₙ - α · m̂ₙ / (√v̂ₙ + ε)
   ```

### 3.5 Learning Rate Scheduling

**Fixed**: `α = constant`

**Decay**: `αₙ = α₀ / (1 + decay_rate · n)`

**Exponential**: `αₙ = α₀ · decay_rateⁿ`

**Step**: `αₙ = α₀ · decay_rate^(floor(n/step_size))`

**Warmup**: Gradually increase learning rate at start.

---

## 📚 Practice Problems

1. Compute the gradient of `f(x, y) = x²y + e^(xy)`
2. Find eigenvalues and eigenvectors of `[[3, 1], [0, 2]]`
3. Perform SVD on `[[1, 2], [3, 4]]`
4. Implement gradient descent for `f(x) = x² + 2x + 1`
5. Derive backpropagation for a 2-layer neural network

---

## 🔗 Next Steps

- Review [Statistics Tutorial](../statistics/README.md)
- Practice with [Exercises](../exercises/)
- Implement algorithms in [Examples](../examples/)

