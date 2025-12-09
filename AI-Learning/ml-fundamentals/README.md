# Machine Learning Fundamentals

Comprehensive guide to core ML concepts with executable code examples.

## 📑 Table of Contents

1. [Supervised Learning](#supervised-learning)
2. [Unsupervised Learning](#unsupervised-learning)
3. [Model Evaluation](#model-evaluation)
4. [Feature Engineering](#feature-engineering)
5. [Code Examples](#code-examples)

---

## 1. Supervised Learning

### 1.1 Linear Regression

**Concept**: Predict continuous values using linear relationship.

**Mathematical Formulation**:
```
y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Loss Function (MSE)**:
```
L = (1/n) Σ(y_pred - y_true)²
```

**Code Implementation**:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Generate synthetic data
np.random.seed(42)
X = np.random.randn(100, 1) * 10
y = 3 * X.flatten() + 2 + np.random.randn(100) * 2

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse:.2f}")
print(f"R²: {r2:.2f}")
print(f"Weights: {model.coef_}, Bias: {model.intercept_}")

# Visualize
plt.scatter(X_test, y_test, alpha=0.5, label='Actual')
plt.plot(X_test, y_pred, 'r-', label='Predicted')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.title('Linear Regression')
plt.show()
```

### 1.2 Logistic Regression

**Concept**: Binary classification using sigmoid function.

**Mathematical Formulation**:
```
p = σ(wᵀx + b) = 1 / (1 + e^(-wᵀx - b))
```

**Loss Function (Cross-Entropy)**:
```
L = -Σ[y·log(p) + (1-y)·log(1-p)]
```

**Code Implementation**:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Generate classification data
X, y = make_classification(
    n_samples=1000, n_features=2, n_redundant=0,
    n_informative=2, n_clusters_per_class=1, random_state=42
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize decision boundary
def plot_decision_boundary(X, y, model):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Logistic Regression Decision Boundary')
    plt.show()

plot_decision_boundary(X_test, y_test, model)
```

### 1.3 Decision Trees

**Concept**: Tree-based model that splits data based on feature values.

**Code Implementation**:

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Accuracy: {accuracy:.2f}")

# Visualize tree
plt.figure(figsize=(12, 8))
plot_tree(model, filled=True, feature_names=iris.feature_names,
          class_names=iris.target_names)
plt.show()
```

### 1.4 Random Forest

**Concept**: Ensemble of decision trees.

**Code Implementation**:

```python
from sklearn.ensemble import RandomForestClassifier

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Accuracy: {accuracy:.2f}")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)
```

### 1.5 Support Vector Machines (SVM)

**Concept**: Find optimal hyperplane that separates classes.

**Code Implementation**:

```python
from sklearn.svm import SVC

# Train model
model = SVC(kernel='rbf', C=1.0, gamma='scale')
model.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Accuracy: {accuracy:.2f}")
```

---

## 2. Unsupervised Learning

### 2.1 K-Means Clustering

**Concept**: Partition data into k clusters.

**Algorithm**:
1. Initialize k centroids randomly
2. Assign each point to nearest centroid
3. Update centroids to mean of assigned points
4. Repeat until convergence

**Code Implementation**:

```python
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate data
X, y_true = make_blobs(n_samples=300, centers=4, 
                       n_features=2, random_state=42)

# K-Means clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
y_pred = kmeans.fit_predict(X)

# Visualize
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], 
           kmeans.cluster_centers_[:, 1],
           c='red', marker='x', s=200, linewidths=3)
plt.title('K-Means Clustering')
plt.show()

# Elbow method to find optimal k
inertias = []
K_range = range(1, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()
```

### 2.2 Principal Component Analysis (PCA)

**Concept**: Reduce dimensionality while preserving variance.

**Mathematical Formulation**:
```
Y = XW
```
Where W contains eigenvectors of covariance matrix.

**Code Implementation**:

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load data
iris = load_iris()
X = iris.data
y = iris.target

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualize
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.title('PCA: Iris Dataset')
plt.colorbar()
plt.show()

# Explained variance
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Cumulative variance: {np.cumsum(pca.explained_variance_ratio_)}")
```

---

## 3. Model Evaluation

### 3.1 Cross-Validation

**Concept**: Robust evaluation by splitting data multiple times.

**Code Implementation**:

```python
from sklearn.model_selection import cross_val_score, KFold

# K-Fold Cross-Validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)

scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')
print(f"Cross-validation scores: {scores}")
print(f"Mean accuracy: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")
```

### 3.2 Metrics

**Classification Metrics**:

```python
from sklearn.metrics import (accuracy_score, precision_score, 
                            recall_score, f1_score, roc_auc_score,
                            roc_curve, confusion_matrix)

# Binary classification metrics
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision: {precision_score(y_test, y_pred):.2f}")
print(f"Recall: {recall_score(y_test, y_pred):.2f}")
print(f"F1-Score: {f1_score(y_test, y_pred):.2f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.2f}")

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.plot(fpr, tpr, label='ROC Curve')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()
```

**Regression Metrics**:

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R²: {r2_score(y_test, y_pred):.2f}")
```

---

## 4. Feature Engineering

### 4.1 Feature Scaling

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# StandardScaler (z-score normalization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# MinMaxScaler (0-1 normalization)
minmax = MinMaxScaler()
X_minmax = minmax.fit_transform(X)

# RobustScaler (median and IQR)
robust = RobustScaler()
X_robust = robust.fit_transform(X)
```

### 4.2 Feature Selection

```python
from sklearn.feature_selection import SelectKBest, f_classif

# Select top k features
selector = SelectKBest(score_func=f_classif, k=2)
X_selected = selector.fit_transform(X, y)

print(f"Selected features: {selector.get_support()}")
print(f"Feature scores: {selector.scores_}")
```

### 4.3 Handling Categorical Variables

```python
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Label Encoding
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# One-Hot Encoding
onehot = OneHotEncoder(sparse=False)
X_onehot = onehot.fit_transform(X_categorical)
```

---

## 📚 References

### Books
- "Hands-On Machine Learning" by Aurélien Géron
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "The Elements of Statistical Learning" by Hastie, Tibshirani, Friedman

### Papers
- [Random Forests](https://link.springer.com/article/10.1023/A:1010933404324) - Breiman, 2001
- [Support Vector Networks](https://link.springer.com/article/10.1023/A:1022627411411) - Cortes & Vapnik, 1995

### YouTube Videos
- [Machine Learning Course](https://www.youtube.com/playlist?list=PLoROMvV7Bm0p3VzN7QqJ8p0v7Y6Y1Z5Qx) - Stanford CS229
- [scikit-learn Tutorial](https://www.youtube.com/watch?v=pqNCD_5r0IU) - Sentdex
- [ML Crash Course](https://www.youtube.com/playlist?list=PLOU2XLYxmsIIuiBfYad6rFQUapR39HPko) - Google

---

## 💻 Code Examples

See [examples/](../examples/) directory for Jupyter notebooks:
- `linear_regression.ipynb` - Complete linear regression implementation
- `classification.ipynb` - Classification models comparison
- `clustering.ipynb` - Unsupervised learning examples
- `model_evaluation.ipynb` - Evaluation metrics and cross-validation

---

## 🎯 Practice Exercises

1. Implement linear regression from scratch using gradient descent
2. Build a classification pipeline with feature engineering
3. Compare different clustering algorithms on a dataset
4. Perform hyperparameter tuning using grid search

---

**Next**: [Deep Learning Tutorial](../deep-learning/README.md)

