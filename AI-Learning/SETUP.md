# Setup Guide for AI Learning Environment

Complete setup instructions for running all tutorials and code examples.

## 🚀 Quick Start

### Option 1: Anaconda (Recommended)

1. **Install Anaconda**
   - Download from: https://www.anaconda.com/products/distribution
   - Follow installation instructions for your OS

2. **Create Environment**
   ```bash
   conda create -n ai-learning python=3.10
   conda activate ai-learning
   ```

3. **Install Dependencies**
   ```bash
   cd AI-Learning
   pip install -r requirements.txt
   ```

4. **Install Jupyter Extensions**
   ```bash
   pip install jupyter-contrib-nbextensions
   jupyter contrib nbextension install --user
   ```

5. **Start Jupyter**
   ```bash
   jupyter notebook
   # or
   jupyter lab
   ```

### Option 2: Virtual Environment

1. **Create Virtual Environment**
   ```bash
   python -m venv ai-learning-env
   
   # On macOS/Linux:
   source ai-learning-env/bin/activate
   
   # On Windows:
   ai-learning-env\Scripts\activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start Jupyter**
   ```bash
   jupyter notebook
   ```

## 📦 Package Installation Details

### Core Packages

```bash
# NumPy & Scientific Computing
pip install numpy scipy pandas matplotlib seaborn

# Machine Learning
pip install scikit-learn xgboost lightgbm

# Deep Learning
pip install torch torchvision transformers datasets

# Computer Vision
pip install opencv-python Pillow albumentations

# NLP
pip install nltk gensim spacy langchain

# Jupyter
pip install jupyter jupyterlab ipykernel
```

### GPU Support (Optional)

**For PyTorch with CUDA:**
```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**For TensorFlow with GPU:**
```bash
pip install tensorflow-gpu
```

**Check GPU Availability:**
```python
import torch
print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

import tensorflow as tf
print(f"TensorFlow GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
```

## 🔧 Additional Setup

### NLTK Data

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

### spaCy Models

```bash
# English model
python -m spacy download en_core_web_sm

# Large English model (optional)
python -m spacy download en_core_web_lg
```

### Hugging Face Models

Models will be downloaded automatically on first use. To pre-download:

```python
from transformers import AutoTokenizer, AutoModel

# BERT
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')

# GPT-2
tokenizer = AutoTokenizer.from_pretrained('gpt2')
model = AutoModel.from_pretrained('gpt2')
```

## 📝 Jupyter Notebook Setup

### Create Kernel

```bash
python -m ipykernel install --user --name ai-learning --display-name "Python (AI Learning)"
```

### Jupyter Extensions

```bash
# Install extensions
pip install jupyter_contrib_nbextensions
jupyter contrib nbextension install --user

# Enable useful extensions
jupyter nbextension enable code_folding/main
jupyter nbextension enable toc2/main
jupyter nbextension enable execute_time/ExecuteTime
```

## 🧪 Verify Installation

Create a test file `test_setup.py`:

```python
import numpy as np
import pandas as pd
import torch
import sklearn
import cv2
import nltk
from transformers import AutoTokenizer

print("✅ All packages imported successfully!")
print(f"NumPy version: {np.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"scikit-learn version: {sklearn.__version__}")
print(f"OpenCV version: {cv2.__version__}")

# Test basic operations
x = np.array([1, 2, 3])
print(f"NumPy test: {x.sum()}")

# Test PyTorch
tensor = torch.tensor([1, 2, 3])
print(f"PyTorch test: {tensor.sum().item()}")
```

Run:
```bash
python test_setup.py
```

## 🐳 Docker Setup (Alternative)

Create `Dockerfile`:

```dockerfile
FROM jupyter/scipy-notebook:latest

USER root
RUN pip install --no-cache-dir -r requirements.txt

USER jovyan
WORKDIR /home/jovyan/work
```

Build and run:
```bash
docker build -t ai-learning .
docker run -p 8888:8888 ai-learning
```

## 🔍 Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure virtual environment is activated
   - Reinstall packages: `pip install --upgrade package-name`

2. **CUDA Issues**
   - Check CUDA version: `nvidia-smi`
   - Install matching PyTorch version

3. **Memory Issues**
   - Reduce batch sizes in code
   - Use smaller models for testing

4. **Jupyter Not Starting**
   - Check if port 8888 is available
   - Try: `jupyter notebook --port 8889`

## 📚 Next Steps

1. ✅ Complete setup
2. 📖 Start with [Mathematics Tutorial](./mathematics/README.md)
3. 💻 Run code examples
4. 🎯 Complete practice exercises

---

**Happy Learning!** 🚀

