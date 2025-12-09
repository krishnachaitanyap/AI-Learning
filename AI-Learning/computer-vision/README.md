# Computer Vision

Complete guide to computer vision for AI engineers with executable code.

## 📑 Table of Contents

1. [Image Preprocessing](#image-preprocessing)
2. [Convolutional Neural Networks](#convolutional-neural-networks)
3. [Object Detection](#object-detection)
4. [Image Generation](#image-generation)
5. [Video Understanding](#video-understanding)
6. [Code Examples](#code-examples)

---

## 1. Image Preprocessing

### 1.1 Basic Operations

```python
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Load image
image = cv2.imread('image.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize
resized = cv2.resize(image_rgb, (224, 224))

# Normalize
normalized = resized.astype(np.float32) / 255.0

# Data augmentation
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])
```

### 1.2 Image Augmentation

```python
import albumentations as A

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.GaussNoise(p=0.2),
    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3)
])

augmented = transform(image=image)['image']
```

---

## 2. Convolutional Neural Networks

### 2.1 CNN for Image Classification

```python
import torch
import torch.nn as nn
import torchvision.models as models

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

### 2.2 Transfer Learning

```python
# Load pre-trained ResNet
model = models.resnet50(pretrained=True)

# Freeze early layers
for param in list(model.parameters())[:-10]:
    param.requires_grad = False

# Replace classifier
num_classes = 10
model.fc = nn.Linear(model.fc.in_features, num_classes)
```

---

## 3. Object Detection

### 3.1 YOLO (You Only Look Once)

```python
from ultralytics import YOLO

# Load pre-trained YOLO
model = YOLO('yolov8n.pt')  # nano version

# Detect objects
results = model('image.jpg')

# Visualize
results[0].show()

# Get detections
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        bbox = box.xyxy[0].tolist()
        print(f"Class: {cls}, Confidence: {conf:.2f}, BBox: {bbox}")
```

### 3.2 Faster R-CNN

```python
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# Load pre-trained model
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Inference
with torch.no_grad():
    predictions = model([image_tensor])

# Extract results
boxes = predictions[0]['boxes']
labels = predictions[0]['labels']
scores = predictions[0]['scores']
```

---

## 4. Image Generation

### 4.1 GANs (Generative Adversarial Networks)

```python
class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_channels=3):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(128, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self, img_channels=3):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(img_channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, img):
        return self.model(img).view(-1, 1)
```

### 4.2 Diffusion Models

```python
from diffusers import StableDiffusionPipeline
import torch

# Load Stable Diffusion
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# Generate image
prompt = "a beautiful landscape with mountains and lake"
image = pipe(prompt).images[0]
image.save("generated_image.png")
```

---

## 5. Video Understanding

### 5.1 Video Classification

```python
import torchvision.models.video as video_models

# 3D CNN for video
model = video_models.r3d_18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Process video frames
def process_video(video_path, num_frames=16):
    frames = extract_frames(video_path, num_frames)
    frames_tensor = torch.stack([transform(frame) for frame in frames])
    frames_tensor = frames_tensor.unsqueeze(0)  # Add batch dimension
    return frames_tensor
```

### 5.2 Action Recognition

```python
# Using pre-trained model
model = video_models.mc3_18(pretrained=True)

# Video input: (batch, channels, frames, height, width)
video = torch.randn(1, 3, 16, 112, 112)
output = model(video)
```

---

## 📚 References

### Books
- "Deep Learning for Computer Vision" by Rajalingappaa Shanmugamani
- "Computer Vision: Algorithms and Applications" by Richard Szeliski

### Papers
- [ImageNet Classification](https://arxiv.org/abs/1512.03385) - ResNet, He et al., 2015
- [YOLO](https://arxiv.org/abs/1506.02640) - Redmon et al., 2016
- [GANs](https://arxiv.org/abs/1406.2661) - Goodfellow et al., 2014
- [Diffusion Models](https://arxiv.org/abs/2006.11239) - Ho et al., 2020

### YouTube Videos
- [CS231n](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3DO8Gvm) - Stanford
- [YOLO Explained](https://www.youtube.com/watch?v=MPU2HistivI) - The AI Guy
- [GANs Tutorial](https://www.youtube.com/watch?v=JN6H4rQvwgY) - Aladdin Persson
- [Diffusion Models](https://www.youtube.com/watch?v=HoKDTa5jHvg) - AI Coffee Break

---

## 💻 Code Examples

See [examples/](../examples/) directory:
- `cnn_classification.py` - Image classification with CNN
- `object_detection.py` - YOLO object detection
- `gan_training.py` - Train GAN from scratch
- `video_classification.py` - Video action recognition

---

## 🎯 Practice Exercises

1. Build an image classifier for CIFAR-10
2. Implement object detection on custom dataset
3. Train a GAN to generate faces
4. Create a video action recognition system
5. Build an image segmentation model

---

**Next**: [Reinforcement Learning Tutorial](../reinforcement-learning/README.md)

