# 👕 Fashion MNIST Classification using CNN

A Deep Learning project for classifying clothing images from the **Fashion MNIST dataset** using a **Convolutional Neural Network (CNN)** built with **TensorFlow and Keras**.

The goal of this project is to understand how CNNs learn spatial features from images and use those features for multi-class image classification.

---

## 📌 Project Overview

Fashion MNIST contains grayscale images of clothing items belonging to 10 different categories.

In this project, I:

- Loaded and explored the Fashion MNIST dataset
- Reshaped images for CNN input
- Normalized pixel values
- Built a Convolutional Neural Network
- Used Batch Normalization for stable training
- Used ReLU activation for non-linearity
- Used MaxPooling for spatial downsampling
- Used Dropout to reduce overfitting
- Trained the model using the Adam optimizer
- Used Early Stopping to prevent unnecessary training
- Evaluated the model on unseen test data
- Tested the trained model on individual images

---

## 🧠 Problem Statement

Given a **28 × 28 grayscale image** of a clothing item, predict which of the 10 Fashion MNIST categories it belongs to.

This is a **multi-class image classification problem**.

---

## 📊 Dataset

**Fashion MNIST**

| Property | Value |
|---|---:|
| Training Images | 60,000 |
| Test Images | 10,000 |
| Image Size | 28 × 28 |
| Channels | 1 (Grayscale) |
| Number of Classes | 10 |

### Classes

| Label | Class |
|---:|---|
| 0 | T-shirt / Top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle Boot |

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Jupyter Notebook

---

## 📂 Project Structure

```text
Fashion-Mnist-Dense-NeuralNetwork-CNN-
│
├── FashionMnist_CNN.ipynb
├── README.md
└── LICENSE
⚙️ Data Preprocessing
1. Reshaping

The original Fashion MNIST images have the shape:

(28, 28)

CNNs expect image data in the format:

(height, width, channels)

Therefore, the images were reshaped to:

(28, 28, 1)

The 1 represents the grayscale channel.

2. Normalization

Original pixel values range from:

0 - 255

They were normalized to:

0 - 1

using:

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

Normalization helps the neural network train more efficiently.

🏗️ CNN Architecture

The model consists of two convolutional blocks followed by fully connected layers.

Input Image
28 × 28 × 1
      │
      ▼
Conv2D
32 Filters
3 × 3 Kernel
      │
      ▼
Batch Normalization
      │
      ▼
ReLU
      │
      ▼
MaxPooling
2 × 2
      │
      ▼
Conv2D
64 Filters
3 × 3 Kernel
      │
      ▼
Batch Normalization
      │
      ▼
ReLU
      │
      ▼
MaxPooling
2 × 2
      │
      ▼
Flatten
      │
      ▼
Dense
128 Neurons
      │
      ▼
Batch Normalization
      │
      ▼
ReLU
      │
      ▼
Dropout
0.5
      │
      ▼
Dense
10 Neurons
      │
      ▼
Softmax
      │
      ▼
Class Prediction
🔍 Model Configuration
model = Sequential([

    Conv2D(
        32,
        (3, 3),
        padding="same",
        input_shape=(28, 28, 1)
    ),

    BatchNormalization(),
    Activation("relu"),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        padding="same"
    ),

    BatchNormalization(),
    Activation("relu"),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128),

    BatchNormalization(),
    Activation("relu"),

    Dropout(0.5),

    Dense(10, activation="softmax")
])
📐 Feature Map Dimensions

The CNN progressively reduces the spatial dimensions while increasing the number of feature maps.

Input
28 × 28 × 1
     ↓
Conv2D
28 × 28 × 32
     ↓
MaxPooling
14 × 14 × 32
     ↓
Conv2D
14 × 14 × 64
     ↓
MaxPooling
7 × 7 × 64
     ↓
Flatten
3136
     ↓
Dense
128
     ↓
Output
10

This allows the CNN to learn increasingly complex visual patterns.

🧩 Important Concepts
Convolution

Convolutional layers use learnable filters to detect visual patterns such as:

Edges
Corners
Textures
Shapes
More complex patterns

The first convolutional layer uses 32 filters, while the second uses 64 filters.

ReLU Activation

ReLU introduces non-linearity into the network.

Formula:

ReLU(x) = max(0, x)

It allows the network to learn complex relationships instead of behaving like a simple linear model.

MaxPooling

MaxPooling reduces the spatial dimensions of feature maps.

A:

2 × 2

pooling window is used in this model.

It helps:

Reduce computation
Reduce spatial dimensions
Retain important features
Provide some translation robustness
Batch Normalization

Batch Normalization normalizes intermediate activations during training.

It can help:

Stabilize training
Improve convergence
Allow more reliable optimization

Batch Normalization is used after both convolutional layers and the dense layer.

Dropout

The model uses:

Dropout(0.5)

This randomly disables 50% of the selected neurons during training.

Its purpose is to reduce overfitting and improve generalization.

Softmax

The final layer contains:

10 neurons

because Fashion MNIST has 10 classes.

Softmax converts the output scores into probabilities.

The class with the highest probability becomes the predicted class.

⚙️ Model Compilation

The model uses:

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
Optimizer

Adam

Adam adaptively updates the model's weights during training.

Loss Function

Sparse Categorical Crossentropy

This is appropriate because the target labels are integer encoded:

0, 1, 2, ..., 9

rather than one-hot encoded vectors.

🛑 Early Stopping

Early stopping was used to prevent unnecessary training and reduce overfitting.

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

The model monitors validation loss and stops training when the validation performance stops improving.

The best model weights are restored after training.

🚀 Training

The model was trained using:

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]
)
Training Configuration
Parameter	Value
Epochs	20
Batch Size	64
Validation Split	10%
Optimizer	Adam
Loss	Sparse Categorical Crossentropy
Early Stopping	Yes
Dropout	0.5

Early stopping prevented the model from unnecessarily completing all 20 epochs.

📊 Model Parameters

The CNN contains:

Total Parameters:       422,538
Trainable Parameters:   422,090
Non-trainable Parameters: 448

The majority of the parameters are in the final Dense layer after flattening the convolutional feature maps.

🎯 Results

The trained CNN achieved:

Metric	Result
Test Accuracy	91.05%
Test Loss	0.2450
Best Validation Accuracy	91.73%

The model successfully learned useful visual features from Fashion MNIST and achieved over 91% accuracy on unseen test images.

🔬 Why CNN Instead of a Dense Network?

A traditional Dense Neural Network treats the image mostly as a collection of individual pixel values.

CNNs are designed specifically for image data.

Dense Network
Image
  ↓
Flatten
  ↓
Dense Layers
  ↓
Prediction
CNN
Image
  ↓
Convolution
  ↓
Feature Detection
  ↓
Pooling
  ↓
Higher-Level Features
  ↓
Dense Layer
  ↓
Prediction

CNNs preserve the spatial structure of images and can learn local patterns such as edges, textures, and shapes.

🧠 Key Learnings

Through this project, I learned:

How CNNs process image data
Convolution and filters
Feature maps
Kernel size and number of filters
MaxPooling
Batch Normalization
ReLU activation
Flattening feature maps
Dropout regularization
Softmax classification
Sparse Categorical Crossentropy
Adam optimization
Early Stopping
Model evaluation
Image classification using Deep Learning
🔮 Future Improvements

Possible improvements for this project include:

Add data augmentation
Experiment with different CNN architectures
Tune the number of filters
Experiment with different kernel sizes
Add learning-rate scheduling
Generate a confusion matrix
Analyze misclassified images
Compare different optimizers
Compare CNN performance against the Dense Neural Network
Experiment with deeper CNN architectures
Try transfer learning with pretrained vision models
📚 References
TensorFlow Documentation
Keras Documentation
Fashion MNIST Dataset
DeepLearning.AI Deep Learning courses
👨‍💻 Author

Manvendra (mynkaiml)

Aspiring AI/ML Engineer interested in:

Machine Learning
Deep Learning
Computer Vision
Neural Networks
AI Systems

GitHub: https://github.com/mynkaiml

I deliberately kept the README **honest to the notebook**: 32 → 64 filters, 3×3 kernels, BatchNorm, Dropout 0.5, 10% validation split, batch size 64, EarlyStopping, and the actual 91.05% test result. :contentReference[oaicite:1]{index=1}

One thing I would **not** put in the README yet is a confusion matrix or accuracy/loss graph, because your current notebook doesn't appear to have generated those. Better to add the analysis first, then document it. Fake portfolio polish is how repositories become PowerPoint presentations wearing Python hats.

To replace your README locally:

```bash
nano README.md
