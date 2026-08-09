# 👕 Fashion MNIST Classification using Dense Neural Network

A Deep Learning project that classifies fashion products from the Fashion MNIST dataset using a Dense (Fully Connected) Neural Network built with TensorFlow and Keras.

---

## 📌 Project Overview

Fashion MNIST is a dataset of grayscale clothing images consisting of 10 different categories such as shirts, shoes, bags, dresses, and more.

In this project:

- Loaded and explored the Fashion MNIST dataset
- Performed data preprocessing and normalization
- Built a Dense Neural Network using TensorFlow/Keras
- Trained and validated the model
- Evaluated performance on unseen test data
- Analyzed predictions and model accuracy

---

## 🧠 Problem Statement

Given a 28×28 grayscale image of a clothing item, predict its correct category among 10 possible classes.

---

## 📊 Dataset Information

Dataset: Fashion MNIST

- Training Images: 60,000
- Test Images: 10,000
- Image Size: 28 × 28 pixels
- Number of Classes: 10

### Classes

| Label | Class |
|---------|---------|
| 0 | T-shirt/Top |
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

## 🔧 Technologies Used

- Python
- NumPy
- Matplotlib
- TensorFlow
- Keras
- Jupyter Notebook

---

## 📂 Project Structure

```text
Fashion-Mnist-Dense-NeuralNetwork-CNN-
│
├── FashionMnist_Dense_layer.ipynb
├── README.md
└── LICENSE
```

---

## ⚙️ Data Preprocessing

### Normalization

Pixel values originally range between:

```text
0 - 255
```

Normalized using:

```python
X_train = X_train / 255.0
X_test = X_test / 255.0
```

This helps the neural network converge faster during training.

---

## 🏗️ Neural Network Architecture

```python
model = keras.Sequential([
    keras.layers.Dense(
        128,
        activation='relu',
        input_shape=(784,)
    ),

    keras.layers.Dense(
        64,
        activation='relu'
    ),

    keras.layers.Dense(
        10,
        activation='softmax'
    )
])
```

### Architecture Flow

```text
Input Layer (784 Pixels)
          ↓
Dense Layer (128 Neurons)
          ↓
ReLU Activation
          ↓
Dense Layer (64 Neurons)
          ↓
ReLU Activation
          ↓
Dense Layer (10 Neurons)
          ↓
Softmax
          ↓
Class Prediction
```

---

## 📖 Concepts Implemented

### ReLU Activation

Used to introduce non-linearity into the network.

Formula:

ReLU(x) = max(0, x)

---

### Softmax Activation

Converts output scores into probabilities.

Used for multi-class classification problems.

---

### Sparse Categorical Crossentropy

Used because labels are integer encoded:

```text
0, 1, 2, ..., 9
```

instead of one-hot encoded vectors.

---

### Adam Optimizer

Adaptive optimization algorithm used to update weights efficiently during training.

---

## 🚀 Training

```python
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_split=0.2
)
```

---

## 📈 Evaluation Metrics

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss
- Test Accuracy

---

## 🎯 Results

The Dense Neural Network successfully learned clothing patterns from pixel values and achieved strong classification performance on the Fashion MNIST dataset.

---

## 🧠 Key Learnings

Through this project, I learned:

- Neural Network Architecture
- Dense Layers
- ReLU Activation
- Softmax Activation
- Multi-Class Classification
- Sparse Categorical Crossentropy
- Adam Optimizer
- Model Evaluation
- Image Classification Fundamentals

---

## 🔮 Future Improvements

- Implement Convolutional Neural Networks (CNNs)
- Add Dropout for regularization
- Perform Hyperparameter Tuning
- Compare Dense Networks vs CNN Performance
- Visualize Misclassified Images

---

## 📚 References

- TensorFlow Documentation
- Keras Documentation
- Fashion MNIST Dataset
- DeepLearning.AI Machine Learning Specialization

---

## 👨‍💻 Author

**Manvendra (mynkaiml)**

Aspiring AI/ML Engineer passionate about Machine Learning, Deep Learning, Neural Networks, and AI Systems.

GitHub: https://github.com/mynkaiml
