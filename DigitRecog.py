import tensorflow as tens
from tensorflow.keras.datasets import mnist
from tensorflow.keras import models, layers
import numpy as np
import matplotlib as plt

#Load dataset

(x_train, y_train), (x_test, y_test) = mnist.load_data()

#Normalize data to [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

#Reshape for Convolutional Neural Network (CNN) input
x_train = x_train[..., tens.newaxis]
x_test = x_test[..., tens.newaxis]

#check shape
print("Training set shape: ", x_train.shape)
print("Test set shape: ", x_test.shape)

# Baseline Model (Fully Connected NN)

baseline_model = models.Sequential([
    layers.Input(shape=(28,28,1)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

baseline_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining Baseline Model...")
baseline_model.fit(
    x_train, y_train,
    epochs=20,
    validation_data=(x_test, y_test),
    verbose=2
)

baseline_loss, baseline_acc = baseline_model.evaluate(x_test, y_test, verbose=2)
print(f"Baseline Test Accuracy: {baseline_acc:.4f}")


# CNN Model

cnn_model = models.Sequential([
    layers.Input(shape=(28,28,1)),
    layers.Conv2D(32, kernel_size=(3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining CNN Model...")
cnn_model.fit(
    x_train, y_train,
    epochs=20,
    validation_data=(x_test, y_test),
    verbose=2
)

cnn_loss, cnn_acc = cnn_model.evaluate(x_test, y_test, verbose=2)
print(f"CNN Test Accuracy: {cnn_acc:.4f}")

