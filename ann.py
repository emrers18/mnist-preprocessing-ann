"""
MNIST dataset:
    rakamlama: 0-9 toplamda 10 sinif
    28x28 piksel boyutunda resimler
    grayscale (siyah-beyaz) resimler
    60000 eğitim, 10000 test verşsş
    amac: ANN ile bu resimleri tanimlamak ya da siniflandirmak

Image processing:
    histogram esitleme: kontrast iyilestirme
    gaussian blur: gurultu azaltma
    canny edge detection: kenar tespiti

ANN ile MNIST veri setini siniflandirma

libraries:
    tensorflow: Keras ile ANN modeli olusturma ve egitim
    matplotlib: gorsellestirme
    cv2: opencv image processing

"""

import cv2 
import numpy as np 
import matplotlib.pyplot as plt 

from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam


(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")
"""
x_train shape: (60000, 28, 28)
y_train shape: (60000,)

"""


# image preprocessing
img = x_train[0] #ilk resim
stages = {"original": img}

# histogram equalization
eq = cv2.equalizeHist(img)
stages["Histogram Equalization"] = eq 

# gaussian blur: gurultu azaltma
blur = cv2.GaussianBlur(eq , (5,5), 0)
stages["Gaussian Blur"] = blur

# canny ile kenar tespiti
edges = cv2.Canny(blur, 50, 150)
stages["Canny Kenarlari"] = edges

# gorsellestirme
fig, axes = plt.subplots(2, 2, figsize = (6,6))
axes = axes.flat 
for ax, (title, im) in zip(axes, stages.items()):
    ax.imshow(im, cmap ="gray")
    ax.set_title(title)
    ax.axis("off")

plt.suptitle("MNIST Image Processing Stages")
plt.tight_layout()
plt.show()


# PREPROCESSING 
def preprocess_image(img):
    """
        - histogram esitleme
        - gaussian blur
        - canny ile edge detection (kenar tespiti)
        - flattering: 28x28 boyutundan 784 boyutuna çevirme
        - normalizasyon: 0-255 araligini 0-1 e cevirme
    """

    img_eq = cv2.equalizeHist(img)
    img_blur = cv2.GaussianBlur(img_eq, (5,5), 0)
    img_edges = cv2.Canny(img_blur, 50, 150)
    features = img_edges.flatten()/255.0
    return features

num_train = 10000
num_test = 2000

X_train = np.array([preprocess_image(img) for img in x_train[: num_train]])
y_train_sub = y_train[:num_train]

X_test = np.array([preprocess_image(img) for img in x_test[:num_test]])
y_test_sub = y_test[:num_test]


# ANN model creation
model = Sequential([
    Dense(128, activation="relu", input_shape=(784,)), # ilk katman, 128 nöron 28x28 = 784 boyutunda
    Dropout(0.5), #overfitting azaltmak için %50 dropout
    Dense(64, activation="relu"), # ikinci katman 64 nöron
    Dense(10, activation="softmax") # cikis katmani (output) 10 nöron 0-9 rakamlari icin
])

# compile model
model.compile(
    optimizer = Adam(learning_rate=0.001),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)

print(model.summary())

# ANN model training
history = model.fit(
    X_train, y_train_sub,
    validation_data= (X_test, y_test_sub),
    epochs = 50,
    batch_size = 32,
    verbose = 2
)

"""
Epoch 1/10
313/313 - 1s - 4ms/step - accuracy: 0.6284 - loss: 1.1395 - val_accuracy: 0.7980 - val_loss: 0.6352
Epoch 2/10
313/313 - 1s - 2ms/step - accuracy: 0.8212 - loss: 0.5651 - val_accuracy: 0.8410 - val_loss: 0.5153
Epoch 3/10
313/313 - 1s - 2ms/step - accuracy: 0.8614 - loss: 0.4407 - val_accuracy: 0.8570 - val_loss: 0.4589
Epoch 4/10
313/313 - 0s - 2ms/step - accuracy: 0.8837 - loss: 0.3695 - val_accuracy: 0.8565 - val_loss: 0.4621
Epoch 5/10
313/313 - 0s - 2ms/step - accuracy: 0.9045 - loss: 0.3073 - val_accuracy: 0.8745 - val_loss: 0.4310
Epoch 6/10
313/313 - 0s - 2ms/step - accuracy: 0.9126 - loss: 0.2691 - val_accuracy: 0.8785 - val_loss: 0.4182
Epoch 7/10
313/313 - 0s - 2ms/step - accuracy: 0.9224 - loss: 0.2416 - val_accuracy: 0.8790 - val_loss: 0.4175
Epoch 8/10
313/313 - 0s - 2ms/step - accuracy: 0.9304 - loss: 0.2130 - val_accuracy: 0.8815 - val_loss: 0.4177
Epoch 9/10
313/313 - 0s - 2ms/step - accuracy: 0.9399 - loss: 0.1911 - val_accuracy: 0.8890 - val_loss: 0.4024
Epoch 10/10
313/313 - 0s - 2ms/step - accuracy: 0.9447 - loss: 0.1714 - val_accuracy: 0.8895 - val_loss: 0.4050
"""

# evaluate model performance
test_loss, test_acc = model.evaluate(X_test, y_test_sub)
print(f"Test loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label = "Training Loss")
plt.plot(history.history["val_loss"], label = "Validation Loss")
plt.title("Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label = "Training Accuracy")
plt.plot(history.history["val_accuracy"], label = "Validation Accuracy")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.show()