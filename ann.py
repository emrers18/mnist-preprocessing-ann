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