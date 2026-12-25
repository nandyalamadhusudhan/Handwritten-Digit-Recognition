import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
import seaborn as sns
import joblib
# Open MNIST image file
with open('t10k-images.idx3-ubyte', 'rb') as file:
    # Read file header
    magic_number = int.from_bytes(file.read(4), 'big')
    total_images = int.from_bytes(file.read(4), 'big')
    rows = int.from_bytes(file.read(4), 'big')
    cols = int.from_bytes(file.read(4), 'big')
    # Read image data
    data = np.frombuffer(file.read(), dtype=np.uint8)
# Reshape images
data = data.reshape(total_images, rows, cols)

# Open label file
with open('t10k-labels.idx1-ubyte', 'rb') as file:
    # Read header
    magic_number = int.from_bytes(file.read(4), 'big')
    total_labels = int.from_bytes(file.read(4), 'big')
    # Read label data
    labels = np.frombuffer(file.read(), dtype=np.uint8)

X = data.reshape(10000, 784)
y = labels

for i in range(10):
    print("Image:", i, "Actual digit:", y[i])
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(data[i], cmap='gray')
    plt.title(f"Digit: {y[i]}")
    plt.axis('off')
plt.tight_layout()
with open('train-images.idx3-ubyte', 'rb') as file:
    magic_number = int.from_bytes(file.read(4), 'big')
    total_images = int.from_bytes(file.read(4), 'big')
    rows = int.from_bytes(file.read(4), 'big')
    cols = int.from_bytes(file.read(4), 'big')

    train_data = np.frombuffer(file.read(), dtype=np.uint8)

train_data = train_data.reshape(total_images, rows, cols)


with open('train-labels.idx1-ubyte', 'rb') as file:
    magic_number = int.from_bytes(file.read(4), 'big')
    total_labels = int.from_bytes(file.read(4), 'big')

    train_labels = np.frombuffer(file.read(), dtype=np.uint8)


X_train = train_data.reshape(60000, 784)
y_train = train_labels

X_test = data.reshape(10000, 784)
y_test = labels

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
X_train = X_train / 255.0
X_test = X_test / 255.0


model = SVC(kernel='rbf', C=1.0, gamma='scale')
model.fit(X_train, y_train)
print("SVM training completed!")
y_pred = model.predict(X_test)


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# 1. Predict test images
y_pred = model.predict(X_test)
joblib.dump(model, 'mnist_svm_model.pkl')