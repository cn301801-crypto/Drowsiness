import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

DATASET_PATH = r"C:\Users\Chandana N\PycharmProjects\Drowsiness\dataset"
IMG_SIZE = 80

labels_map = {
    "open_eyes": 0,
    "closed_eyes": 1,
    "MouthOpen": 2,
    "MouthClosed": 3
}

images = []
labels = []

print("Loading dataset...")

for folder, label in labels_map.items():
    folder_path = os.path.join(DATASET_PATH, folder)

    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(label)

images = np.array(images)
labels = np.array(labels)

images = images / 255.0
labels = to_categorical(labels, 4)

X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2)

# CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(4, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training model...")
model.fit(X_train, y_train, epochs=15, validation_data=(X_test, y_test))

model.save("drowsiness_cnn_model.h5")
print("Model saved as drowsiness_cnn_model.h5")