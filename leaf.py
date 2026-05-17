import pandas as pd
import numpy as np
import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
# Load CSV file
csv_path = "dataset/leaf_disease_data.csv"  # Update with your CSV path
df = pd.read_csv(csv_path)

# Display first few rows
df.head()
# Function to preprocess images
def preprocess_image(img_path, img_size=(128, 128)):
    img = load_img(img_path, target_size=img_size)  # Load image
    img_array = img_to_array(img) / 255.0  # Normalize
    return img_array

# Load images and labels
X = np.array([preprocess_image(img) for img in df["image_path"]])
y_labels = df["label"].values

# Convert labels to numerical values
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
y = encoder.fit_transform(y_labels)

# Split dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Define CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(encoder.classes_), activation='softmax')  # Output layer
])

# Compile Model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train Model
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=32)

# Save Model
model.save("disease_detection_model.keras")
# Load trained model
model = tf.keras.models.load_model("disease_detection_model.keras")

# Predict function
def predict_disease(img_path):
    img_array = preprocess_image(img_path)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    prediction = model.predict(img_array)
    predicted_class = encoder.inverse_transform([np.argmax(prediction)])
    
    return predicted_class[0]

# Test on a new image
test_img = "C:/Users/ragmi/OneDrive/Desktop/disease dataset/test/Disease A/Tomato_Bacterial_spot/0d227915-443b-402c-8a25-cc43434c4bb0___GCREC_Bact.Sp 5913.JPG"
predicted_disease = predict_disease(test_img)

print(f"Predicted Disease: {predicted_disease}")
import h5py

# Load the .h5 file
h5_path = "disease_detection_model.keras"  # Update the path if needed

with h5py.File(h5_path, "r") as h5f:
    print("Datasets available in the .h5 file:", list(h5f.keys()))
import numpy as np

with h5py.File(h5_path, "r") as h5f:
    X = np.array(h5f["images"])  # Load image data
    y = np.array(h5f["labels"])  # Load labels

print(f"Loaded {X.shape[0]} images with shape {X.shape[1:]}")
print(f"Loaded {y.shape[0]} labels")
import pandas as pd

with h5py.File(h5_path, "r") as h5f:
    dataset = h5f["data"][:]  # Adjust dataset name if different

df = pd.DataFrame(dataset)
df.to_csv("leaf_disease_data.csv", index=False)

print("HDF5 file converted to CSV successfully!")
from sklearn.model_selection import train_test_split

# Normalize image data
X = X / 255.0

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
