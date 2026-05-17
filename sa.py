import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Define the paths to the training, validation, and testing datasets
train_dir = 'C:/Users/ragmi/OneDrive/Desktop/disease dataset/train'
valid_dir = 'C:/Users/ragmi/OneDrive/Desktop/disease dataset/valid'
test_dir = 'C:/Users/ragmi/OneDrive/Desktop/disease dataset/test'
# Define the image dimensions
img_height, img_width = 224, 224

# Define the batch size
batch_size = 32

# Create data generators for the training, validation, and testing datasets
train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

valid_generator = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)
# Define the CNN model architecture
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(len(train_generator.class_indices), activation='softmax'))

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
# Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=valid_generator
)
# Evaluate the model
test_loss, test_acc = model.evaluate(test_generator)
print(f'Test accuracy: {test_acc:.2f}')

# Get the predictions
predictions = model.predict(test_generator)

# Convert the predictions to class labels
predicted_classes = np.argmax(predictions, axis=1)

# Get the true class labels
true_classes = test_generator.classes

# Print the classification report and confusion matrix
print(classification_report(true_classes, predicted_classes))
print(confusion_matrix(true_classes, predicted_classes))


model.save('disease_detection_model.keras')

test_loss, test_acc = model.evaluate(test_generator)
print(f'Test accuracy: {test_acc:.2f}')

from tensorflow.keras.preprocessing.image import load_img

# Load the image
img = load_img("C:/Users/ragmi/OneDrive/Desktop/disease dataset/test/Disease A/Tomato_Bacterial_spot/0d227915-443b-402c-8a25-cc43434c4bb0___GCREC_Bact.Sp 5913.JPG")
# Print the image shape
print(img.size)

from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load the image
img = load_img('C:/Users/ragmi/OneDrive/Desktop/disease dataset/test/Disease A/Tomato_Bacterial_spot/0d227915-443b-402c-8a25-cc43434c4bb0___GCREC_Bact.Sp 5913.JPG', target_size=(224, 224))

# Convert the image to a numpy array
img_array = img_to_array(img)

# Make predictions
predictions = model.predict(img_array.reshape((1, 224, 224, 3)))

# Import necessary libraries
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('disease_detection_model.keras')

# Load the test image
img = cv2.imread('C:/Users/ragmi/OneDrive/Desktop/disease dataset/test/Disease A/Tomato_Bacterial_spot/0d227915-443b-402c-8a25-cc43434c4bb0___GCREC_Bact.Sp 5913.JPG')

# Preprocess the image
img = cv2.resize(img, (224, 224))
img = img / 255.0

# Make predictions
prediction = model.predict(img.reshape(1, 224, 224, 3))

# Get the predicted disease label
predicted_label = np.argmax(prediction)

# Define the disease labels
disease_labels = ['Disease A', 'Disease B', 'Disease C', 'Disease D', 'Healthy']

# Display the predicted disease label on the input image
cv2.putText(img, disease_labels[predicted_label], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
cv2.imshow('Predicted Disease', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Evaluate the model
test_loss, test_acc = model.evaluate(test_datagen.flow_from_directory(test_dir, target_size=(224, 224), batch_size=32, class_mode='categorical'))
print('Test accuracy:', test_acc)
print('Test loss:', test_loss)
