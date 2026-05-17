from flask import Flask, request, jsonify
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Load your pre-trained model here
model = load_model('leaf_disease_model.h5')  # Replace with your model path

# Define a function to preprocess the image
def preprocess_image(img):
    img = img.resize((224, 224))  # Resize to match model input size
    img = np.array(img)  # Convert to numpy array
    img = img / 255.0  # Normalize image data
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file part'})

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    img = Image.open(io.BytesIO(file.read()))  # Open image from the uploaded file

    img = preprocess_image(img)  # Preprocess the image

    # Predict using the deep learning model
    prediction = model.predict(img)

    # Assume the model returns a probability for multiple classes, we'll take the max probability
    disease_class = np.argmax(prediction, axis=1)
    
    # Map the predicted class to a disease name (example: 0 -> "Powdery Mildew")
    disease_labels = ["Powdery Mildew", "Rust", "Bacterial Spot", "Healthy"]
    disease_name = disease_labels[disease_class[0]]

    return jsonify({'disease': disease_name})

if __name__ == '__main__':
    app.run(debug=True)