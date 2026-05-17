import os
import numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = load_model('disease_detection_model.keras')

# Define the target image size (same as the model's input size)
img_height, img_width = 224, 224

# Set the upload folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define class labels (update this according to your dataset)
class_labels = ['Healthy', 'Bacterial_Spot', 'Leaf_Mold', 'Yellow_Leaf_Curl_Virus']

# Route for homepage
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # Get the uploaded image
        file = request.files['file']
        if file:
            # Save the image
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # Preprocess the image
            img = image.load_img(file_path, target_size=(img_height, img_width))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)  # Expand dims for batch
            img_array /= 255.0  # Normalize

            # Make prediction
            predictions = model.predict(img_array)
            predicted_class = np.argmax(predictions)
            result = class_labels[predicted_class]

            # Render result on webpage
            return render_template("index.html", result=result, img_path=file_path)

    return render_template("index.html", result=None)

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
