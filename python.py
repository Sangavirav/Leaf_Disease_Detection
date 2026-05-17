from tensorflow.keras.models import load_model

model_path = 'C:/Users/ragmi/OneDrive/Desktop/python code/disease_detection_model.keras'

try:
    model = load_model(model_path)
    print("Model loaded successfully!")
except Exception as e:
    print("Error loading model:", str(e))
