# This code was written by CoPilot to make a Gradio interface for image classification using a pre-trained TensorFlow model.
import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model and class names
model = tf.keras.models.load_model('animal_classifier_model.keras')
class_names = ['butterfly', 'cat', 'cow', 'dog', 'elephant', 'hen', 'horse', 'sheep', 'spider', 'squirrel']

# Function to predict a single image
def predict_image(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(180, 180))
    img_array = image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array = img_array / 255.0

    # Predict
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])

    print(f"Prediction: {predicted_class} ({confidence:.2f} confidence)")

# Launch Gradio interface
gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="🐾 Animal Image Classifier",
    description="Upload an image of an animal and get a prediction from the CNN model."
).launch()