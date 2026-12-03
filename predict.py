import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model(
    "model/skin_cancer_model.keras"
)

# Image path
image_path = input("Enter the image path: ").strip().strip('"')

try:
    # Open and prepare the image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    prediction = float(model.predict(image_array, verbose=0)[0][0])

    print("\nModel output:", round(prediction, 4))
    print("Class mapping:", "0 = benign, 1 = malignant")

    if prediction >= 0.5:
        print("Model prediction: Malignant")
    else:
        print("Model prediction: Benign")

    print(
        "\nWARNING: Educational prototype only. "
        "This result cannot diagnose or rule out skin cancer."
    )

except (OSError, ValueError) as error:
    print("Could not process that image:", error)