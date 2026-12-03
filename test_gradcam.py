import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from gradcam import generate_gradcam

# Load improved model
model = tf.keras.models.load_model(
    "model/skin_cancer_model_improved.keras"
)

# Choose a test image
image_path = "dataset/benign/6.jpg"

# Load and preprocess image
image = Image.open(image_path).convert("RGB")
resized = image.resize((224, 224))

array = np.asarray(resized, dtype=np.float32) / 255.0
array = np.expand_dims(array, axis=0)

# Generate Grad-CAM heatmap
heatmap = generate_gradcam(model, array)

# Display original image and heatmap
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(resized)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.tight_layout()
plt.savefig("model/gradcam_test.png")
plt.show()

print("Grad-CAM heatmap generated successfully!")