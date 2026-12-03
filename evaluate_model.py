import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import img_to_array
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load trained model
model = tf.keras.models.load_model(
    "model/skin_cancer_model_improved.keras"
)

# Test dataset
test_path = r"C:\Users\Dell\Downloads\archive\test"

test_datagen = ImageDataGenerator(
    rescale=1./ 255
)

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Get actual labels
y_true = test_data.classes

# Get model predictions
predictions = model.predict(test_data)

y_pred = (predictions >= 0.5).astype(int).flatten()

# Calculate evaluation metrics
print("\nMODEL EVALUATION RESULTS")

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_true, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=list(test_data.class_indices.keys()),
    zero_division=0
))
# ---------------- SAVE CONFUSION MATRIX ----------------

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=list(test_data.class_indices.keys()),
    yticklabels=list(test_data.class_indices.keys())
)

plt.title("Skin Cancer Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

Path("model").mkdir(exist_ok=True)

plt.savefig(
    "model/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved successfully!")