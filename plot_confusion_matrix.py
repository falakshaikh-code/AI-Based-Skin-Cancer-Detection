import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = tf.keras.models.load_model(
    "model/skin_cancer_model_improved.keras"
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

test_data = test_datagen.flow_from_directory(
    r"C:\Users\Dell\Downloads\archive\test",
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

y_true = test_data.classes
predictions = model.predict(test_data)
y_pred = (predictions >= 0.5).astype(int).flatten()

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Skin Cancer Detection - Confusion Matrix")

plt.savefig("model/confusion_matrix.png", dpi=300)
plt.show()

print("Confusion matrix saved successfully!")