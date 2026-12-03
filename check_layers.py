import tensorflow as tf

model = tf.keras.models.load_model(
    "model/skin_cancer_model_improved.keras"
)

for layer in model.layers:
    print(layer.name, layer.output.shape)