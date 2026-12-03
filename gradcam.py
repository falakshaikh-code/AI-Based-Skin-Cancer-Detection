import tensorflow as tf
import numpy as np

def generate_gradcam(model, image_array):

    # Initialize model
    model(tf.zeros((1, 224, 224, 3)), training=False)

    # Find the last convolutional layer
    conv_layer = model.get_layer("last_conv_layer")
    conv_index = model.layers.index(conv_layer)

    # Extract features from the convolutional layer
    feature_extractor = tf.keras.Model(
        inputs=model.inputs,
        outputs=conv_layer.output
    )

    with tf.GradientTape() as tape:

        # Get convolutional feature maps
        conv_outputs = feature_extractor(
            image_array,
            training=False
        )

        # Watch feature maps
        tape.watch(conv_outputs)

        # Pass features through remaining layers
        x = conv_outputs

        for layer in model.layers[conv_index + 1:]:
            x = layer(x, training=False)

        score = x[:, 0]

    # Calculate gradients
    gradients = tape.gradient(score, conv_outputs)

    if gradients is None:
        raise ValueError("Gradients are None.")

    # Calculate channel weights
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # Generate heatmap
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()