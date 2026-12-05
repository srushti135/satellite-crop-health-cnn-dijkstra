"""Convolutional Neural Network (CNN) architecture for EuroSAT RGB land-use classification."""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from config import IMAGE_CHANNELS, IMAGE_SIZE, LEARNING_RATE


def build_eurosat_cnn(
    input_shape: Tuple[int, int, int] = (IMAGE_SIZE[1], IMAGE_SIZE[0], IMAGE_CHANNELS),
    num_classes: int = 10,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile a modular CNN suitable for CPU training on EuroSAT RGB tiles.

    Architecture:
        - 3 Convolutional blocks (Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D -> Dropout)
        - GlobalAveragePooling2D to keep parameter count compact and reduce overfitting
        - Dense(128, ReLU) -> Dropout(0.4) -> Dense(num_classes, Softmax)
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    inputs = layers.Input(shape=input_shape, name="satellite_rgb_input")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)
    x = layers.Dropout(0.20, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.Dropout(0.30, name="drop3")(x)

    # Classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.40, name="drop_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="land_use_softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EuroSAT_LandUse_CNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_summary_text(model: tf.keras.Model) -> str:
    """Capture model.summary() as a formatted string for UI display."""
    lines = []
    model.summary(print_fn=lines.append)
    return "\n".join(lines)
