
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
)
from tensorflow.keras.models import Model


def conv2d_block(input_tensor, n_filters, kernel_size=3, sublayers=2):
    conv = input_tensor

    for _ in range(sublayers):
        conv = Conv2D(
            filters=n_filters,
            kernel_size=(kernel_size, kernel_size),
            kernel_initializer="he_normal",
            padding="same"
        )(conv)
        conv = tf.keras.layers.Activation("relu")(conv)

    return conv


def conv2d_transpose_block(input_tensor, concatenate_tensor, n_filters):
    conv = Conv2D(
        n_filters,
        (2, 2),
        activation="relu",
        padding="same",
        kernel_initializer="he_normal"
    )(UpSampling2D(size=(2, 2))(input_tensor))

    conv = tf.keras.layers.Activation("relu")(conv)
    return concatenate([conv, concatenate_tensor])


def build_unet():
    filters = [32, 64, 128, 256, 512, 1024, 2048]

    inputs = Input((512, 512, 3))
    conv_dict = {}

    for idx, n_filters in enumerate(filters[:-1]):
        conv = conv2d_block(
            inputs if idx == 0 else max_pool,
            n_filters
        )
        max_pool = MaxPooling2D((2, 2))(conv)
        conv_dict[f"conv2d_{idx + 1}"] = conv

    conv_middle = conv2d_block(max_pool, filters[-1])

    for idx, n_filters in enumerate(reversed(filters[:-1])):
        concatenation = conv2d_transpose_block(
            conv_middle if idx == 0 else conv,
            conv_dict[f"conv2d_{len(conv_dict) - idx}"],
            n_filters
        )
        conv = conv2d_block(concatenation, n_filters)

    outputs = Conv2D(3, (1, 1), activation="softmax")(conv)

    return Model(inputs=inputs, outputs=outputs)
