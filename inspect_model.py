import tensorflow as tf

model_path = "U6_E_1201-F1_0.7134-IOU_0.6555.h5"

print("Loading pretrained model...")

model = tf.keras.models.load_model(
    model_path,
    compile=False
)

print("\nMODEL LOADED SUCCESSFULLY!")
print("\nModel summary:")

model.summary()

print("\nInput shape:", model.input_shape)
print("Output shape:", model.output_shape)