import tensorflow as tf
import numpy as np

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))