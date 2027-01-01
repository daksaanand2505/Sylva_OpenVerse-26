
import numpy as np
from PIL import Image
from unet_model import build_unet

# Load model
model = build_unet()
model.load_weights("U6_E_1201-F1_0.7134-IOU_0.6555.h5")

# Image and matching ground-truth mask
base = "dataset_08_04_2021/data_shaffled_8_04_2021"

image_path = f"{base}/images/1.png"
mask_path = f"{base}/masks/1.png"

# Load satellite image
image = Image.open(image_path).convert("RGB")
image = image.resize((512, 512))

image_array = np.array(image, dtype=np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Predict segmentation
prediction = model.predict(image_array, verbose=0)
predicted_mask = np.argmax(prediction[0], axis=-1)

# Load actual ground-truth mask
actual_image = Image.open(mask_path).convert("RGB")
actual_image = actual_image.resize((512, 512))
actual_array = np.array(actual_image)

# Convert RGB mask colours into class IDs
color_map = np.array([
    [11, 195, 72],    # Forest
    [226, 19, 15],    # Deforestation
    [51, 15, 200]     # Other
])

actual_mask = np.zeros((512, 512), dtype=np.uint8)

for class_id, color in enumerate(color_map):
    matches = np.all(actual_array == color, axis=-1)
    actual_mask[matches] = class_id

# Calculate pixel accuracy
accuracy = np.mean(predicted_mask == actual_mask) * 100

# Calculate IoU for each class
class_names = ["Forest", "Deforestation", "Other"]

print("\nSYLVA MODEL VALIDATION")
print("----------------------")

for class_id, name in enumerate(class_names):
    predicted = predicted_mask == class_id
    actual = actual_mask == class_id

    intersection = np.logical_and(predicted, actual).sum()
    union = np.logical_or(predicted, actual).sum()

    iou = intersection / union if union > 0 else 0

    print(f"{name} IoU: {iou * 100:.2f}%")

print(f"\nPixel Accuracy: {accuracy:.2f}%")
