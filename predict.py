import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from unet_model import build_unet

# Load pretrained model
model = build_unet()
model.load_weights("U6_E_1201-F1_0.7134-IOU_0.6555.h5")

# Select one image
image_path = "dataset_08_04_2021/data_shaffled_8_04_2021/images/100.png"

# Load and prepare image
image = Image.open(image_path).convert("RGB")
image = image.resize((512, 512))

image_array = np.array(image, dtype=np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Predict
# Predict
prediction = model.predict(image_array)
mask = np.argmax(prediction[0], axis=-1)

# Convert predicted classes into original mask colours
color_map = np.array([
    [11, 195, 72],    # Forest
    [226, 19, 15],    # Deforestation
    [51, 15, 200]     # Other
], dtype=np.uint8)

colored_mask = color_map[mask]
total_pixels = mask.size

for class_id, class_name in enumerate(
    ["Forest", "Deforestation", "Other"]
):
    pixels = np.sum(mask == class_id)
    percentage = (pixels / total_pixels) * 100

    print(f"{class_name}: {percentage:.2f}%")

# Display results
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Satellite Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(colored_mask)
plt.title("Sylva - Segmentation Prediction")
plt.axis("off")

plt.tight_layout()
plt.show()

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Satellite Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask)
plt.title("Sylva Prediction")
plt.axis("off")

plt.show()