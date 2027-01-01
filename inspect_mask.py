import numpy as np
from PIL import Image

mask_path = "dataset_08_04_2021/data_shaffled_8_04_2021/masks/1.png"

mask = Image.open(mask_path).convert("RGB")
mask_array = np.array(mask)

colors, counts = np.unique(
    mask_array.reshape(-1, 3),
    axis=0,
    return_counts=True
)

print("Original mask colours:")

for color, count in zip(colors, counts):
    print(f"RGB: {tuple(color)} | Pixels: {count}")