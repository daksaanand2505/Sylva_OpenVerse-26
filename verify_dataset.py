
import os
from PIL import Image
from collections import Counter

base = r"C:\Users\moham\OneDrive\Documents\Sylva\dataset_08_04_2021\data_shaffled_8_04_2021"

images_dir = os.path.join(base, "images")
masks_dir = os.path.join(base, "masks")

images = sorted(os.listdir(images_dir))
masks = sorted(os.listdir(masks_dir))

print("IMAGES:", len(images))
print("MASKS:", len(masks))

# Check matching filenames
image_names = {os.path.splitext(f)[0] for f in images}
mask_names = {os.path.splitext(f)[0] for f in masks}

print("\nMatching filenames:", len(image_names & mask_names))
print("Images without matching masks:", len(image_names - mask_names))
print("Masks without matching images:", len(mask_names - image_names))

# Inspect image dimensions and formats
print("\nIMAGE DETAILS")
for f in images[:5]:
    with Image.open(os.path.join(images_dir, f)) as img:
        print(f, img.size, img.mode, img.format)

# Inspect mask colours
print("\nMASK DETAILS")
for f in masks[:5]:
    with Image.open(os.path.join(masks_dir, f)) as img:
        print(f, img.size, img.mode, img.format)
        print("Colours:", img.convert("RGB").getcolors(1000000))

