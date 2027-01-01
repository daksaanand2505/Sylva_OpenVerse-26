
import os
from PIL import Image
from collections import Counter

# Change this to your extracted dataset folder
DATASET_DIR = r"C:\Users\YourName\Downloads\data_shaffled_8_04_2021"

report = []
files = []

for root, dirs, filenames in os.walk(DATASET_DIR):
    for filename in filenames:
        path = os.path.join(root, filename)

        try:
            with Image.open(path) as img:
                info = {
                    "name": filename,
                    "path": path,
                    "size": img.size,
                    "mode": img.mode,
                    "format": img.format,
                    "bytes": os.path.getsize(path)
                }
                files.append(info)

        except Exception:
            pass

report.append("SYLVA DATASET INSPECTION")
report.append("=" * 40)
report.append(f"Total image files: {len(files)}")

# Dimensions
dimensions = Counter(x["size"] for x in files)
report.append(f"\nImage dimensions: {dimensions}")

# Formats
formats = Counter(x["format"] for x in files)
report.append(f"\nImage formats: {formats}")

# Colour modes
modes = Counter(x["mode"] for x in files)
report.append(f"\nImage modes: {modes}")

# Total size
total_size = sum(x["bytes"] for x in files)
report.append(f"\nTotal image size: {total_size / (1024**2):.2f} MB")

# File names and possible pairs
names = {x["name"] for x in files}
report.append("\nPOSSIBLE IMAGE-MASK PAIRS")

for name in sorted(names):
    if name.lower().endswith("_balak.png"):
        original = name[:-10] + ".png"
        status = "MATCH FOUND" if original in names else "NO MATCH"
        report.append(f"{name} -> {original}: {status}")

# Unique colours in sample images
report.append("\nSAMPLE IMAGE COLOURS")

for item in files[:10]:
    try:
        with Image.open(item["path"]) as img:
            colours = img.convert("RGB").getcolors(maxcolors=1000000)
            report.append(
                f"{item['name']}: "
                f"{len(colours) if colours else 'Many'} unique colours"
            )
    except Exception:
        pass

with open("dataset_report.txt", "w") as f:
    f.write("\n".join(report))

print("\n".join(report))
print("\nReport saved as dataset_report.txt")
