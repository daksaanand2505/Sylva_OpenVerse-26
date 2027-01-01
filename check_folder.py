
import os

path = r"C:\Users\moham\OneDrive\Documents\Sylva"

print("Folder exists:", os.path.exists(path))

if os.path.exists(path):
    for root, dirs, files in os.walk(path):
        print("\nFolder:", root)
        print("Number of files:", len(files))
        print("Subfolders:", dirs)
