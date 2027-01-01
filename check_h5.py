import h5py

model_path = "U6_E_1201-F1_0.7134-IOU_0.6555.h5"

with h5py.File(model_path, "r") as f:
    print("Top-level keys:", list(f.keys()))
    print("\nFile attributes:")

    for key, value in f.attrs.items():
        print(key, ":", value)

    print("\nChecking model weights...")

    def show_items(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(name, obj.shape)

    f.visititems(show_items)