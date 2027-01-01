
from unet_model import build_unet

model_path = "U6_E_1201-F1_0.7134-IOU_0.6555.h5"

model = build_unet()
model.load_weights(model_path)

print("SUCCESS: Pretrained weights loaded!")
print("Input:", model.input_shape)
print("Output:", model.output_shape)
