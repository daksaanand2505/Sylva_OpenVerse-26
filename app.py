
import streamlit as st
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from unet_model import build_unet

st.set_page_config(
    page_title="Sylva | Deforestation Detection",
    page_icon="🌳",
    layout="wide"
)

st.title("🌳 Sylva")
st.subheader("Satellite-Based Deforestation Detection")
st.write("Upload a satellite image to analyse forest cover and deforestation.")

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="daksaanand/sylva-deforestation-model",
        filename="U6_E_1201-F1_0.7134-IOU_0.6555.h5"
    )

    model = build_unet()
    model.load_weights(model_path)

    return model

uploaded_file = st.file_uploader(
    "Upload a satellite image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((512, 512))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    with st.spinner("Analysing satellite image..."):
        model = load_model()
        prediction = model.predict(image_array, verbose=0)
        mask = np.argmax(prediction[0], axis=-1)

    color_map = np.array([
        [11, 195, 72],    # Forest
        [226, 19, 15],    # Deforestation
        [51, 15, 200]     # Other
    ], dtype=np.uint8)

    colored_mask = color_map[mask]

    total_pixels = mask.size
    percentages = [
        np.sum(mask == i) / total_pixels * 100
        for i in range(3)
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Original Satellite Image",
            use_container_width=True
        )

    with col2:
        st.image(
            colored_mask,
            caption="Sylva Segmentation Map",
            use_container_width=True
        )

    st.subheader("Analysis Results")

    r1, r2, r3 = st.columns(3)
    r1.metric("Forest", f"{percentages[0]:.2f}%")
    r2.metric("Deforestation", f"{percentages[1]:.2f}%")
    r3.metric("Other", f"{percentages[2]:.2f}%")

    st.caption(
        "Results represent model-predicted pixel proportions, "
        "not independently verified deforestation measurements."
    )
