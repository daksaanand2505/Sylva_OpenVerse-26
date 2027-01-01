import base64
import hashlib
import html
import io
import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from huggingface_hub import hf_hub_download
from PIL import Image

from unet_model import build_unet


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sylva — Satellite Deforestation Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Palettes (raw model color map preserved verbatim for ML fidelity)
# ---------------------------------------------------------------------------
RAW_COLOR_MAP = np.array(
    [
        [11, 195, 72],   # Forest
        [226, 19, 15],   # Deforestation
        [51, 15, 200],   # Other
    ],
    dtype=np.uint8,
)

# Restrained Earth-observation palette for the blended interface overlay
GEO_COLOR_MAP = np.array(
    [
        [59, 140, 97],   # Forest — deep canopy emerald
        [199, 84, 62],   # Deforestation — muted oxide vermilion
        [94, 116, 145],  # Other — slate steel
    ],
    dtype=np.uint8,
)

CLASS_META = [
    {
        "id": 0,
        "name": "Forest Cover",
        "short": "Forest",
        "detail": "Intact canopy & wooded terrain",
        "hex": "#3b8c61",
    },
    {
        "id": 1,
        "name": "Deforestation",
        "short": "Deforestation",
        "detail": "Cleared, harvested, or exposed zones",
        "hex": "#c7543e",
    },
    {
        "id": 2,
        "name": "Other Terrain",
        "short": "Other",
        "detail": "Roads, water, built, or non-forest",
        "hex": "#5e7491",
    },
]


# ---------------------------------------------------------------------------
# Model Loading & Inference (ML logic preserved verbatim)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="daksaanand/sylva-deforestation-model",
        filename="U6_E_1201-F1_0.7134-IOU_0.6555.h5",
    )

    model = build_unet()
    model.load_weights(model_path)

    return model


def run_segmentation(file_bytes: bytes) -> dict:
    """Run exact U-Net preprocessing, inference, and mask aggregation."""
    raw_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    orig_width, orig_height = raw_image.size

    image = raw_image.resize((512, 512))
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    model = load_model()
    prediction = model.predict(image_array, verbose=0)
    probs = prediction[0]
    mask = np.argmax(probs, axis=-1).astype(np.uint8)
    confidence = np.max(probs, axis=-1)

    color_map = RAW_COLOR_MAP
    colored_mask = color_map[mask]

    total_pixels = mask.size
    counts = [int(np.sum(mask == i)) for i in range(3)]
    percentages = [c / total_pixels * 100.0 for c in counts]

    # Build clean geospatial composite overlay PNG for download
    img_np = np.array(image, dtype=np.float32)
    geo_mask_np = GEO_COLOR_MAP[mask].astype(np.float32)
    alpha = 0.52
    overlay_np = np.clip(img_np * (1.0 - alpha) + geo_mask_np * alpha, 0, 255).astype(np.uint8)

    # Encode class ID (R) + softmax confidence (G) into a compact lossless PNG for live viewer inspection
    meta_rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    meta_rgb[:, :, 0] = mask
    meta_rgb[:, :, 1] = np.clip(np.round(confidence * 255.0), 0, 255).astype(np.uint8)

    return {
        "orig_width": orig_width,
        "orig_height": orig_height,
        "total_pixels": total_pixels,
        "counts": counts,
        "percentages": percentages,
        "mean_confidence": float(np.mean(confidence) * 100.0),
        "orig_png": pil_to_png_bytes(image),
        "meta_png": pil_to_png_bytes(Image.fromarray(meta_rgb, mode="RGB")),
        "raw_mask_png": pil_to_png_bytes(Image.fromarray(colored_mask, mode="RGB")),
        "overlay_png": pil_to_png_bytes(Image.fromarray(overlay_np, mode="RGB")),
    }


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def get_investigation_flag(deforestation_pct: float) -> dict:
    """Derive a transparent review flag strictly from predicted deforestation share."""
    if deforestation_pct >= 20.0:
        return {
            "label": "High Priority Review",
            "rule": ">= 20% predicted clearing",
            "fg": "#d97a66",
            "bg": "#1e1311",
            "border": "#4c2a24",
            "dot": "#c7543e",
        }
    if deforestation_pct >= 5.0:
        return {
            "label": "Moderate Review",
            "rule": "5–19.9% predicted clearing",
            "fg": "#d4ab6a",
            "bg": "#1c1812",
            "border": "#463a25",
            "dot": "#c99a54",
        }
    return {
        "label": "Routine Monitoring",
        "rule": "< 5% predicted clearing",
        "fg": "#7ab896",
        "bg": "#111a15",
        "border": "#263d31",
        "dot": "#5da07c",
    }


def summarize_scene(percentages: list[float]) -> str:
    """Concise, objective summary derived strictly from model-predicted pixel shares."""
    forest, deforest, other = percentages
    dominant_idx = int(np.argmax(percentages))
    dominant_name = CLASS_META[dominant_idx]["name"].lower()

    if deforest >= 50.0:
        clearing_note = "Cleared or exposed areas occupy the majority of the tile."
    elif deforest >= 20.0:
        clearing_note = "Substantial cleared zones are detected relative to remaining canopy."
    elif deforest >= 5.0:
        clearing_note = "Localized clearing is present alongside intact canopy cover."
    elif deforest >= 0.5:
        clearing_note = "Minor cleared pockets are detected across the scene."
    else:
        clearing_note = "Minimal cleared area is predicted within this tile."

    return (
        f"Predicted land cover is led by {dominant_name} "
        f"({percentages[dominant_idx]:.1f}% of pixels). {clearing_note}"
    )


# ---------------------------------------------------------------------------
# Styling System (Dark Geospatial Editorial UI)
# ---------------------------------------------------------------------------
def inject_styles(has_image: bool) -> None:
    if has_image:
        uploader_css = """
        [data-testid="stFileUploader"] {
            margin: 0 !important;
            padding: 0 !important;
            background: #101311 !important;
            border: 1px solid #1d2320 !important;
            border-radius: 3px !important;
            display: flex !important;
            flex-direction: row-reverse !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 12px !important;
            padding: 7px 12px 7px 16px !important;
        }
        [data-testid="stFileUploader"] > label {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: flex-end !important;
            gap: 10px !important;
            width: auto !important;
            flex: 0 0 auto !important;
        }
        [data-testid="stFileUploaderDropzone"]::before {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #151b18 !important;
            color: #ece9e2 !important;
            border: 1px solid #2c3832 !important;
            border-radius: 2px !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0 !important;
            padding: 6px 14px !important;
            min-height: 30px !important;
            transition: background 0.16s ease, border-color 0.16s ease !important;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "REPLACE SCENE";
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 10.5px !important;
            font-weight: 500 !important;
            letter-spacing: 0.1em !important;
            color: #ece9e2 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #1f3329 !important;
            border-color: #3f7359 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover::after {
            color: #f4f1ea !important;
        }
        [data-testid="stFileUploader"] > div:has([data-testid="stFileUploaderFile"]) {
            flex: 1 1 auto !important;
            min-width: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            line-height: 1.2 !important;
        }
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
            margin: 0 !important;
            padding: 0 !important;
            background: transparent !important;
            display: flex !important;
            align-items: center !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }
        [data-testid="stFileUploader"] .stFileUploaderFileData {
            padding-left: 10px !important;
            align-items: center !important;
            gap: 10px !important;
        }
        [data-testid="stFileUploader"] ul {
            margin: 0 !important;
            padding: 0 !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }
        [data-testid="stFileUploader"] li {
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stFileUploaderFile"] > div {
            color: #ece9e2 !important;
        }
        [data-testid="stFileUploaderFileName"] {
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 12px !important;
            color: #ece9e2 !important;
            letter-spacing: 0.02em !important;
            margin: 0 !important;
        }
        [data-testid="stFileUploaderFile"] small {
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 11px !important;
            color: #7c857e !important;
        }
        [data-testid="stFileUploaderFile"] svg {
            color: #5da07c !important;
            fill: #5da07c !important;
        }
        [data-testid="stFileUploaderDeleteBtn"] button {
            color: #7c857e !important;
            border-radius: 2px !important;
        }
        [data-testid="stFileUploaderDeleteBtn"] button:hover {
            color: #ece9e2 !important;
            background: #1a211d !important;
        }
        """
    else:
        uploader_css = """
        [data-testid="stFileUploader"] {
            margin: 0 !important;
            padding: 0 !important;
            width: 100% !important;
        }
        [data-testid="stFileUploader"] > label {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            position: relative !important;
            min-height: 360px !important;
            width: 100% !important;
            padding: 48px 28px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 20px !important;
            border-radius: 2px !important;
            border: 1px solid #222a26 !important;
            background-color: #0b0e0c !important;
            background-image:
                /* corner L-brackets: top-left */
                linear-gradient(#4c6e5b, #4c6e5b),
                linear-gradient(#4c6e5b, #4c6e5b),
                /* top-right */
                linear-gradient(#4c6e5b, #4c6e5b),
                linear-gradient(#4c6e5b, #4c6e5b),
                /* bottom-left */
                linear-gradient(#4c6e5b, #4c6e5b),
                linear-gradient(#4c6e5b, #4c6e5b),
                /* bottom-right */
                linear-gradient(#4c6e5b, #4c6e5b),
                linear-gradient(#4c6e5b, #4c6e5b),
                /* subtle orbital coordinate grid */
                linear-gradient(to right, rgba(236,233,226,0.028) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(236,233,226,0.028) 1px, transparent 1px) !important;
            background-repeat: no-repeat, no-repeat, no-repeat, no-repeat, no-repeat, no-repeat, no-repeat, no-repeat, repeat, repeat !important;
            background-position:
                16px 16px, 16px 16px,
                calc(100% - 16px) 16px, calc(100% - 16px) 16px,
                16px calc(100% - 16px), 16px calc(100% - 16px),
                calc(100% - 16px) calc(100% - 16px), calc(100% - 16px) calc(100% - 16px),
                0 0, 0 0 !important;
            background-size:
                18px 1px, 1px 18px,
                18px 1px, 1px 18px,
                18px 1px, 1px 18px,
                18px 1px, 1px 18px,
                56px 56px, 56px 56px !important;
            transition: border-color 0.2s ease, background-color 0.2s ease !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #3a5948 !important;
            background-color: #0e1210 !important;
        }
        [data-testid="stFileUploaderDropzone"]:focus-visible {
            outline: none !important;
            box-shadow: 0 0 0 1px #4c8266 !important;
        }
        [data-testid="stFileUploaderDropzone"]::before {
            content: "";
            display: block;
            width: 44px;
            height: 44px;
            margin-bottom: 2px;
            background-repeat: no-repeat;
            background-position: center;
            background-size: 44px 44px;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' fill='none'%3E%3Crect x='9' y='9' width='30' height='30' stroke='%23486e59' stroke-width='1' stroke-dasharray='3 3'/%3E%3Ccircle cx='24' cy='24' r='7.5' stroke='%23ece9e2' stroke-opacity='0.8' stroke-width='1'/%3E%3Cpath d='M24 4v10M24 34v10M4 24h10M34 24h10' stroke='%235da07c' stroke-width='1.1'/%3E%3Ccircle cx='24' cy='24' r='1.5' fill='%235da07c'/%3E%3C/svg%3E");
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            gap: 8px !important;
            margin: 0 auto !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > span {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            gap: 6px !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
            font-size: 0 !important;
            color: transparent !important;
            line-height: 1 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::after {
            content: "Drop satellite imagery to begin analysis";
            font-family: 'Instrument Serif', Georgia, serif !important;
            font-size: 28px !important;
            font-weight: 400 !important;
            color: #ece9e2 !important;
            letter-spacing: -0.01em !important;
            line-height: 1.2 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > small {
            font-size: 0 !important;
            color: transparent !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
            content: "PNG · JPG · JPEG  ·  RGB SCENES RESAMPLED TO 512 × 512 PX";
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 11px !important;
            letter-spacing: 0.11em !important;
            color: #7c857e !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #244836 !important;
            color: #ece9e2 !important;
            border: 1px solid #3c7056 !important;
            border-radius: 2px !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 11px !important;
            font-weight: 500 !important;
            letter-spacing: 0.12em !important;
            text-transform: uppercase !important;
            padding: 10px 26px !important;
            min-height: 38px !important;
            transition: background 0.18s ease, border-color 0.18s ease !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #2f5d46 !important;
            border-color: #549171 !important;
            color: #f6f3ed !important;
        }
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&display=swap');

        :root {{
            --bg-canvas: #0a0c0b;
            --bg-surface: #101311;
            --bg-viewport: #060807;
            --border-subtle: #1d2320;
            --border-strong: #2d3631;
            --accent-forest: #2f5d46;
            --accent-forest-bright: #5da07c;
            --text-primary: #ece9e2;
            --text-secondary: #9ba39c;
            --text-muted: #68716a;
            --color-forest: #3b8c61;
            --color-deforest: #c7543e;
            --color-other: #5e7491;
        }}

        /* App Shell */
        html, body, [class*="css"], .stApp {{
            background-color: var(--bg-canvas) !important;
            color: var(--text-primary) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main {{
            background-color: var(--bg-canvas) !important;
        }}

        /* Hide Streamlit chrome */
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        #MainMenu,
        footer {{
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }}

        .block-container {{
            max-width: 1380px !important;
            padding: 0 2.25rem 2.25rem 2.25rem !important;
            margin: 0 auto !important;
        }}

        /* Subtle vertical spacing reset */
        [data-testid="stVerticalBlock"] {{
            gap: 0.9rem !important;
        }}

        /* Masthead */
        .sylva-masthead {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 18px 0 16px 0;
            border-bottom: 1px solid var(--border-subtle);
            margin-bottom: 6px;
        }}
        .sylva-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .sylva-mark {{
            width: 24px;
            height: 24px;
            display: block;
            flex-shrink: 0;
        }}
        .sylva-wordmark {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 25px;
            line-height: 1;
            letter-spacing: 0.04em;
            color: var(--text-primary);
            font-weight: 400;
        }}
        .sylva-divider-v {{
            width: 1px;
            height: 14px;
            background: var(--border-strong);
            margin: 0 2px;
        }}
        .sylva-tagline {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10.5px;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
        }}
        .sylva-masthead-meta {{
            display: flex;
            align-items: center;
            gap: 16px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10.5px;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--text-secondary);
        }}
        .sylva-status-dot {{
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--accent-forest-bright);
            margin-right: 6px;
            vertical-align: middle;
        }}

        /* Empty-State Editorial Hero */
        .sylva-hero {{
            display: grid;
            grid-template-columns: 1.35fr 0.65fr;
            gap: 48px;
            align-items: end;
            padding: 36px 0 26px 0;
        }}
        .sylva-eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10.5px;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--accent-forest-bright);
            margin-bottom: 14px;
        }}
        .sylva-headline {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: clamp(46px, 5vw, 66px);
            font-weight: 400;
            line-height: 0.98;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0 0 18px 0;
        }}
        .sylva-headline em {{
            font-style: italic;
            color: #d3cec3;
        }}
        .sylva-lead {{
            font-family: 'Inter', sans-serif;
            font-size: 14.5px;
            line-height: 1.6;
            color: var(--text-secondary);
            max-width: 560px;
            margin: 0;
        }}
        .sylva-taxonomy-panel {{
            border-top: 1px solid var(--border-subtle);
            padding-top: 14px;
        }}
        .sylva-taxonomy-title {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 12px;
        }}
        .sylva-taxonomy-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 7px 0;
            border-bottom: 1px solid #161b18;
            font-size: 12.5px;
        }}
        .sylva-taxonomy-row:last-child {{
            border-bottom: none;
        }}
        .sylva-taxonomy-left {{
            display: flex;
            align-items: center;
            gap: 10px;
            color: var(--text-primary);
        }}
        .sylva-swatch {{
            width: 8px;
            height: 8px;
            border-radius: 1px;
            flex-shrink: 0;
        }}
        .sylva-taxonomy-code {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10.5px;
            color: var(--text-muted);
            letter-spacing: 0.08em;
        }}

        /* Empty-State Spec Footer */
        .sylva-spec-strip {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 28px;
            border-top: 1px solid var(--border-subtle);
            margin-top: 18px;
            padding-top: 18px;
        }}
        .sylva-spec-item-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 6px;
        }}
        .sylva-spec-item-value {{
            font-family: 'Inter', sans-serif;
            font-size: 13px;
            color: var(--text-primary);
            margin-bottom: 3px;
        }}
        .sylva-spec-item-note {{
            font-family: 'Inter', sans-serif;
            font-size: 12px;
            color: var(--text-secondary);
            line-height: 1.45;
        }}

        /* Uploader dynamic styles */
        {uploader_css}

        /* Analysis Rail (Right Column) */
        [data-testid="stColumn"]:has(.sylva-rail-anchor) {{
            border-left: 1px solid var(--border-subtle) !important;
            padding-left: 26px !important;
        }}
        [data-testid="stColumn"]:has(.sylva-rail-anchor) [data-testid="stVerticalBlock"] {{
            gap: 0.5rem !important;
        }}
        .sylva-rail {{
            padding: 0;
        }}
        .sylva-section-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin: 0 0 14px 0;
        }}
        .sylva-primary-metrics {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            padding-bottom: 18px;
        }}
        .sylva-metric-tag {{
            display: flex;
            align-items: center;
            gap: 7px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 6px;
        }}
        .sylva-metric-hero {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 46px;
            line-height: 0.95;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }}
        .sylva-metric-hero .pct {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 14px;
            color: var(--text-muted);
            margin-left: 3px;
            vertical-align: 4px;
        }}

        /* Single stacked composition bar */
        .sylva-bar-track {{
            display: flex;
            width: 100%;
            height: 7px;
            gap: 2px;
            margin: 0 0 22px 0;
            background: transparent;
        }}
        .sylva-bar-seg {{
            height: 100%;
            min-width: 2px;
            border-radius: 1px;
        }}

        /* Class Ledger */
        .sylva-ledger {{
            border-top: 1px solid var(--border-subtle);
            margin-bottom: 20px;
        }}
        .sylva-ledger-row {{
            padding: 13px 0 11px 0;
            border-bottom: 1px solid #161b18;
        }}
        .sylva-ledger-top {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 4px;
        }}
        .sylva-ledger-name {{
            display: flex;
            align-items: center;
            gap: 9px;
            font-size: 13.5px;
            font-weight: 500;
            color: var(--text-primary);
        }}
        .sylva-ledger-pct {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 13.5px;
            font-weight: 500;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }}
        .sylva-ledger-sub {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            padding-left: 17px;
            margin-bottom: 8px;
        }}
        .sylva-ledger-desc {{
            font-size: 11.5px;
            color: var(--text-muted);
        }}
        .sylva-ledger-px {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10.5px;
            color: var(--text-secondary);
            font-variant-numeric: tabular-nums;
        }}
        .sylva-rule-track {{
            margin-left: 17px;
            height: 2px;
            background: #171c19;
            width: calc(100% - 17px);
        }}
        .sylva-rule-fill {{
            height: 100%;
        }}

        /* Forest Monitoring Insights */
        .sylva-insights {{
            padding: 2px 0 18px 0;
            margin-bottom: 16px;
            border-bottom: 1px solid var(--border-subtle);
        }}
        .sylva-flag-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 10px;
        }}
        .sylva-flag-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 8px;
            border-radius: 2px;
            border: 1px solid transparent;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 9.5px;
            font-weight: 500;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            white-space: nowrap;
        }}
        .sylva-insights-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 10px;
            padding: 9px 0;
            border-top: 1px solid #161b18;
            border-bottom: 1px solid #161b18;
        }}
        .sylva-insights-stat-k {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 9.5px;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 3px;
        }}
        .sylva-insights-stat-v {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 13px;
            font-weight: 500;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }}
        .sylva-insights-note {{
            font-family: 'Inter', sans-serif;
            font-size: 11px;
            line-height: 1.5;
            color: var(--text-muted);
            margin-top: 6px;
        }}
        .sylva-insights-rule {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 9.5px;
            color: var(--text-muted);
            letter-spacing: 0.04em;
        }}

        /* Summary Prose */
        .sylva-summary {{
            font-family: 'Inter', sans-serif;
            font-size: 13px;
            line-height: 1.6;
            color: var(--text-secondary);
        }}

        /* Spec KV table */
        .sylva-kv {{
            margin-bottom: 20px;
        }}
        .sylva-kv-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 5px 0;
            font-size: 11.5px;
        }}
        .sylva-kv-k {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--text-muted);
        }}
        .sylva-kv-v {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 11px;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }}

        /* Export Buttons */
        .sylva-export-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 10px;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin: 14px 0 8px 0;
        }}
        [data-testid="stDownloadButton"] button {{
            width: 100% !important;
            background: #111513 !important;
            color: var(--text-primary) !important;
            border: 1px solid #26302b !important;
            border-radius: 2px !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 10.5px !important;
            font-weight: 500 !important;
            letter-spacing: 0.09em !important;
            text-transform: uppercase !important;
            padding: 8px 12px !important;
            min-height: 36px !important;
            transition: background 0.16s ease, border-color 0.16s ease !important;
        }}
        [data-testid="stDownloadButton"] button:hover {{
            background: #182720 !important;
            border-color: #3f7359 !important;
            color: #f6f3ed !important;
        }}

        /* Disclaimer */
        .sylva-disclaimer {{
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid #161b18;
            font-family: 'Inter', sans-serif;
            font-size: 11px;
            line-height: 1.5;
            color: var(--text-muted);
        }}

        /* Spinner */
        [data-testid="stSpinner"] {{
            background: #0f1311 !important;
            border: 1px solid #222b26 !important;
            border-radius: 2px !important;
            padding: 16px 20px !important;
            color: var(--text-secondary) !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 11.5px !important;
            letter-spacing: 0.08em !important;
        }}

        /* Responsive adjustments */
        @media (max-width: 980px) {{
            .block-container {{
                padding: 0 1.1rem 2rem 1.1rem !important;
            }}
            .sylva-hero {{
                grid-template-columns: 1fr;
                gap: 24px;
                padding: 24px 0 20px 0;
            }}
            .sylva-spec-strip {{
                grid-template-columns: 1fr;
                gap: 16px;
            }}
            .sylva-rail {{
                border-left: none;
                padding-left: 0;
            }}
            [data-testid="stColumn"]:has(.sylva-rail-anchor) {{
                border-left: none !important;
                border-top: 1px solid var(--border-subtle) !important;
                padding-left: 0 !important;
                padding-top: 22px !important;
                margin-top: 12px !important;
            }}
            .sylva-masthead-meta,
            .sylva-divider-v,
            .sylva-tagline {{
                display: none;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Interactive Satellite Comparison & Overlay Viewer (Zero-dependency Canvas)
# ---------------------------------------------------------------------------
def render_geospatial_viewer(result: dict, filename: str) -> None:
    orig_b64 = base64.b64encode(result["orig_png"]).decode("ascii")
    meta_b64 = base64.b64encode(result["meta_png"]).decode("ascii")

    safe_meta = json.dumps(
        {
            "filename": filename,
            "origWidth": result["orig_width"],
            "origHeight": result["orig_height"],
            "geoPalette": GEO_COLOR_MAP.tolist(),
            "rawPalette": RAW_COLOR_MAP.tolist(),
            "classNames": ["Forest", "Deforestation", "Other"],
            "classHex": [c["hex"] for c in CLASS_META],
        }
    ).replace("</", "<\\/")

    viewer_html = f"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <link rel="preconnect" href="https://fonts.googleapis.com" />
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
      <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap" rel="stylesheet" />
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
          background: #0a0c0b;
          color: #ece9e2;
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
          overflow: hidden;
          user-select: none;
          -webkit-user-select: none;
        }}
        .viewer {{
          border: 1px solid #1d2320;
          border-radius: 2px;
          background: #060807;
          display: flex;
          flex-direction: column;
        }}
        /* Top toolbar */
        .toolbar {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          padding: 0 14px;
          height: 44px;
          background: #0e110f;
          border-bottom: 1px solid #1d2320;
        }}
        .tabs {{
          display: flex;
          align-items: stretch;
          height: 100%;
          gap: 2px;
        }}
        .tab {{
          background: transparent;
          border: none;
          border-bottom: 2px solid transparent;
          color: #848d86;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 10.5px;
          letter-spacing: 0.1em;
          text-transform: uppercase;
          padding: 0 12px;
          cursor: pointer;
          transition: color 0.15s ease, border-color 0.15s ease;
          white-space: nowrap;
        }}
        .tab:hover {{ color: #ece9e2; }}
        .tab.active {{
          color: #ece9e2;
          border-bottom-color: #5da07c;
        }}
        .tools-right {{
          display: flex;
          align-items: center;
          gap: 8px;
        }}
        .seg-group {{
          display: inline-flex;
          border: 1px solid #222a26;
          border-radius: 2px;
          overflow: hidden;
        }}
        .seg-btn {{
          background: transparent;
          border: none;
          color: #7d867f;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 10px;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          padding: 4px 9px;
          cursor: pointer;
          transition: background 0.14s ease, color 0.14s ease;
        }}
        .seg-btn + .seg-btn {{ border-left: 1px solid #222a26; }}
        .seg-btn:hover {{ color: #ece9e2; }}
        .seg-btn.active {{
          background: #1d2d25;
          color: #ece9e2;
        }}
        .toggle-btn {{
          background: transparent;
          border: 1px solid #222a26;
          border-radius: 2px;
          color: #7d867f;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 10px;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          padding: 4px 9px;
          cursor: pointer;
          transition: all 0.14s ease;
          white-space: nowrap;
        }}
        .toggle-btn:hover {{ color: #ece9e2; border-color: #36453d; }}
        .toggle-btn.active {{
          background: #1d2d25;
          border-color: #3f7359;
          color: #ece9e2;
        }}

        /* Main imagery stage */
        .stage {{
          position: relative;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 18px 20px;
          height: 548px;
          background: #060807;
          background-image:
            linear-gradient(to right, rgba(236,233,226,0.018) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(236,233,226,0.018) 1px, transparent 1px);
          background-size: 40px 40px;
        }}
        .frame-single {{
          position: relative;
          height: 100%;
          max-height: 512px;
          aspect-ratio: 1 / 1;
          max-width: 100%;
          background: #040504;
          border: 1px solid #232b27;
          overflow: hidden;
          cursor: ew-resize;
        }}
        .frame-single.overlay-mode,
        .frame-single.mask-mode {{
          cursor: crosshair;
        }}
        .frame-single canvas {{
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          display: block;
          image-rendering: auto;
        }}
        .corner-tag {{
          position: absolute;
          top: 10px;
          padding: 4px 8px;
          background: rgba(8, 10, 9, 0.78);
          border: 1px solid rgba(236, 233, 226, 0.14);
          font-family: 'IBM Plex Mono', monospace;
          font-size: 9.5px;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          color: #e4e0d8;
          pointer-events: none;
          z-index: 6;
          backdrop-filter: blur(4px);
        }}
        .corner-tag.left {{ left: 10px; }}
        .corner-tag.right {{ right: 10px; }}
        .peek-btn {{
          position: absolute;
          bottom: 10px;
          right: 10px;
          padding: 5px 10px;
          background: rgba(8, 10, 9, 0.84);
          border: 1px solid rgba(236, 233, 226, 0.22);
          border-radius: 2px;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 9.5px;
          letter-spacing: 0.1em;
          text-transform: uppercase;
          color: #ece9e2;
          cursor: pointer;
          z-index: 7;
          transition: border-color 0.15s ease, background 0.15s ease;
        }}
        .peek-btn:hover, .peek-btn.active {{
          background: #1c2e25;
          border-color: #5da07c;
        }}

        /* Split Curtain */
        .divider {{
          position: absolute;
          top: 0;
          bottom: 0;
          left: 50%;
          width: 1px;
          background: rgba(236, 233, 226, 0.92);
          pointer-events: none;
          z-index: 5;
          box-shadow: 0 0 8px rgba(0, 0, 0, 0.65);
        }}
        .handle {{
          position: absolute;
          top: 50%;
          left: 50%;
          transform: translate(-50%, -50%);
          width: 30px;
          height: 30px;
          border-radius: 50%;
          background: #0c0f0d;
          border: 1px solid rgba(236, 233, 226, 0.88);
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 3px;
          z-index: 6;
          pointer-events: none;
          box-shadow: 0 2px 10px rgba(0, 0, 0, 0.7);
        }}
        .handle span {{
          width: 0;
          height: 0;
          border-top: 4px solid transparent;
          border-bottom: 4px solid transparent;
        }}
        .handle .arr-l {{ border-right: 4px solid #ece9e2; }}
        .handle .arr-r {{ border-left: 4px solid #ece9e2; }}

        /* Crosshair dot for hover */
        .hover-reticle {{
          position: absolute;
          width: 14px;
          height: 14px;
          border: 1px solid rgba(236, 233, 226, 0.85);
          border-radius: 50%;
          transform: translate(-50%, -50%);
          pointer-events: none;
          z-index: 8;
          display: none;
          box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.6);
        }}

        /* Side by side layout */
        .frame-dual {{
          display: none;
          width: 100%;
          height: 100%;
          align-items: center;
          justify-content: center;
          gap: 14px;
        }}
        .dual-pane {{
          position: relative;
          height: auto;
          max-height: 100%;
          width: min(48%, 490px);
          aspect-ratio: 1 / 1;
          border: 1px solid #232b27;
          background: #040504;
          overflow: hidden;
          cursor: crosshair;
        }}
        .dual-pane canvas {{
          width: 100%;
          height: 100%;
          display: block;
        }}

        /* Footer control & telemetry bar */
        .footer {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 16px;
          padding: 0 14px;
          height: 46px;
          background: #0e110f;
          border-top: 1px solid #1d2320;
          flex-wrap: nowrap;
        }}
        .footer-left {{
          display: flex;
          align-items: center;
          gap: 18px;
          min-width: 0;
        }}
        .slider-wrap {{
          display: flex;
          align-items: center;
          gap: 9px;
        }}
        .ctrl-label {{
          font-family: 'IBM Plex Mono', monospace;
          font-size: 9.5px;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          color: #778079;
          white-space: nowrap;
        }}
        .ctrl-val {{
          font-family: 'IBM Plex Mono', monospace;
          font-size: 10.5px;
          color: #ece9e2;
          font-variant-numeric: tabular-nums;
          min-width: 30px;
          text-align: right;
        }}
        input[type="range"] {{
          -webkit-appearance: none;
          appearance: none;
          width: 92px;
          height: 2px;
          background: #2b3530;
          outline: none;
          cursor: pointer;
        }}
        input[type="range"]::-webkit-slider-thumb {{
          -webkit-appearance: none;
          appearance: none;
          width: 10px;
          height: 10px;
          border-radius: 50%;
          background: #ece9e2;
          border: 1.5px solid #2f5d46;
          cursor: pointer;
        }}
        input[type="range"]::-moz-range-thumb {{
          width: 10px;
          height: 10px;
          border-radius: 50%;
          background: #ece9e2;
          border: 1.5px solid #2f5d46;
          cursor: pointer;
        }}
        .focus-pills {{
          display: flex;
          align-items: center;
          gap: 4px;
        }}
        .focus-btn {{
          display: inline-flex;
          align-items: center;
          gap: 5px;
          background: transparent;
          border: 1px solid #202723;
          border-radius: 2px;
          color: #7d867f;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 9.5px;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          padding: 4px 7px;
          cursor: pointer;
          transition: all 0.14s ease;
          white-space: nowrap;
        }}
        .focus-btn:hover {{ color: #ece9e2; border-color: #36453d; }}
        .focus-btn.active {{
          background: #171e1a;
          border-color: #3a4f44;
          color: #ece9e2;
        }}
        .dot {{
          width: 6px;
          height: 6px;
          border-radius: 1px;
          display: inline-block;
        }}
        .telemetry {{
          font-family: 'IBM Plex Mono', monospace;
          font-size: 10px;
          letter-spacing: 0.08em;
          color: #8f9890;
          text-transform: uppercase;
          white-space: nowrap;
          font-variant-numeric: tabular-nums;
          display: flex;
          align-items: center;
          gap: 8px;
        }}
        .telemetry strong {{
          color: #ece9e2;
          font-weight: 500;
        }}
      </style>
    </head>
    <body>
      <div class="viewer">
        <div class="toolbar">
          <div class="tabs" role="tablist" aria-label="Inspection view modes">
            <button class="tab active" data-mode="compare" role="tab">Compare</button>
            <button class="tab" data-mode="overlay" role="tab">Overlay</button>
            <button class="tab" data-mode="dual" role="tab">Side by Side</button>
            <button class="tab" data-mode="mask" role="tab">Class Mask</button>
          </div>
          <div class="tools-right">
            <div class="seg-group" aria-label="Color palette">
              <button class="seg-btn active" data-palette="geo" title="Muted geospatial palette">Geo</button>
              <button class="seg-btn" data-palette="raw" title="Original dataset RGB palette">Raw</button>
            </div>
            <button class="toggle-btn" id="contourBtn" title="Highlight class boundary contours">Contours</button>
          </div>
        </div>

        <div class="stage">
          <!-- Single Frame (Compare / Overlay / Mask) -->
          <div class="frame-single" id="singleFrame" tabindex="0" aria-label="Interactive satellite comparison viewport">
            <canvas id="canvasMain" width="512" height="512"></canvas>
            <div class="divider" id="divider"></div>
            <div class="handle" id="handle"><span class="arr-l"></span><span class="arr-r"></span></div>
            <div class="corner-tag left" id="tagLeft">Optical Source</div>
            <div class="corner-tag right" id="tagRight">Segmentation</div>
            <button class="peek-btn" id="peekBtn" style="display:none;">Hold · Source</button>
            <div class="hover-reticle" id="reticleSingle"></div>
          </div>

          <!-- Dual Side-by-Side Frame -->
          <div class="frame-dual" id="dualFrame">
            <div class="dual-pane" id="paneLeft">
              <canvas id="canvasDualOrig" width="512" height="512"></canvas>
              <div class="corner-tag left">Optical Source</div>
              <div class="hover-reticle" id="reticleDualL"></div>
            </div>
            <div class="dual-pane" id="paneRight">
              <canvas id="canvasDualMask" width="512" height="512"></canvas>
              <div class="corner-tag right">Segmentation Map</div>
              <div class="hover-reticle" id="reticleDualR"></div>
            </div>
          </div>
        </div>

        <div class="footer">
          <div class="footer-left">
            <div class="slider-wrap" id="opacityWrap">
              <span class="ctrl-label">Opacity</span>
              <input type="range" id="opacitySlider" min="0" max="100" value="58" aria-label="Segmentation overlay opacity" />
              <span class="ctrl-val" id="opacityVal">58%</span>
            </div>
            <div class="focus-pills" aria-label="Isolate class">
              <button class="focus-btn active" data-focus="-1">All</button>
              <button class="focus-btn" data-focus="0"><span class="dot" style="background:#3b8c61;"></span>Forest</button>
              <button class="focus-btn" data-focus="1"><span class="dot" style="background:#c7543e;"></span>Cleared</button>
              <button class="focus-btn" data-focus="2"><span class="dot" style="background:#5e7491;"></span>Other</button>
            </div>
          </div>
          <div class="telemetry" id="telemetry">
            <span>512 × 512 PX</span>
            <span>·</span>
            <span>Hover to inspect</span>
          </div>
        </div>
      </div>

      <script>
        (function () {{
          const META = {safe_meta};
          const SIZE = 512;

          const state = {{
            mode: "compare",
            palette: "geo",
            contours: false,
            opacity: 0.58,
            focus: -1,
            split: 0.50,
            peek: false,
            dragging: false,
            ready: false,
          }};

          const origImg = new Image();
          const metaImg = new Image();
          let origData = null;
          let classIds = null;
          let confVals = null;
          let edgeMask = null;

          // Offscreen canvases for fast pixel compositing
          const overlayCanvas = document.createElement("canvas");
          overlayCanvas.width = SIZE;
          overlayCanvas.height = SIZE;
          const overlayCtx = overlayCanvas.getContext("2d");

          const maskCanvas = document.createElement("canvas");
          maskCanvas.width = SIZE;
          maskCanvas.height = SIZE;
          const maskCtx = maskCanvas.getContext("2d");

          const origCanvas = document.createElement("canvas");
          origCanvas.width = SIZE;
          origCanvas.height = SIZE;
          const origCtx = origCanvas.getContext("2d");

          const canvasMain = document.getElementById("canvasMain");
          const ctxMain = canvasMain.getContext("2d");
          const canvasDualOrig = document.getElementById("canvasDualOrig");
          const ctxDualOrig = canvasDualOrig.getContext("2d");
          const canvasDualMask = document.getElementById("canvasDualMask");
          const ctxDualMask = canvasDualMask.getContext("2d");

          const singleFrame = document.getElementById("singleFrame");
          const dualFrame = document.getElementById("dualFrame");
          const divider = document.getElementById("divider");
          const handle = document.getElementById("handle");
          const tagLeft = document.getElementById("tagLeft");
          const tagRight = document.getElementById("tagRight");
          const peekBtn = document.getElementById("peekBtn");
          const opacityWrap = document.getElementById("opacityWrap");
          const opacitySlider = document.getElementById("opacitySlider");
          const opacityVal = document.getElementById("opacityVal");
          const contourBtn = document.getElementById("contourBtn");
          const telemetry = document.getElementById("telemetry");
          const reticleSingle = document.getElementById("reticleSingle");
          const reticleDualL = document.getElementById("reticleDualL");
          const reticleDualR = document.getElementById("reticleDualR");
          const paneLeft = document.getElementById("paneLeft");
          const paneRight = document.getElementById("paneRight");

          let loaded = 0;
          function onAssetLoad() {{
            loaded += 1;
            if (loaded < 2) return;

            origCtx.drawImage(origImg, 0, 0, SIZE, SIZE);
            origData = origCtx.getImageData(0, 0, SIZE, SIZE).data;

            const tmp = document.createElement("canvas");
            tmp.width = SIZE;
            tmp.height = SIZE;
            const tctx = tmp.getContext("2d");
            tctx.drawImage(metaImg, 0, 0, SIZE, SIZE);
            const md = tctx.getImageData(0, 0, SIZE, SIZE).data;

            classIds = new Uint8Array(SIZE * SIZE);
            confVals = new Uint8Array(SIZE * SIZE);
            for (let i = 0; i < SIZE * SIZE; i++) {{
              classIds[i] = md[i * 4];
              confVals[i] = md[i * 4 + 1];
            }}

            // Precompute 4-neighbor boundary edges for crisp contour mode
            edgeMask = new Uint8Array(SIZE * SIZE);
            for (let y = 0; y < SIZE; y++) {{
              for (let x = 0; x < SIZE; x++) {{
                const idx = y * SIZE + x;
                const c = classIds[idx];
                if (
                  (x + 1 < SIZE && classIds[idx + 1] !== c) ||
                  (y + 1 < SIZE && classIds[idx + SIZE] !== c)
                ) {{
                  edgeMask[idx] = 1;
                }}
              }}
            }}

            ctxDualOrig.drawImage(origCanvas, 0, 0);
            state.ready = true;
            rebuildLayers();
            render();
          }}

          function getPalette() {{
            return state.palette === "raw" ? META.rawPalette : META.geoPalette;
          }}

          function rebuildLayers() {{
            if (!state.ready) return;
            const pal = getPalette();
            const oImg = overlayCtx.createImageData(SIZE, SIZE);
            const mImg = maskCtx.createImageData(SIZE, SIZE);
            const od = oImg.data;
            const md = mImg.data;
            const a = state.opacity;
            const focus = state.focus;
            const showContours = state.contours;

            for (let i = 0; i < SIZE * SIZE; i++) {{
              const p = i * 4;
              const cls = classIds[i];
              const col = pal[cls] || pal[2];
              const sr = origData[p];
              const sg = origData[p + 1];
              const sb = origData[p + 2];
              const isEdge = showContours && edgeMask[i] === 1;

              const matches = focus === -1 || cls === focus;

              // Blended overlay layer
              if (matches) {{
                if (isEdge) {{
                  od[p] = 236;
                  od[p + 1] = 233;
                  od[p + 2] = 226;
                }} else {{
                  od[p] = Math.round(sr * (1 - a) + col[0] * a);
                  od[p + 1] = Math.round(sg * (1 - a) + col[1] * a);
                  od[p + 2] = Math.round(sb * (1 - a) + col[2] * a);
                }}
              }} else {{
                // Subtle desaturation/dimming when isolating a single class
                const luma = sr * 0.299 + sg * 0.587 + sb * 0.114;
                od[p] = Math.round(luma * 0.36);
                od[p + 1] = Math.round(luma * 0.36);
                od[p + 2] = Math.round(luma * 0.36);
              }}
              od[p + 3] = 255;

              // Isolated class mask layer
              if (matches) {{
                if (isEdge) {{
                  md[p] = 236;
                  md[p + 1] = 233;
                  md[p + 2] = 226;
                }} else {{
                  md[p] = col[0];
                  md[p + 1] = col[1];
                  md[p + 2] = col[2];
                }}
              }} else {{
                md[p] = 14;
                md[p + 1] = 17;
                md[p + 2] = 15;
              }}
              md[p + 3] = 255;
            }}

            overlayCtx.putImageData(oImg, 0, 0);
            maskCtx.putImageData(mImg, 0, 0);
            ctxDualMask.drawImage(maskCanvas, 0, 0);
          }}

          function render() {{
            if (!state.ready) return;

            const isDual = state.mode === "dual";
            singleFrame.style.display = isDual ? "none" : "block";
            dualFrame.style.display = isDual ? "flex" : "none";

            opacityWrap.style.opacity = state.mode === "mask" || state.mode === "dual" ? "0.35" : "1";
            opacitySlider.disabled = state.mode === "mask" || state.mode === "dual";

            singleFrame.classList.toggle("overlay-mode", state.mode === "overlay");
            singleFrame.classList.toggle("mask-mode", state.mode === "mask");

            if (isDual) {{
              return;
            }}

            const palLabel = state.palette === "raw" ? "Raw Class Map" : "Segmentation";

            if (state.mode === "compare") {{
              const splitPx = Math.round(state.split * SIZE);
              ctxMain.clearRect(0, 0, SIZE, SIZE);
              ctxMain.drawImage(origCanvas, 0, 0);

              if (splitPx < SIZE) {{
                ctxMain.save();
                ctxMain.beginPath();
                ctxMain.rect(splitPx, 0, SIZE - splitPx, SIZE);
                ctxMain.clip();
                ctxMain.drawImage(overlayCanvas, 0, 0);
                ctxMain.restore();
              }}

              const pct = (state.split * 100).toFixed(2) + "%";
              divider.style.display = "block";
              handle.style.display = "flex";
              divider.style.left = pct;
              handle.style.left = pct;
              tagLeft.style.display = state.split > 0.14 ? "block" : "none";
              tagRight.style.display = state.split < 0.86 ? "block" : "none";
              tagLeft.textContent = "Optical Source";
              tagRight.textContent = state.contours ? palLabel + " + Edges" : palLabel;
              peekBtn.style.display = "none";
            }} else if (state.mode === "overlay") {{
              divider.style.display = "none";
              handle.style.display = "none";
              ctxMain.drawImage(state.peek ? origCanvas : overlayCanvas, 0, 0);
              tagLeft.style.display = "block";
              tagLeft.textContent = state.peek
                ? "Optical Source (Peek)"
                : state.contours
                ? "Geospatial Overlay + Edges"
                : "Geospatial Overlay";
              tagRight.style.display = "none";
              peekBtn.style.display = "block";
            }} else if (state.mode === "mask") {{
              divider.style.display = "none";
              handle.style.display = "none";
              ctxMain.drawImage(state.peek ? origCanvas : maskCanvas, 0, 0);
              tagLeft.style.display = "block";
              tagLeft.textContent = state.peek ? "Optical Source (Peek)" : palLabel;
              tagRight.style.display = "none";
              peekBtn.style.display = "block";
            }}
          }}

          function updateTelemetryAt(x, y) {{
            if (!state.ready) return;
            const px = Math.max(0, Math.min(SIZE - 1, Math.floor(x)));
            const py = Math.max(0, Math.min(SIZE - 1, Math.floor(y)));
            const idx = py * SIZE + px;
            const cls = classIds[idx];
            const conf = (confVals[idx] / 255 * 100).toFixed(1);
            const hex = state.palette === "raw"
              ? `rgb(${{META.rawPalette[cls].join(",")}})`
              : META.classHex[cls];
            const name = META.classNames[cls];

            telemetry.innerHTML =
              `<span>XY <strong>${{String(px).padStart(3, "0")}}, ${{String(py).padStart(3, "0")}}</strong></span>` +
              `<span>·</span>` +
              `<span><span class="dot" style="background:${{hex}};margin-right:5px;vertical-align:middle;"></span><strong>${{name}}</strong></span>` +
              `<span>·</span>` +
              `<span>P <strong>${{conf}}%</strong></span>`;
          }}

          function resetTelemetry() {{
            if (state.mode === "compare") {{
              telemetry.innerHTML =
                `<span>SPLIT <strong>${{Math.round(state.split * 100)}}%</strong></span>` +
                `<span>·</span>` +
                `<span>Drag to compare</span>`;
            }} else {{
              telemetry.innerHTML =
                `<span>512 × 512 PX</span>` +
                `<span>·</span>` +
                `<span>Hover to inspect</span>`;
            }}
          }}

          // Pointer handlers for Single Frame
          function setSplitFromClientX(clientX) {{
            const rect = singleFrame.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
            state.split = ratio;
            render();
          }}

          singleFrame.addEventListener("pointerdown", (e) => {{
            if (e.target === peekBtn) return;
            if (state.mode !== "compare") return;
            state.dragging = true;
            singleFrame.setPointerCapture(e.pointerId);
            setSplitFromClientX(e.clientX);
            const rect = singleFrame.getBoundingClientRect();
            updateTelemetryAt(
              ((e.clientX - rect.left) / rect.width) * SIZE,
              ((e.clientY - rect.top) / rect.height) * SIZE
            );
          }});

          singleFrame.addEventListener("pointermove", (e) => {{
            const rect = singleFrame.getBoundingClientRect();
            const nx = (e.clientX - rect.left) / rect.width;
            const ny = (e.clientY - rect.top) / rect.height;
            if (state.dragging && state.mode === "compare") {{
              setSplitFromClientX(e.clientX);
            }}
            if (nx >= 0 && nx <= 1 && ny >= 0 && ny <= 1) {{
              updateTelemetryAt(nx * SIZE, ny * SIZE);
              if (state.mode !== "compare") {{
                reticleSingle.style.display = "block";
                reticleSingle.style.left = (nx * 100).toFixed(2) + "%";
                reticleSingle.style.top = (ny * 100).toFixed(2) + "%";
              }} else {{
                reticleSingle.style.display = "none";
              }}
            }}
          }});

          singleFrame.addEventListener("pointerup", () => {{
            state.dragging = false;
          }});

          singleFrame.addEventListener("pointerleave", () => {{
            state.dragging = false;
            reticleSingle.style.display = "none";
            resetTelemetry();
          }});

          singleFrame.addEventListener("keydown", (e) => {{
            if (state.mode !== "compare") return;
            if (e.key === "ArrowLeft") {{
              state.split = Math.max(0, state.split - 0.02);
              render();
              resetTelemetry();
            }} else if (e.key === "ArrowRight") {{
              state.split = Math.min(1, state.split + 0.02);
              render();
              resetTelemetry();
            }}
          }});

          // Synchronized hover crosshairs for Side-by-Side
          function bindDualHover(pane) {{
            pane.addEventListener("pointermove", (e) => {{
              const rect = pane.getBoundingClientRect();
              const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
              const lx = (nx * 100).toFixed(2) + "%";
              const ly = (ny * 100).toFixed(2) + "%";
              reticleDualL.style.display = "block";
              reticleDualR.style.display = "block";
              reticleDualL.style.left = lx;
              reticleDualL.style.top = ly;
              reticleDualR.style.left = lx;
              reticleDualR.style.top = ly;
              updateTelemetryAt(nx * SIZE, ny * SIZE);
            }});
            pane.addEventListener("pointerleave", () => {{
              reticleDualL.style.display = "none";
              reticleDualR.style.display = "none";
              resetTelemetry();
            }});
          }}
          bindDualHover(paneLeft);
          bindDualHover(paneRight);

          // Hold-to-peek source button
          peekBtn.addEventListener("pointerdown", () => {{
            state.peek = true;
            peekBtn.classList.add("active");
            render();
          }});
          const endPeek = () => {{
            if (!state.peek) return;
            state.peek = false;
            peekBtn.classList.remove("active");
            render();
          }};
          peekBtn.addEventListener("pointerup", endPeek);
          peekBtn.addEventListener("pointerleave", endPeek);
          window.addEventListener("pointerup", endPeek);

          // Mode tabs
          document.querySelectorAll(".tab").forEach((btn) => {{
            btn.addEventListener("click", () => {{
              document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
              btn.classList.add("active");
              state.mode = btn.dataset.mode;
              state.peek = false;
              peekBtn.classList.remove("active");
              reticleSingle.style.display = "none";
              render();
              resetTelemetry();
            }});
          }});

          // Palette toggle
          document.querySelectorAll(".seg-btn").forEach((btn) => {{
            btn.addEventListener("click", () => {{
              document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
              btn.classList.add("active");
              state.palette = btn.dataset.palette;
              rebuildLayers();
              render();
            }});
          }});

          // Contours toggle
          contourBtn.addEventListener("click", () => {{
            state.contours = !state.contours;
            contourBtn.classList.toggle("active", state.contours);
            rebuildLayers();
            render();
          }});

          // Opacity slider
          opacitySlider.addEventListener("input", () => {{
            const v = Number(opacitySlider.value);
            state.opacity = v / 100;
            opacityVal.textContent = v + "%";
            rebuildLayers();
            render();
          }});

          // Class focus filter
          document.querySelectorAll(".focus-btn").forEach((btn) => {{
            btn.addEventListener("click", () => {{
              document.querySelectorAll(".focus-btn").forEach((b) => b.classList.remove("active"));
              btn.classList.add("active");
              state.focus = Number(btn.dataset.focus);
              rebuildLayers();
              render();
            }});
          }});

          origImg.onload = onAssetLoad;
          metaImg.onload = onAssetLoad;
          origImg.src = "data:image/png;base64,{orig_b64}";
          metaImg.src = "data:image/png;base64,{meta_b64}";
        }})();
      </script>
    </body>
    </html>
    """

    components.html(viewer_html, height=644, scrolling=False)


# ---------------------------------------------------------------------------
# UI Rendering
# ---------------------------------------------------------------------------
def render_masthead() -> None:
    st.markdown(
        """
        <header class="sylva-masthead">
          <div class="sylva-brand">
            <svg class="sylva-mark" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
              <rect x="2" y="2" width="20" height="20" stroke="#2f5d46" stroke-width="1.2"/>
              <path d="M2 15.5C6.5 14 9.5 10.5 12 10.5C14.5 10.5 17.5 13 22 11.5" stroke="#5da07c" stroke-width="1.2"/>
              <path d="M2 19C6.5 17.5 9.5 15 12 15C14.5 15 17.5 17 22 15.5" stroke="#ece9e2" stroke-opacity="0.55" stroke-width="1"/>
              <circle cx="12" cy="7" r="1.4" fill="#ece9e2"/>
            </svg>
            <span class="sylva-wordmark">SYLVA</span>
            <span class="sylva-divider-v"></span>
            <span class="sylva-tagline">Earth Observation · Deforestation Segmentation</span>
          </div>
          <div class="sylva-masthead-meta">
            <span><span class="sylva-status-dot"></span>U-Net Ready</span>
            <span>512 × 512 px</span>
            <span>F1 0.7134 · IoU 0.6555</span>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_empty_hero() -> None:
    st.markdown(
        """
        <section class="sylva-hero">
          <div>
            <div class="sylva-eyebrow">Satellite Canopy Intelligence</div>
            <h1 class="sylva-headline">Read the canopy <em>from orbit.</em></h1>
            <p class="sylva-lead">
              Upload an optical RGB satellite scene to run pixel-level U-Net segmentation.
              Inspect intact forest cover, cleared zones, and non-forest terrain directly
              over the imagery with split comparison, contour boundaries, and class telemetry.
            </p>
          </div>
          <div class="sylva-taxonomy-panel">
            <div class="sylva-taxonomy-title">Segmentation Classes</div>
            <div class="sylva-taxonomy-row">
              <div class="sylva-taxonomy-left">
                <span class="sylva-swatch" style="background:#3b8c61;"></span>
                <span>Forest Cover</span>
              </div>
              <span class="sylva-taxonomy-code">CLASS 00</span>
            </div>
            <div class="sylva-taxonomy-row">
              <div class="sylva-taxonomy-left">
                <span class="sylva-swatch" style="background:#c7543e;"></span>
                <span>Deforestation</span>
              </div>
              <span class="sylva-taxonomy-code">CLASS 01</span>
            </div>
            <div class="sylva-taxonomy-row">
              <div class="sylva-taxonomy-left">
                <span class="sylva-swatch" style="background:#5e7491;"></span>
                <span>Other Terrain</span>
              </div>
              <span class="sylva-taxonomy-code">CLASS 02</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_empty_footer() -> None:
    st.markdown(
        """
        <section class="sylva-spec-strip">
          <div>
            <div class="sylva-spec-item-label">01 · Input Pipeline</div>
            <div class="sylva-spec-item-value">Optical RGB Satellite Tiles</div>
            <div class="sylva-spec-item-note">Accepts PNG, JPG, or JPEG imagery and resamples inputs to 512 × 512 px normalized tensors before inference.</div>
          </div>
          <div>
            <div class="sylva-spec-item-label">02 · Model Architecture</div>
            <div class="sylva-spec-item-value">7-Level U-Net · Checkpoint U6_E_1201</div>
            <div class="sylva-spec-item-note">Hosted on Hugging Face with reported validation metrics of F1 0.7134 and IoU 0.6555 across three classes.</div>
          </div>
          <div>
            <div class="sylva-spec-item-label">03 · Interpretation Scope</div>
            <div class="sylva-spec-item-value">Model-Predicted Pixel Proportions</div>
            <div class="sylva-spec-item-note">Results represent pixel-wise softmax predictions for visual triage, not independently verified deforestation measurements.</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_rail(result: dict, filename: str) -> None:
    pcts = result["percentages"]
    counts = result["counts"]
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    summary_text = html.escape(summarize_scene(pcts))
    flag = get_investigation_flag(pcts[1])

    ledger_rows_html = []
    for meta, pct, px in zip(CLASS_META, pcts, counts):
        ledger_rows_html.append(
            '<div class="sylva-ledger-row">'
            '<div class="sylva-ledger-top">'
            f'<span class="sylva-ledger-name"><span class="sylva-swatch" style="background:{meta["hex"]};"></span>{meta["name"]}</span>'
            f'<span class="sylva-ledger-pct">{pct:.2f}%</span>'
            '</div>'
            '<div class="sylva-ledger-sub">'
            f'<span class="sylva-ledger-desc">{meta["detail"]}</span>'
            f'<span class="sylva-ledger-px">{px:,} px</span>'
            '</div>'
            '<div class="sylva-rule-track">'
            f'<div class="sylva-rule-fill" style="width:{max(pct, 0.0):.2f}%;background:{meta["hex"]};"></div>'
            '</div>'
            '</div>'
        )

    rail_html = (
        '<div class="sylva-rail-anchor"></div>'
        '<aside class="sylva-rail">'
        '<div class="sylva-section-label">Land-Cover Composition</div>'
        '<div class="sylva-primary-metrics">'
        '<div>'
        '<div class="sylva-metric-tag">'
        '<span class="sylva-swatch" style="background:#c7543e;"></span>'
        'Deforestation'
        '</div>'
        f'<div class="sylva-metric-hero">{pcts[1]:.1f}<span class="pct">%</span></div>'
        '</div>'
        '<div>'
        '<div class="sylva-metric-tag">'
        '<span class="sylva-swatch" style="background:#3b8c61;"></span>'
        'Forest Cover'
        '</div>'
        f'<div class="sylva-metric-hero">{pcts[0]:.1f}<span class="pct">%</span></div>'
        '</div>'
        '</div>'
        '<div class="sylva-bar-track" aria-label="Land-cover proportion bar">'
        f'<div class="sylva-bar-seg" style="width:{pcts[0]:.3f}%;background:#3b8c61;"></div>'
        f'<div class="sylva-bar-seg" style="width:{pcts[1]:.3f}%;background:#c7543e;"></div>'
        f'<div class="sylva-bar-seg" style="width:{pcts[2]:.3f}%;background:#5e7491;"></div>'
        '</div>'
        f'<div class="sylva-ledger">{"".join(ledger_rows_html)}</div>'
        '<div class="sylva-insights" aria-label="Forest Monitoring Insights">'
        '<div class="sylva-section-label">Forest Monitoring Insights</div>'
        '<div class="sylva-flag-row">'
        '<span class="sylva-kv-k">Investigation Flag</span>'
        '<span class="sylva-flag-badge" '
        f'style="color:{flag["fg"]};background:{flag["bg"]};border-color:{flag["border"]};">'
        f'<span class="sylva-swatch" style="width:6px;height:6px;border-radius:50%;background:{flag["dot"]};"></span>'
        f'{flag["label"]}'
        '</span>'
        '</div>'
        '<div class="sylva-insights-grid">'
        '<div>'
        '<div class="sylva-insights-stat-k">Forest Cover</div>'
        f'<div class="sylva-insights-stat-v">{pcts[0]:.2f}%</div>'
        '</div>'
        '<div>'
        '<div class="sylva-insights-stat-k">Detected Deforestation</div>'
        f'<div class="sylva-insights-stat-v">{pcts[1]:.2f}%</div>'
        '</div>'
        '</div>'
        f'<div class="sylva-summary">{summary_text}</div>'
        '<div class="sylva-insights-note">'
        f'Threshold rule: <span class="sylva-insights-rule">{html.escape(flag["rule"])}</span>. '
        'Based only on current predicted pixel proportions — an indication for review, not a future-risk prediction.'
        '</div>'
        '</div>'
        '<div class="sylva-section-label">Scene & Model Metadata</div>'
        '<div class="sylva-kv">'
        f'<div class="sylva-kv-row"><span class="sylva-kv-k">Source Size</span><span class="sylva-kv-v">{result["orig_width"]} × {result["orig_height"]} px</span></div>'
        '<div class="sylva-kv-row"><span class="sylva-kv-k">Inference Tile</span><span class="sylva-kv-v">512 × 512 px RGB</span></div>'
        '<div class="sylva-kv-row"><span class="sylva-kv-k">Architecture</span><span class="sylva-kv-v">U-Net · 7 levels</span></div>'
        '<div class="sylva-kv-row"><span class="sylva-kv-k">Checkpoint</span><span class="sylva-kv-v">U6_E_1201</span></div>'
        f'<div class="sylva-kv-row"><span class="sylva-kv-k">Mean Softmax</span><span class="sylva-kv-v">{result["mean_confidence"]:.1f}%</span></div>'
        '</div>'
        '<div class="sylva-export-label">Export Artifacts</div>'
        '</aside>'
    )
    st.html(rail_html)

    st.download_button(
        label="Download Composite Overlay (.png)",
        data=result["overlay_png"],
        file_name=f"{stem}_sylva_overlay.png",
        mime="image/png",
        use_container_width=True,
    )
    st.download_button(
        label="Download Raw Class Mask (.png)",
        data=result["raw_mask_png"],
        file_name=f"{stem}_sylva_mask.png",
        mime="image/png",
        use_container_width=True,
    )

    st.markdown(
        """
        <div class="sylva-disclaimer">
          Results represent model-predicted pixel proportions, not independently
          verified deforestation measurements.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Flow
# ---------------------------------------------------------------------------
def main() -> None:
    render_masthead()

    widget_file = st.session_state.get("sylva_uploader")
    has_image = widget_file is not None

    inject_styles(has_image=has_image)

    if not has_image:
        render_empty_hero()

    # Keep a single persistent file_uploader mounted across both states so uploads never reset
    uploaded_file = st.file_uploader(
        "Upload a satellite image",
        type=["png", "jpg", "jpeg"],
        key="sylva_uploader",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.session_state["sylva_has_image"] = False
        render_empty_footer()
        return

    st.session_state["sylva_has_image"] = True
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if st.session_state.get("sylva_last_hash") != file_hash:
        with st.spinner("Running U-Net segmentation on satellite scene..."):
            result = run_segmentation(file_bytes)
        st.session_state["sylva_last_hash"] = file_hash
        st.session_state["sylva_last_result"] = result
    else:
        result = st.session_state["sylva_last_result"]

    col_stage, col_rail = st.columns([2.25, 1.0], gap="medium")

    with col_stage:
        render_geospatial_viewer(result=result, filename=uploaded_file.name)

    with col_rail:
        render_analysis_rail(result=result, filename=uploaded_file.name)


if __name__ == "__main__":
    main()
