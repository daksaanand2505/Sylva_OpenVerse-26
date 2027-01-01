# Sylva

Sylva is a satellite-image deforestation detection application that uses a pretrained three-class U-Net to produce a pixel-level segmentation map. The application identifies areas predicted as **Forest**, **Deforestation**, and **Other** and reports the proportion of image pixels assigned to each class.

The project includes a Streamlit web interface, a reusable U-Net implementation, a pretrained model artifact, dataset utilities, validation scripts, and command-line inference support.

> **Important scientific note:** Sylva's percentages are model-predicted pixel proportions. They are not independently verified deforestation measurements and should not be interpreted as a substitute for field surveys, authoritative change detection, or geospatial ground-truth analysis.

## Table of Contents

- [Problem statement](#problem-statement)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Model](#model)
- [Inference pipeline](#inference-pipeline)
- [Segmentation and percentage calculation](#segmentation-and-percentage-calculation)
- [Technology stack](#technology-stack)
- [Application and deployment architecture](#application-and-deployment-architecture)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Validation](#validation)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Responsible use](#responsible-use)

## Problem statement

Deforestation is difficult to monitor consistently over large, remote, or frequently changing areas. Satellite imagery provides broad spatial coverage, but manual interpretation does not scale efficiently and may introduce inconsistency.

Sylva explores an automated segmentation workflow that takes a satellite image and produces a three-class map. The goal is to support rapid visual screening and produce a simple, interpretable summary of predicted land-cover composition.

## Objectives

- Accept satellite imagery through a browser-based interface.
- Normalize uploaded images to the model input size.
- Use a pretrained U-Net to predict Forest, Deforestation, and Other regions.
- Render a color-coded segmentation map.
- Calculate and display the proportion of pixels assigned to each class.
- Provide command-line inference and validation utilities.
- Clearly communicate that the output is a model prediction rather than verified environmental measurement.

## Dataset

The repository's supplied dataset contains:

- **322 image/mask pairs**
- **512 x 512 pixel** RGB images
- **512 x 512 pixel** corresponding masks
- Three semantic classes:
  - **Forest**
  - **Deforestation**
  - **Other**

The project utilities use matching filenames to associate images and masks. The mask color mapping used by the application and validation code is:

| Class | RGB color |
| --- | --- |
| Forest | `(11, 195, 72)` |
| Deforestation | `(226, 19, 15)` |
| Other | `(51, 15, 200)` |

The repository contains the data under `dataset_08_04_2021/data_shaffled_8_04_2021/`. Dataset provenance, geographic coverage, acquisition dates, sensor specifications, annotation procedures, train/validation/test splits, and quality-control information should be documented before using the project for research or operational claims.

## Model

Sylva uses a pretrained U-Net defined in `unet_model.py`. The network accepts RGB tensors with shape `(512, 512, 3)` and returns three softmax channels with shape `(512, 512, 3)`.

### Architecture

- Encoder levels use 32, 64, 128, 256, and 512 filters.
- A 2048-filter bottleneck captures high-level spatial features.
- Decoder levels progressively upsample features and use skip connections.
- Two 3 x 3 convolution layers are used in each convolution block.
- ReLU activations are used in convolutional blocks.
- A 1 x 1 convolution with softmax produces one probability distribution per pixel.
- `argmax` over the three output channels selects the predicted class at each pixel.

The model weights are supplied as:

```text
U6_E_1201-F1_0.7134-IOU_0.6555.h5
```

The filename includes reported F1 and IoU values, but these values should be treated as historical model-reporting metadata until their dataset split, evaluation protocol, and calculation are independently reproduced and documented.

The pretrained model used by the Streamlit application is downloaded at runtime from Hugging Face Hub. The application builds the matching U-Net and loads the downloaded weights.

## Inference pipeline

1. A user uploads a PNG, JPEG, or JPG image.
2. PIL loads the image and converts it to RGB.
3. The image is resized to 512 x 512.
4. Pixel values are converted to `float32` and divided by 255.
5. A batch dimension is added, producing a tensor of shape `(1, 512, 512, 3)`.
6. The pretrained U-Net produces three per-pixel class probabilities.
7. `argmax` converts probabilities to a class ID from 0 to 2.
8. Class IDs are mapped to the visualization colors.
9. Pixel counts and percentages are calculated and displayed.

The command-line `predict.py` script follows the same core preprocessing and inference flow and optionally displays the original image and predicted mask with Matplotlib.

## Segmentation and percentage calculation

For a 512 x 512 prediction:

```text
total_pixels = 512 x 512 = 262,144
class_percentage = predicted_pixels_for_class / total_pixels x 100
```

The application computes one percentage for each of the three class IDs. The reported values sum to approximately 100 percent, subject to normal floating-point display rounding.

The segmentation map is a visualization of predicted pixel labels. It does not establish a verified land-change event, deforestation area, geographical extent, or temporal change.

## Technology stack

- **Python**
- **TensorFlow / Keras** for model construction and inference
- **NumPy** for array processing
- **Pillow** for image loading and resizing
- **Streamlit** for the web interface
- **Matplotlib** for local visualization
- **Hugging Face Hub** for remote model-weight retrieval
- **h5py** for model artifact inspection

The exact runtime versions are defined in `requirements.txt`.

## Application and deployment architecture

```text
User browser
    |
    | uploads image
    v
Streamlit application
    |
    | download/cache on first model load
    v
Hugging Face Hub model repository
    |
    | .h5 weights
    v
TensorFlow U-Net (512 x 512 x 3 -> 512 x 512 x 3)
    |
    | argmax class map
    v
Colored segmentation map + pixel percentages
```

The current application is a Streamlit process with no separate API or database. Model weights are downloaded and cached by `huggingface_hub` when the cached model resource is first loaded. The application performs inference in the running Streamlit process.

For public deployment, the Streamlit service, model repository, runtime resource limits, image-size restrictions, request handling, logging, and privacy policy should be configured explicitly. The repository does not currently include infrastructure-as-code or a production hardening configuration.

## Getting started

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- Windows:

```bash
.venv\Scripts\activate
```

- macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, upload an image, and inspect the segmentation result.

### 4. Run command-line prediction

```bash
python predict.py
```

The script currently uses the bundled sample path `dataset_08_04_2021/data_shaffled_8_04_2021/images/100.png`.

## Usage

1. Upload a PNG, JPG, or JPEG satellite image.
2. Wait for model loading and inference.
3. Review the original image beside the color-coded segmentation.
4. Read the Forest, Deforestation, and Other predicted pixel percentages.
5. Interpret the result only as a model-predicted composition.

## Validation

The repository includes `validate.py`, which:

- Loads the pretrained weights.
- Preprocesses a sample image.
- Produces a predicted class mask.
- Converts an RGB ground-truth mask into class IDs.
- Calculates pixel accuracy and per-class IoU.

The project also includes dataset inspection and setup utilities. Before presenting validation claims, run evaluation across a clearly documented dataset split and report:

- Dataset split and sample count
- Class balance
- Per-class precision, recall, IoU, and F1
- Pixel accuracy
- Confusion matrix
- Confidence interval or repeated-seed results
- Hardware and software versions
- Independent human or geospatial verification

`validate.py` is a small single-image utility and is not, by itself, a complete held-out test procedure.

## Project structure

```text
app.py                  Streamlit application
unet_model.py           U-Net architecture
predict.py              Command-line inference example
validate.py             Single-image validation utility
requirements.txt        Python dependencies
inspect_dataset.py      Dataset inspection utility
inspect_mask.py         Mask color inspection utility
verify_dataset.py       Image/mask pairing utility
check_h5.py             Weight artifact inspection utility
dataset_08_04_2021/     Dataset and supporting reports
U6_E_1201-...h5         Pretrained model weights
```

## Limitations

- The model is pretrained; no end-to-end training pipeline is presented in the application.
- The 322-image dataset size is limited and may not represent all sensors, seasons, resolutions, regions, or atmospheric conditions.
- Dataset provenance and annotation quality are not fully documented in the repository.
- Inference on a single resized 512 x 512 image may lose spatial detail.
- Resize and normalization are fixed operations; no radiometric or sensor-specific correction is implemented.
- Softmax output is a model score, not a calibrated probability of real-world deforestation.
- Percentages describe predicted pixels within the submitted image, not verified hectares or geographic area.
- The model does not compare two dates and therefore does not directly measure deforestation over time.
- A single RGB image cannot establish causal or temporal change.
- The pretrained weights are downloaded from an external model repository at runtime.
- Streamlit inference has no explicit production authentication, authorization, abuse protection, audit trail, or privacy controls.
- Validation evidence should not be generalized without a reproducible held-out evaluation.

## Future improvements

- Document dataset provenance, geospatial metadata, sensor characteristics, annotation protocol, and licensing.
- Add reproducible train/validation/test splits and full held-out evaluation.
- Report class-balanced metrics, confusion matrices, confidence intervals, and failure examples.
- Calibrate probabilities and communicate prediction uncertainty.
- Add temporal imagery and explicit change detection.
- Convert pixel percentages to georeferenced area estimates using resolution and sensor metadata.
- Support geospatial raster formats and preserve projection and coordinate-reference information.
- Add tiling for large images and variable-resolution inputs.
- Add model-card and datasheet documentation.
- Add automated tests for preprocessing, output shapes, and class accounting.
- Add containerization, deployment manifests, monitoring, and production security controls.
- Train or fine-tune with regional, seasonal, sensor, and weather diversity.
- Add human review and authoritative verification workflows before environmental decisions.

## Responsible use

Sylva is a screening and visualization project, not a certified monitoring system. Do not use it alone to allocate enforcement resources, claim verified forest loss, calculate statutory compliance, or make consequential environmental decisions. Any operational use should combine model output with geospatial expertise, independent imagery, field verification, and appropriate governance.
