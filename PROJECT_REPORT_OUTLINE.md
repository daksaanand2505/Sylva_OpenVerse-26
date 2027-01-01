# Sylva: Project Report Outline

This outline is designed for a hackathon submission or technical project report. Replace bracketed placeholders with final team, competition, repository, deployment, and evidence details.

## 1. Title Page

- Project title: Sylva
- Subtitle: Satellite-Based Deforestation Detection
- Team name and member names
- Institution or organization
- Hackathon name and submission date
- Repository or demo URL
- Optional project logo or representative segmentation result

## 2. Executive Summary

- Briefly describe the problem, proposed solution, and target users.
- Summarize the pretrained U-Net, 322-image dataset, web interface, and output.
- State that Sylva reports predicted pixel proportions rather than independently verified deforestation measurements.
- Include the main result only when supported by reproducible evaluation.

## 3. Problem Statement

### 3.1 Context

- Explain the scale and consequences of deforestation.
- Describe challenges in timely, consistent monitoring.

### 3.2 Current Challenges

- Manual interpretation does not scale efficiently.
- Large, remote, or frequently changing areas are difficult to monitor.
- Results may vary with observer, sensor, season, and available evidence.

### 3.3 Motivation

- Explain why automated satellite-image segmentation can support rapid screening.
- Clarify that the tool is intended to assist analysis, not replace authoritative monitoring.

## 4. Project Objectives

- Accept a satellite image through a simple web interface.
- Normalize input to the model requirements.
- Produce a three-class segmentation map.
- Display Forest, Deforestation, and Other predictions.
- Calculate predicted pixel proportions.
- Clearly communicate uncertainty and limitations.
- Provide reproducible inference and validation utilities.

## 5. Scope

### 5.1 In Scope

- Single-image RGB upload and resize.
- Three-class semantic segmentation.
- Segmentation visualization and pixel proportions.
- Streamlit deployment.
- Command-line inference and validation utilities.

### 5.2 Out of Scope

- Temporal change detection.
- Verified hectare or georeferenced area calculations.
- Field verification.
- Automated compliance or enforcement decisions.
- Production-grade authentication, privacy, or abuse controls.

## 6. Dataset Description

### 6.1 Dataset Summary

- 322 satellite images.
- 322 corresponding masks.
- 512 x 512 RGB images.
- 512 x 512 masks.
- Three classes: Forest, Deforestation, and Other.

### 6.2 Class and Color Definition

| Class | RGB color |
| --- | --- |
| Forest | `(11, 195, 72)` |
| Deforestation | `(226, 19, 15)` |
| Other | `(51, 15, 200)` |

### 6.3 Dataset Provenance

Document:

- Source and licensing.
- Geographic region and coverage.
- Sensor and acquisition conditions.
- Image dates and temporal resolution.
- Annotation process and annotators.
- Ground-truth quality control.
- Known biases and exclusion criteria.

### 6.4 Data Preparation

- Matching image/mask filenames.
- RGB conversion.
- Resizing to 512 x 512.
- Mask color-to-class conversion.
- Pixel normalization to `[0, 1]`.
- Train/validation/test split, if used for a documented evaluation.

## 7. Methodology

### 7.1 Pretrained U-Net

- Explain that Sylva uses pretrained weights rather than training a model from scratch in this application.
- Describe the encoder, bottleneck, decoder, skip connections, and softmax output.
- State input/output tensor shapes.
- Identify the pretrained weight file and model repository.

### 7.2 Image Preprocessing

1. Load the uploaded image.
2. Convert to RGB.
3. Resize to 512 x 512.
4. Convert to `float32`.
5. Divide by 255.
6. Add a batch dimension.

### 7.3 Inference

1. Run the tensor through the U-Net.
2. Obtain three channel scores at every pixel.
3. Apply `argmax` to obtain class IDs.
4. Map class IDs to visualization colors.

### 7.4 Segmentation and Percentage Calculation

- Define total pixels as `512 x 512`.
- Define class count and percentage formula.
- Explain that the percentages describe predicted pixels in the submitted image.
- State explicitly that they are not verified deforestation measurements.

## 8. System Architecture

### 8.1 Application Flow

```text
User -> Streamlit upload -> preprocessing -> pretrained U-Net
     -> segmentation map -> percentage summary
```

### 8.2 Deployment Architecture

- Streamlit application process.
- Hugging Face Hub model-weight retrieval.
- Cached model resource.
- TensorFlow inference runtime.
- Browser interface.
- Optional cloud hosting and model-cache configuration.

### 8.3 Component Responsibilities

| Component | Responsibility |
| --- | --- |
| `app.py` | User interface, preprocessing, inference, visualization |
| `unet_model.py` | U-Net architecture |
| `predict.py` | Command-line inference example |
| `validate.py` | Single-image validation utility |
| Hugging Face Hub | Remote pretrained-weight distribution |
| Dataset utilities | Dataset inspection and pairing checks |

## 9. Technology Stack

- Python
- TensorFlow/Keras
- NumPy
- Pillow
- Streamlit
- Matplotlib
- Hugging Face Hub
- h5py

Include exact dependency versions from `requirements.txt` and environment details in the final report.

## 10. Results

Present only reproducible results. Suggested structure:

- Sample segmentation images.
- Forest, Deforestation, and Other percentage examples.
- Pixel accuracy.
- Per-class IoU.
- Per-class precision, recall, and F1.
- Confusion matrix.
- Failure cases.
- Runtime or resource observations.

Clearly label model-predicted outputs and distinguish them from verified measurements.

## 11. Evaluation Method

Document:

- Test split and sample count.
- Number of independent evaluation images.
- Metric formulas.
- Ground-truth mask conversion.
- Hardware and software versions.
- Repeated-seed or cross-validation protocol.
- Human/geospatial verification, if performed.

The existing single-image `validate.py` flow is useful for development but is not sufficient for a complete scientific evaluation.

## 12. Discussion

- Explain what worked well.
- Explain false positives and false negatives.
- Discuss class ambiguity and visual similarity.
- Discuss the effect of resizing and image quality.
- Explain whether the model can distinguish temporal change.
- Reiterate that pixel percentages are not verified environmental measurements.

## 13. Limitations

- Pretrained model; no end-to-end training pipeline in the application.
- Limited and potentially geographically or seasonally narrow dataset.
- Incomplete dataset provenance in the repository.
- Fixed 512 x 512 resize.
- No sensor-specific radiometric correction.
- No calibrated uncertainty.
- No temporal change analysis.
- No verified hectare or georeferenced area conversion.
- Runtime dependency on Hugging Face Hub.
- No production security or privacy controls.
- Single-image validation is insufficient for broad claims.

## 14. Future Improvements

- Document provenance and licensing.
- Reproduce and expand held-out evaluation.
- Add uncertainty and probability calibration.
- Add temporal change detection.
- Add tiling and geospatial raster support.
- Convert pixels to georeferenced area using sensor metadata.
- Improve data diversity across regions, seasons, sensors, and weather.
- Fine-tune or retrain with reproducible experiments.
- Add automated tests and CI.
- Containerize and add deployment manifests.
- Add model-card, datasheet, security, and privacy documentation.
- Integrate human review and authoritative verification.

## 15. Responsible Use

- Describe Sylva as a screening and visualization aid.
- Prohibit reliance on it alone for enforcement, compliance, or verified environmental claims.
- Recommend independent imagery, field verification, and expert review.
- Explain privacy and licensing considerations for uploaded imagery.

## 16. Conclusion

- Summarize the solution and potential value.
- Restate the key limitation.
- Avoid overstating model performance or environmental impact.

## 17. References

Include:

- U-Net original paper.
- TensorFlow/Keras documentation.
- Streamlit documentation.
- Hugging Face Hub documentation.
- Dataset source and license.
- Satellite imagery source and sensor documentation.
- Relevant deforestation-monitoring references.

## 18. Appendices

- Architecture diagram.
- Dataset statistics.
- Metric formulas.
- Example input and output pairs.
- Error analysis.
- Installation and usage instructions.
- Environment and dependency versions.
- Team roles and contribution summary.
