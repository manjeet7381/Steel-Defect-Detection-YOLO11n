# Steel Surface Defect Detection using YOLO11n

A deep learning-based industrial computer vision project for automated steel surface defect detection and localization using **YOLO11n** and the **NEU-DET dataset**. The project implements a complete workflow covering dataset preparation, model training, evaluation, and inference for automated visual quality inspection.

---

## Project Overview

Surface defects in steel manufacturing can affect product quality, reliability, and production efficiency. Traditional manual inspection can be time-consuming and subject to human variability.

This project explores an automated inspection approach using YOLO11n to detect and localize surface defects in steel images. The trained model identifies defect regions and predicts their corresponding classes, bounding boxes, and confidence scores.

The project focuses on a lightweight object detection model suitable for exploring computer vision applications in manufacturing and industrial quality control.

## Objectives

- Automate steel surface defect detection using deep learning.
- Detect and localize defects in steel surface images.
- Classify multiple categories of surface defects.
- Develop a reproducible dataset preparation and training pipeline.
- Evaluate the model using standard object detection metrics.
- Visualize detection results for inspection and analysis.

## Defect Categories

The model identifies six types of steel surface defects from the NEU-DET dataset.

| Class ID | Defect Category |
|---|---|
| 0 | Crazing |
| 1 | Inclusion |
| 2 | Patches |
| 3 | Pitted Surface |
| 4 | Rolled-in Scale |
| 5 | Scratches |

## Model Architecture

**Model:** YOLO11n (Nano)

YOLO11n is a lightweight object detection model designed for computational efficiency and fast inference. It was selected for this project to explore the balance between detection performance, model size, and inference speed.

The model produces:

- Defect class predictions
- Bounding-box coordinates
- Detection confidence scores

### Detection Workflow

1. Acquire steel surface images.
2. Prepare and preprocess the dataset.
3. Convert annotations into YOLO format.
4. Train the YOLO11n model using transfer learning.
5. Perform object detection on unseen images.
6. Apply confidence filtering and post-processing.
7. Generate annotated images and evaluation results.

---

## Dataset

**Dataset:** NEU Surface Defect Detection (NEU-DET)

NEU-DET is a benchmark dataset containing grayscale steel surface images annotated with six types of defects.

The dataset is divided into training, validation, and test subsets for model development and performance evaluation.

### Dataset Structure

```text
data/
└── neu_yolo/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    │
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

Annotations are stored in YOLO format, containing the defect class and normalized bounding-box coordinates.

> The dataset is not included in this repository. Download it from the original source and prepare the dataset locally.

### Dataset Configuration

The dataset configuration is maintained in `data.yaml`.

```yaml
path: data/neu_yolo

train: images/train
val: images/val
test: images/test

nc: 6

names:
  0: crazing
  1: inclusion
  2: patches
  3: pitted_surface
  4: rolled-in_scale
  5: scratches
```

Adjust the dataset path according to your local setup.

---

## Data Preparation

The data preparation pipeline includes:

- Dataset organization
- Annotation conversion from Pascal VOC XML to YOLO format
- Train, validation, and test splitting
- Dataset structure verification
- Label and image consistency checks

The prepared dataset is used for model training, validation, and final testing.

---

## Training Configuration

The model was trained using the Ultralytics YOLO framework with transfer learning.

| Parameter | Configuration |
|---|---|
| Model | YOLO11n |
| Task | Object Detection |
| Dataset | NEU-DET |
| Number of Classes | 6 |
| Input Image Size | 640 × 640 |
| Epochs | 100 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Weight Decay | 0.0005 |
| Learning Rate Schedule | Cosine |
| Early Stopping Patience | 20 |
| Random Seed | 42 |
| Hardware Acceleration | CUDA GPU |

Training configurations may be adjusted depending on the available hardware and model performance.

---

## Repository Structure

```text
Steel-Defect-Detection-YOLO11n/
│
├── scripts/
│   ├── check_dataset.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── weights/
│   └── best.pt
│
├── results/
│   ├── test_metrics.json
│   └── sample_predictions/
│
├── data.yaml
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

> Dataset files and training runs are excluded from the repository. The trained checkpoint is maintained separately using Git LFS.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Deep learning framework |
| Ultralytics YOLO11 | Object detection and training |
| OpenCV | Image processing and visualization |
| NumPy | Numerical computation |
| Pandas | Results and data handling |
| Matplotlib | Evaluation plots and visualization |
| CUDA | GPU acceleration |
| Git & Git LFS | Version control and model checkpoint storage |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/manjeet7381/Steel-Defect-Detection-YOLO11n.git

cd Steel-Defect-Detection-YOLO11n
```

### 2. Create a Virtual Environment

```bash
python -m venv steel_env
```

Activate the environment on Windows:

```cmd
steel_env\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

---

## Model Training

Prepare and verify your dataset configuration before training.

### Dataset verification

```bash
python scripts/check_dataset.py
```

### Dataset preparation

```bash
python scripts/prepare_dataset.py
```

### Train the model

```bash
python scripts/train.py
```

The training pipeline uses pretrained YOLO11n weights and the dataset configuration defined in `data.yaml`.

Training outputs, model checkpoints, loss curves, and validation results are generated by the training framework and saved locally.

---

## Model Evaluation

The trained model is evaluated on the held-out test set to assess its ability to detect and localize steel surface defects.

```bash
python scripts/evaluate.py
```

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision | Fraction of predicted detections that are correct |
| Recall | Fraction of ground-truth defects successfully detected |
| mAP@0.50 | Mean Average Precision at IoU threshold 0.50 |
| mAP@0.50:0.95 | Mean Average Precision averaged over IoU thresholds 0.50 to 0.95 |

The evaluation results are recorded in:

```text
results/test_metrics.json
```

Metrics should be interpreted together. High precision with low recall may indicate missed defects, while a high recall with low precision may produce excessive false alarms.

---

## Prediction and Inference

The trained checkpoint can be used to perform inference on steel surface images.

### Predict on a Single Image

```bash
python scripts/predict.py
```

The prediction script uses the trained model to detect defects, annotate the image, and generate visual outputs.

### Prediction Outputs

The detection output can include:

- Bounding boxes around detected defects
- Predicted defect category
- Confidence score
- Annotated images for visual inspection

Sample inference results are available in:

```text
results/sample_predictions/
```

---

## Results and Visualization

The project includes sample prediction images and test evaluation outputs.

### Sample Predictions

Review the images available in `results/sample_predictions/` to see the model's defect localization results.

### Evaluation Artifacts

Depending on the training and evaluation run, the following visualizations can be generated:

- Training loss and metric curves
- Confusion matrix
- Precision–Recall curve
- Confidence plots
- Annotated defect detection images

Performance values should be taken from the actual test evaluation output rather than assumed or manually entered.

---

## Applications

Potential applications of this computer vision approach include:

- Automated steel surface inspection
- Manufacturing quality control
- Surface defect localization
- Production-line monitoring
- Smart manufacturing
- Industrial machine vision systems

---

## Limitations

- Small benchmark datasets may limit generalization to real production environments.
- Subtle defects and low-contrast patterns can be difficult to detect.
- Performance may vary with lighting, texture, camera settings, and surface conditions.
- Bounding-box detection does not provide precise defect pixel boundaries.
- Industrial deployment requires validation using representative production data.

---

## Future Improvements

- Improve detection performance on small and low-contrast defects.
- Explore higher-resolution inference for fine defect patterns.
- Compare YOLO model variants and architectures.
- Optimize inference speed for production-line applications.
- Evaluate robustness under varying imaging and illumination conditions.
- Integrate industrial camera acquisition and real-time inspection.
- Explore deployment using ONNX and optimized inference runtimes.

---

## Author

**Manjeet Sahu**

- GitHub: [@manjeet7381](https://github.com/manjeet7381)
- LinkedIn: [Manjeet Sahu]([https://linkedin.com/in/manjeetsahu-576340211](https://www.linkedin.com/in/manjeet-sahu-576340211/?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_view_base_contact_details%3B%2F%2F395IaQSky1J2vtbGo2yw%3D%3D))

---

## Disclaimer

This project is intended for educational, research, and portfolio purposes. The results presented are based on experiments using the NEU-DET benchmark dataset and should not be considered a validated industrial inspection system without further testing on production data.
