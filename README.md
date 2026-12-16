# NeuroInsight

### AI-Based Brain Tumor Segmentation and 3D MRI Visualization

NeuroInsight is a local, web-based brain MRI analysis project that combines deep-learning-based tumor segmentation with interactive 2D slice viewing, 3D reconstruction, and region-wise tumor measurements.

The project brings MRI preprocessing, U-Net-based segmentation, visualization, and quantitative analysis together in one web application. It was developed as a Minor Project by students of the Department of Computer Science and Engineering, Oriental Institute of Science and Technology, Bhopal.

<p align="center">
  <img src="screenshots/neuroinsight-home-dashboard.png" alt="NeuroInsight home dashboard showing the MRI upload area, scan history, 2D slice viewer, and 3D reconstruction panel" width="100%" />
  <br />
  <em>NeuroInsight dashboard — upload area, scan history, 2D viewer, and 3D workspace.</em>
</p>

<p align="center">
  <img src="screenshots/neuroinsight-analysis-3d.png" alt="NeuroInsight analysis interface showing an MRI slice with tumor segmentation overlays, region-wise measurements, and a 3D brain reconstruction" width="100%" />
  <br />
  <em>NeuroInsight analysis view — segmented MRI regions, volume measurements, and 3D reconstruction.</em>
</p>

> **Research and educational use only.** NeuroInsight is an academic project, not a medical device or diagnostic tool. Its outputs are not a diagnosis and must not replace assessment by a qualified medical professional.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Key Features](#key-features)
5. [Tumor Regions](#tumor-regions)
6. [System Workflow](#system-workflow)
7. [Technology Stack](#technology-stack)
8. [Repository Structure](#repository-structure)
9. [Installation and Setup](#installation-and-setup)
10. [Using the Application](#using-the-application)
11. [API Overview](#api-overview)
12. [Evaluation Results](#evaluation-results)
13. [Privacy and Data Handling](#privacy-and-data-handling)
14. [Limitations and Future Work](#limitations-and-future-work)
15. [Project Team](#project-team)
16. [References](#references)

## Project Overview

Brain tumor assessment from MRI scans can involve reviewing multiple image slices and identifying tumor regions. Segmentation masks can also be difficult to interpret when presented without interactive visualization or quantitative measurements.

NeuroInsight aims to combine these stages in one local web application. The workflow accepts a volumetric MRI scan, preprocesses the image, applies a U-Net-based segmentation model, and presents the resulting regions through 2D slice views and 3D reconstructions. It also calculates region-wise measurements and provides analysis and report interfaces.

The project was developed in two academic phases:

- **Phase 1 — Research and system design:** problem definition, literature review, dataset and tool study, proposed architecture, and workflow planning.
- **Phase 2 — Implementation and evaluation:** integration of MRI preprocessing, U-Net segmentation, 2D/3D visualization, tumor metrics, report generation, and functional testing.

## Problem Statement

Brain MRI analysis can involve time-consuming manual identification and interpretation of tumor regions. Static segmentation outputs may not clearly communicate tumor shape, spatial relationships, or region-wise volume. NeuroInsight addresses this project challenge by combining automated segmentation, interactive visualization, and quantitative analysis in a single local web application.

## Objectives

- Prepare MRI volumes for model inference through preprocessing and intensity normalization.
- Apply deep-learning-based segmentation to identify tumor regions.
- Display MRI slices and segmentation overlays in 2D.
- Reconstruct segmented structures for interactive 3D visualization.
- Calculate region-wise voxel counts and volume measurements.
- Present scan analysis through dashboard and report interfaces.

## Key Features

- **MRI upload:** upload volumetric MRI files for analysis.
- **MRI preprocessing:** prepare scan data for segmentation.
- **U-Net-based segmentation:** generate tumor-region masks using the integrated model.
- **2D slice viewer:** explore MRI slices and corresponding segmentation overlays.
- **3D reconstruction:** visualize segmented structures as 3D mesh representations.
- **Tumor analytics:** review region-wise statistics, voxel counts, and volume measurements.
- **Reports and evaluation:** access the available analysis, evaluation, and report pages.
- **Local web application:** run the Flask application on a local machine.

## Tumor Regions

The project uses the following tumor-region labels:

| Label | Region | Description |
|---|---|---|
| NCR | Necrotic Core | Necrotic/non-enhancing tumor core |
| ED | Edema | Edema surrounding the tumor |
| ET | Enhancing Tumor | Contrast-enhancing tumor region |

The project implementation remaps BraTS segmentation label `4` to the project's `ET` label `3` when loading a ground-truth segmentation file.

## System Workflow

```text
MRI Volume (.nii / .nii.gz)
          |
          v
   MRI Preprocessing
 (normalization / resizing)
          |
          v
   U-Net Segmentation
          |
          v
   Post-processing Masks
          |
          +----------------------+
          |                      |
          v                      v
   2D Slice Viewer         3D Reconstruction
   and Overlays            (mesh generation)
          |                      |
          +----------+-----------+
                     |
                     v
          Tumor Metrics and
          Analysis Report
```

The project methodology describes intensity normalization, U-Net, morphological operations, Marching Cubes reconstruction, and volume calculation.

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Deep learning | PyTorch, U-Net |
| Medical imaging | NiBabel |
| Numerical and image processing | NumPy, SciPy, scikit-image, Pillow |
| 3D processing | PyVista, VTK, Marching Cubes |
| Data analysis | pandas, scikit-learn, Matplotlib |
| Optional AI explanation integration | Anthropic API (when configured) |
| Dataset referenced in project work | BraTS 2021 |

## Repository Structure

```text
NeuroInsight/
├── backend/
│   ├── evaluation/
│   ├── federated/
│   ├── reconstruction/
│   ├── reports/
│   ├── segmentation/
│   ├── utils/
│   ├── app.py
│   └── config.py
├── frontend/
│   ├── css/
│   ├── js/
│   ├── index.html
│   ├── evaluation.html
│   └── report.html
├── models/                 # Model files (excluded from Git)
├── outputs/                # Generated files (excluded from Git)
├── screenshots/            # README interface screenshots
├── run.py
└── .gitignore
```

The repository's `.gitignore` excludes the virtual environment, model files, generated outputs, and local MRI data. Large datasets, trained weights, and generated scan outputs should be managed separately from source code.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/anshiikaa001/NeuroInsight.git
cd NeuroInsight
```

### 2. Create and activate a virtual environment

**Windows Command Prompt:**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install Flask flask-cors python-dotenv numpy Pillow nibabel scipy scikit-image scikit-learn torch torchvision matplotlib pandas pyvista vtk
```

For the optional Anthropic-powered explanation endpoint, install its SDK:

```bash
python -m pip install anthropic
```

> **Dependency note:** A pinned `requirements.txt` is not currently included in the repository. Package versions and the PyTorch installation command may need adjustment for your operating system and hardware. For GPU-enabled PyTorch, use the official PyTorch installation selector.

### 4. Configure model files

The trained model weights are not included in this Git repository because the `models/` directory is ignored. Obtain the compatible checkpoint separately and place it at the location expected by `backend/config.py` and the segmentation code. Model-based inference requires the appropriate checkpoint to be available.

### 5. Start the application

From the project root, with the virtual environment activated:

```bash
python run.py serve
```

By default, the Flask server uses port `5000`. Open:

```text
http://127.0.0.1:5000
```

## Using the Application

1. Start the Flask server.
2. Open `http://127.0.0.1:5000` in a web browser.
3. Upload a supported volumetric MRI file (`.nii` or `.nii.gz`).
4. Allow preprocessing and segmentation to complete.
5. Explore MRI slices and segmentation overlays in the 2D viewer.
6. Review the 3D reconstruction and available analysis/report pages.

Processing time depends on scan size, hardware, and model configuration. Use only data that you are authorized to process.

## API Overview

The Flask backend exposes the following routes (refer to `backend/app.py`):

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serve the main frontend page |
| GET | `/api/health` | Check API and model-loading status |
| GET | `/api/scans` | List saved scan analyses |
| POST | `/api/upload` | Upload a scan and run the analysis/reconstruction pipeline |
| POST | `/api/segment` | Run segmentation and return scan metrics |
| GET | `/api/slice/<scan_id>/<axis>/<index>` | Retrieve a slice image, optionally with an overlay |
| GET | `/api/slice/<scan_id>/info` | Retrieve slice counts for a scan |
| GET | `/api/model3d/<scan_id>` | Retrieve a generated 3D mesh |
| GET | `/api/model3d/<scan_id>/list` | List generated mesh files |
| GET | `/api/metrics/<scan_id>` | Retrieve stored analysis metrics |
| GET | `/api/explain/<scan_id>/<label_id>` | Retrieve a region explanation |
| GET | `/api/federated/status` | Retrieve federated-learning status information |
| GET | `/evaluation` | Serve the evaluation page |
| GET | `/report` | Serve the report page |

The region-explanation endpoint can use a static explanation when no `ANTHROPIC_API_KEY` is configured. If the optional external explanation service is enabled, configure the key through an environment variable and do not commit secrets to Git.

## Evaluation Results

The Phase 2 project presentation reports the following segmentation metrics:

| Tumor Region | Dice Score | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| NCR | 0.91 | 0.86 | 0.92 | 0.89 |
| ED | 0.88 | 0.83 | 0.90 | 0.87 |
| ET | 0.93 | 0.89 | 0.94 | 0.91 |

The presentation also includes an example analysis with these reported measurements:

| Parameter | Reported result |
|---|---:|
| Necrotic Core volume | 48.03 mL |
| Edema volume | 71.18 mL |
| Enhancing Tumor volume | 88.82 mL |
| Total segmented voxels | 208,028 |

These values are reproduced from the Phase 2 presentation as project-reported results. They are not a guarantee of performance on other scans and should not be interpreted as clinically validated measurements. The Phase 2 presentation also records functional test cases for MRI upload, preprocessing, tumor segmentation, 2D slice display, and 3D visualization as passing.

## Privacy and Data Handling

- The application is designed to run locally using Flask.
- Local MRI files, model files, generated outputs, and the virtual environment are excluded from the repository by `.gitignore`.
- Do not commit identifiable patient data, private scans, API keys, credentials, or other sensitive information.
- Follow applicable institutional and data-protection requirements when handling medical images.

## Limitations and Future Work

The project presentations identify the following areas for future development:

- Improve segmentation accuracy and reduce processing time.
- Extend support to additional MRI modalities.
- Improve 3D visualization and analytics.
- Explore clinical decision-support workflows.
- Consider hospital information system integration and secure cloud deployment.
- Add dedicated doctor and patient portals, secure patient history, report sharing, and follow-up tracking.
- Explore AI-assisted treatment-planning support.

These are proposed enhancements and should not be read as claims that the features are currently implemented.

## Project Team

**Department of Computer Science and Engineering**  
Oriental Institute of Science and Technology, Bhopal

| Team Member | Student ID |
|---|---|
| Anshika Tiwari | 0105CS231038 |
| Aditi Vishwakarma | 0105CS231009 |
| Akshita Bhatia | 0105CS231022 |

## References

The project presentations refer to the following dataset, books, and research topics:

- BraTS 2021 — Brain Tumor Segmentation Challenge.
- The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.
- *Deep Learning*, Ian Goodfellow, Yoshua Bengio, and Aaron Courville, MIT Press, 2016.
- *Digital Image Processing* (4th ed.), Rafael C. Gonzalez and Richard E. Woods, Pearson, 2018.
- Research on U-Net, multi-modal brain tumor segmentation, attention-based 3D U-Net, multi-scale attention U-Net, lightweight U-Net, and multi-encoder convolutional networks.

---

<p align="center"><strong>NeuroInsight — from MRI slices to interpretable 2D and 3D tumor analysis.</strong></p>
