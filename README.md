# Disambiguating Similar Sign Language Gestures via MotionBERT and Pairwise ResNet Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)

## Overview

This repository provides the implementation of a hybrid framework for disambiguating visually similar dynamic American Sign Language (ASL) gestures (40 words).

1. **Global Motion Recognition (MotionBERT):** Classifies 48-point skeletal sequences (120 frames) across 40 ASL words.
2. **Fine-Grained Handshape Disambiguation (Pairwise ResNet50):** When MotionBERT predicts a confusable gesture group, the system dynamically routes the sample to a specialized ResNet50 classifier trained on multi-view 3D hand renders (11 azimuth angles, 224×224).

## Pretrained Models & Data

Pretrained weights and 48-point skeletal data are available on the **[Releases](../../releases)** page:

1. Download `checkpoints.zip` and `MotionBERT_Data_48Points.zip` from [Releases](../../releases).
2. Extract them directly into the project root directory.

> **Note:** Raw RGB videos and full rendered hand images (`dataset_images`) are not included in this repository. They can be regenerated using the preprocessing scripts provided.

## External Dependencies

Due to licensing terms (e.g., GPL-3.0 for `manopth` and MPI terms for MANO), external repositories and MANO models are not redistributed here. Please clone them into the project root:

- [MotionBERT](https://github.com/Walter0807/MotionBERT) → rename as `MotionBERT-main/`
- [Arbitrary-Hands-3D-Reconstruction (ACR)](https://github.com/ZhengdiYu/Arbitrary-Hands-3D-Reconstruction) → for 3D hand reconstruction from RGB videos
- [manopth](https://github.com/hassony2/manopth) & [MANO models](https://mano.is.tue.mpg.de/) → place models under `manopth/mano/models/`

## Directory Structure

```text
Arbitrary-Hands-3D-Reconstruction-main/
├── MotionBERT-main/               # External: MotionBERT repository
├── MotionBERT_Data_48Points/      # From Releases (train/ and test/ .npy sequences)
├── checkpoints/                   # From Releases
│   ├── motionbert_baseline_120frames/best_action.bin
│   └── resnet_group_models/right/
├── dataset_images/           # Rendered 224x224 hand images for ResNet evaluation
├── results/                       # Output metrics (.csv) and confusion matrices (.png)
└── Git/     # Name of the folder containing the code. Training, preprocessing, and evaluation scripts

```

> **Setup Tip:**
> 1. Clone or place this repository as the `Git/` folder directly inside `Arbitrary-Hands-3D-Reconstruction-main/` so that all relative paths work out of the box.
> 2. **Important:** Replace the original `Arbitrary-Hands-3D-Reconstruction-main/acr/main.py` with the `main.py` provided in this repository before running ACR preprocessing.

## Usage

Run the scripts from inside the `Git/` directory. (Enclose filenames in quotes `""` because they contain parentheses and spaces.)

### 1. Preprocessing (Optional: from raw videos)
> Make sure you have replaced `acr/main.py` with the `main.py` from this repository first.

1. **Collect Videos:**
   ```bash
   python "(0)Collect_video.py"
   ```
2. **3D Hand Reconstruction (ACR environment):** Extract frames and generate `.pkl` files in `acr_output/`.
   ```bash
   python "(1)video_to_pkl_ACR.py"
   ```
3. **Mesh Export (manopth + Open3D environment):** Convert `.pkl` files to left/right `.obj` hand meshes.
   ```bash
   python "(2)left_and_right_hand_obj_from_pkl_manopth.py"
   ```
4. **Multi-View Rendering (PyVista / manopth environment):** Render 11 azimuth views (224×224) into `dataset_images/`.
   ```bash
   python "(3)render_left_and_right_for_train_manopth.py"
   ```
5. **48-Point Skeletal Feature Extraction:** Generate `.npy` sequences in `MotionBERT_Data_48Points/`.
   ```bash
   python "(4)npy_48_manopth.py"
   ```

### 2. Training
* **Train MotionBERT (40-class baseline):**
  ```bash
  python "(Motionbert)classifying_each.py"
  ```
* **Train Pairwise / Group ResNet50 Classifiers:**
  ```bash
  python "(Resnet)train_each_Resnet50 (!).py"
  ```

### 3. Evaluation
* **Evaluate Baseline MotionBERT:**
  ```bash
  python "(Motionbert)classifying_each_evaluate.py"
  ```
* **Evaluate Hybrid System (MotionBERT + Pairwise ResNet50):** Outputs metrics (`.csv`) and confusion matrices (`.png`) to `results/`.
  ```bash
  python "(Resnet)result_boot_withResnet.py"
  ```

## Acknowledgements

This work builds upon the following open-source projects:
- [MotionBERT](https://github.com/Walter0807/MotionBERT)
- [Arbitrary-Hands-3D-Reconstruction (ACR)](https://github.com/ZhengdiYu/Arbitrary-Hands-3D-Reconstruction)
- [manopth](https://github.com/hassony2/manopth)
