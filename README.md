# Securing Staple Crop Yields: Determining the Optimal Classifier for Corn Leaf Disease Diagnosis

Capstone Project 2, BSc (Hons) Computer Science, Sunway University
Maxine Katharyina Pinto (22043269)
Supervisor: Dr. Anwar P.P Abdul Majeed

## Overview
This project compares five classifiers (Dense, KNN, SVM, Random Forest and KAN) on fused features from two frozen backbones, EfficientNetV2-B0 (CNN) and Swin-Tiny (ViT). The fused 2,048-dimensional features are also compared against CNN-only and ViT-only baselines.

## Results (test set)
| Model | Accuracy | Inference time (ms/image) |
|---|---|---|
| SVM | 99.62% | 4.7766 |
| Dense | 99.41% | 0.0144 |
| KAN | 99.41% | 0.0429 |
| KNN | 99.30% | 0.8021 |
| ViT-only | 99.03% | 0.0238 |
| CNN-only | 98.98% | 0.0133 |
| Random Forest | 97.37% | 0.0630 |

Inference times cover the classifier stage only. Dense, KAN and the baselines were timed on a GPU, while SVM, KNN and Random Forest were timed on a CPU.

## Dataset
Corn Leaf Disease dataset (Mendeley Data): https://doi.org/10.17632/hmkd6nbngr.1

As a backup, the notebooks and dataset can also be accessed via [OneDrive]([https://imailsunwayedu-my.sharepoint.com/:f:/r/personal/22043269_imail_sunway_edu_my/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F22043269%5Fimail%5Fsunway%5Fedu%5Fmy%2FDocuments%2FCP2%5F22043269%5FSourceCode&share=cgrH4FT2%2D73vQ64drXvyl5xuEgUDhXWtBqy7Kp5qYbEQ%2DI4BZg](https://imailsunwayedu-my.sharepoint.com/:f:/r/personal/22043269_imail_sunway_edu_my/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F22043269%5Fimail%5Fsunway%5Fedu%5Fmy%2FDocuments%2FCP2%5F22043269%5FSourceCode&share=cgrH4FT2%2D73vQ64drXvyl5xuEgUDhXWtBqy7Kp5qYbEQ%2DI4BZg)).

Five classes: Common Rust, Corn Leaf Blight, Gray Leaf Spot, Healthy and Insects Damage (12,395 images).

Download the dataset and extract it into the project folder before running the notebooks.

## How to run
Run the notebooks in order:
1. `01_data_split.ipynb` splits the images into train, validation and test sets (70:15:15)
2. `02_feature_extraction.ipynb` extracts and saves the fused CNN-ViT features (GPU recommended)
3. `03_classifier_dense.ipynb`
4. `04_classifier_KNN.ipynb`
5. `05_classifier_SVM.ipynb`
6. `06_classifier_Forest.ipynb`
7. `07_classifier_KAN.ipynb`
8. `08_CNN-ViT_baseline.ipynb`
9. `09_evaluation_comparison.ipynb` compares all results

Notebooks 03 to 09 use the saved features from 02, so the backbones only need to run once.

## Requirements
Python 3, PyTorch, timm, scikit-learn, NumPy, Matplotlib and seaborn.

## Acknowledgement
The KAN layer in `07_classifier_KAN.ipynb` is adapted from efficient-kan: https://github.com/Blealtan/efficient-kan
