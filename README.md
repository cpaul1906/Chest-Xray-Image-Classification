# Chest X-Ray Image Classification with CNN Transfer Learning

This project builds a deep learning pipeline for chest X-ray image classification using convolutional neural networks and transfer learning in Python. It demonstrates a practical computer vision workflow for medical image analysis, including preprocessing, model training, evaluation, and performance visualization.

## Overview

Medical image classification is a strong use case for deep learning because convolutional neural networks can learn visual patterns that are difficult to capture with manual feature engineering. In this project, I apply transfer learning to chest X-ray images to build a classifier that can distinguish between image categories based on learned visual features.

The notebook is designed to show an end-to-end workflow for applying modern deep learning techniques to an image classification problem.

## Project Goal

The goal of this project is to demonstrate how transfer learning can accelerate model development for image classification tasks, especially when working with specialized domains such as medical imaging.

## Tools and Technologies

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Jupyter Notebook

## What the Notebook Does

This project includes the following steps:

- Loads and organizes chest X-ray image data
- Applies preprocessing and image scaling
- Uses transfer learning with a pre-trained CNN backbone
- Trains a classification model on labeled X-ray images
- Evaluates model performance on validation and test data
- Visualizes learning progress and model results

## Model Summary

The notebook uses a convolutional neural network with transfer learning to improve classification performance while reducing training time. Rather than training a deep model entirely from scratch, it leverages pre-trained visual feature extraction and adapts it to the chest X-ray classification task.

### Core workflow includes:
- Image loading and preprocessing
- Transfer learning model setup
- Fine-tuning or classifier head training
- Loss and accuracy tracking
- Model evaluation and visualization

## Evaluation

The model is evaluated using standard classification metrics and visual performance checks. The notebook focuses on whether the model can learn useful visual distinctions from chest X-ray data and how performance changes over training.

## Business and Real-World Relevance

Although this is a portfolio project, it reflects a real applied AI workflow relevant to:

- Medical imaging support tools
- Computer vision model development
- Transfer learning for specialized datasets
- Applied deep learning in healthcare-related contexts

This project also demonstrates practical skills in preparing image data, training neural networks, and interpreting model behavior.

## Next Steps

Potential future improvements include:

- Adding precision, recall, and F1-score reporting
- Expanding explainability with Grad-CAM or saliency maps
- Comparing multiple pre-trained architectures
- Improving class balance and data augmentation
- Testing deployment in a lightweight inference app

## File

- `chest_xray_classification_cnn_transfer_learning_portfolio.ipynb` — notebook containing preprocessing, transfer learning model training, evaluation, and visualizations

## Note

This project was originally developed as graduate coursework and is being shared as part of my technical portfolio to demonstrate applied deep learning, transfer learning, and computer vision workflow development.

## Author

Christopher Paul
