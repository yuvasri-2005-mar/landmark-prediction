# 🏛️ Landmark Recognition System

### AI-Based Asian Landmark Recognition Using Python, TensorFlow Hub and Streamlit

## 1. Project Overview

The **Landmark Recognition System** is an AI-based image classification application that identifies Asian landmarks from uploaded photographs.

The application uses Google's pretrained Asia Landmark Classification model hosted on TensorFlow Hub. Users can upload an image, preview it, and obtain the predicted landmark name along with the top five model predictions.

This project uses a pretrained model. It does not require training a new neural network or preparing a custom landmark dataset.

## 2. Project Objectives

- Identify Asian landmarks from uploaded images.
- Use a pretrained deep learning model for image classification.
- Process and resize images automatically.
- Display the predicted landmark name and class ID.
- Show the top five model predictions.
- Provide an interactive interface using Streamlit.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| TensorFlow 2.18 | Deep learning framework |
| TensorFlow Hub 0.16.1 | Loading the pretrained landmark model |
| TF-Keras 2.18 | Model compatibility |
| NumPy | Image array processing |
| Pillow | Image loading, resizing and conversion |
| Streamlit | Web application interface |
| Requests | Downloading the official label map |

## 4. Features

### Image Upload
- Upload JPG, JPEG, PNG and WEBP images.
- Preview the selected