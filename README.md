# AgriVision AI — Browser Crop Lab

**A Computer Vision Project for Preliminary Crop Disease Identification**

AgriVision AI is a browser-based crop health analysis project that explores how computer vision can assist in identifying plant diseases through leaf images.

The application uses a pretrained 38-class crop disease classification model and ONNX Runtime Web to perform inference directly in the browser. Users can upload a leaf image and receive a predicted classification without requiring a Python backend or paid API.

## Overview

Plant diseases can affect crop quality and agricultural productivity. Early identification is an important part of crop health monitoring.

AgriVision AI explores a simple approach: using an existing machine learning model to analyse visual patterns in leaf images and provide a preliminary classification.

The project focuses on making this process accessible through a lightweight web interface.

## Key Features

- **Image Upload:** Supports JPG, PNG and WEBP images.
- **Computer Vision:** Uses a pretrained 38-class plant disease classifier.
- **Browser-Based Inference:** Runs the model using ONNX Runtime Web.
- **No Backend Required:** Image inference takes place in the browser.
- **Prediction Interface:** Displays the model's classification output.
- **Lightweight Architecture:** Built using standard web technologies.

## Technology Stack

| Technology | Purpose |
|---|---|
| HTML5 | Application structure |
| CSS3 | Interface and styling |
| JavaScript | Application logic |
| ONNX Runtime Web | Model inference |
| Pretrained ML Model | Leaf classification |

## Project Structure

```text
Agri-Vision/
│
├── index.html
├── style.css
├── app.js
└── README.md
```

## Model and Research Limitations

AgriVision AI uses a pretrained classifier trained on controlled PlantVillage-style leaf images.

Its predictions should be interpreted with caution:

- Performance on real-world farm photographs may differ from controlled datasets.
- Lighting, image quality, backgrounds and leaf conditions can influence predictions.
- The model does not replace professional agricultural diagnosis.
- Predictions are intended for research and educational demonstration, not as definitive treatment recommendations.

## Live Demo

**AgriVision AI:**  
https://mokshdhiman96-creator.github.io/Agri-Vision/

## Project Purpose

This project was developed to explore the practical application of computer vision in agriculture, particularly the use of pretrained models and browser-based machine learning.

The objective is to understand how machine learning systems can be integrated into accessible tools for agricultural research and experimentation.

---

**AgriVision AI — Browser Crop Lab**  
*Computer Vision · Agriculture · Machine Learning*

Developed by Moksh Dhiman.
