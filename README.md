# Body Measurement and Weight Prediction from Mask Images

This project develops a machine learning model to predict various body measurements and weight from mask images of individuals. It leverages geometric feature extraction from both front and left-view mask images, combined with standard physical attributes (height, gender, BMI), to train robust XGBoost regression models.
https://colab.research.google.com/drive/1bOGoPR8gWN4CEUp82DcOmK88dTQJOUJF?usp=sharing

## Table of Contents
* [Project Overview](#project-overview)
* [Features](#features)
* [Technologies Used](#technologies-used)
* [Data Structure](#data-structure)
* [Model Details](#model-details)
* [Results](#results)
* [Setup and Usage](#setup-and-usage)

## Project Overview
The goal of this project is to accurately estimate body measurements (e.g., ankle, bicep, chest, waist, hip) and weight using image-derived features and basic demographic information. This has potential applications in fitness tracking, health monitoring, and virtual try-on scenarios.

## Features
* **Image Feature Extraction:** Automatically extracts geometric features (area, perimeter, bounding box dimensions, aspect ratio, ellipse fit parameters, Hu moments) from binary mask images (front and left views) using OpenCV.
* **Data Integration:** Combines image features with subject metadata (height, weight, gender) and anthropometric measurements.
* **BMI Calculation:** Dynamically calculates Body Mass Index (BMI) as an additional predictive feature.
* **XGBoost Regression:** Utilizes XGBoost, a powerful gradient boosting framework, to train individual regression models for each target body measurement and weight.
* **Hyperparameter Tuning:** Employs `GridSearchCV` and cross-validation to optimize model hyperparameters for improved performance.
* **Prediction Pipeline:** Provides a function to predict all body measurements and weight for new individuals given their mask images, height, weight, and gender.
* **Performance Evaluation:** Calculates and reports the Mean Absolute Error (MAE) for each predicted target to ensure accuracy.

## Technologies Used
* **Python 3.x**
* **Pandas:** Data manipulation and analysis.
* **NumPy:** Numerical operations.
* **OpenCV (cv2):** Image processing and feature extraction.
* **Scikit-learn:** Data preprocessing, model evaluation, and cross-validation.
* **XGBoost:** Gradient boosting regression models.

## Data Structure
The project requires a specific directory structure for training and testing. The dataset includes metadata, measurements, and binary mask images.

* `hwg_metadata.csv`: Subject IDs, height, weight, and gender.
* `measurements.csv`: Body measurements (ankle, bicep, chest, etc.).
* `subject_to_photo_map.csv`: Maps subject IDs to photo IDs.
* `mask/` & `mask_left/`: Directories containing binary mask images (`.png`).

## Model Details
Individual XGBoost Regressor models are trained for each target measurement. A `StandardScaler` is applied within a Pipeline to normalize features before feeding them to the regressor.

Hyperparameters are tuned using `GridSearchCV` with 3-fold cross-validation to minimize Mean Absolute Error (MAE).

**Example Hyperparameter Configuration:**
```python
{
    'regressor__colsample_bytree': 0.8,
    'regressor__learning_rate': [0.1, 0.2],
    'regressor__max_depth': 5,
    'regressor__n_estimators': [100, 200],
    'regressor__reg_alpha': 0.01,
    'regressor__reg_lambda': 1.0,
    'regressor__subsample': 0.9
}
```

## Results
The models were evaluated on a separate test set (TestA). The table below details the Mean Absolute Error (MAE) observed for each target.

| Target Measurement | Mean Absolute Error (MAE) |
| :--- | :--- |
| **Ankle** | 0.58 cm |
| **Arm Length** | 0.74 cm |
| **Bicep** | 1.05 cm |
| **Calf** | 0.97 cm |
| **Chest** | 1.96 cm |
| **Forearm** | 0.73 cm |
| **Height** | 0.89 cm |
| **Hip** | 1.94 cm |
| **Leg Length** | 1.13 cm |
| **Shoulder Breadth** | 0.77 cm |
| **Shoulder to Crotch** | 1.10 cm |
| **Thigh** | 1.37 cm |
| **Waist** | 2.50 cm |
| **Wrist** | 0.46 cm |
| **Weight** | 0.70 kg |

> **Overall Average Measurement Error:** 1.07 cm

## Setup and Usage

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### 2. Install Dependencies
```bash
pip install pandas numpy opencv-python scikit-learn xgboost
```

### 3. Data Preparation
Ensure your data is placed in the `./data` folder structure as shown in the [Data Structure](#data-structure) section.

### 4. Running the Notebook
Open the Jupyter Notebook (`your_project_notebook.ipynb`) to execute the workflow. The notebook handles:
1.  Loading and merging metadata.
2.  Extracting geometric features from mask images.
3.  Training XGBoost models.
4.  Evaluating performance.

### 5. Prediction on New Data
To predict measurements for a new individual, use the `predict_from_new_data` function provided in the notebook. You will need:
* Path to the front mask image.
* Path to the left mask image.
* Height, Weight, and Gender of the subject.
