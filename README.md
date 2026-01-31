# Student Dropout Early Warning System

## Overview
This machine learning system predicts student dropout risk based on academic activity and demographic data. It provides an early warning mechanism for advisors to intervene with high-risk students.

## Contents
- `data/`: Contains the dataset `xAPI-Edu-Data.csv`.
- `notebooks/`: Scripts/Notebooks for training.
- `models/`: Trained model pipeline and feature importance.
- `app/`: Streamlit web application.
- `output/`: Generated predictions.

## Setup
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn joblib streamlit matplotlib
   ```

## Usage

### 1. Train Model
Run the training script to clean data, train the model, and generate artifacts:
```bash
python train_model.py
```
This will save:
- `models/pipeline.joblib`: The trained ML pipeline.
- `output/predictions.csv`: Predictions for the entire dataset.

### 2. Run Warning System App
Launch the Streamlit dashboard:
```bash
streamlit run app/app.py
```
You can upload a student CSV (or use `data/xAPI-Edu-Data.csv`) to see risk scores.

## Methodology
- **Target**: Students with "Low" (L) grades are classified as High Risk (Dropout potential).
- **Features**: Demographics (Gender, Nationality), Academic Engagement (Raised Hands, Visited Resources), Behavioral (Absence Days).
- **Model**: Random Forest Classifier.
- **Evaluation**: The model provides a Risk Score (0-1). Scores > 0.7 are flagged as High Risk.

## Project Structure
.
├── app
│   └── app.py
├── data
│   └── xAPI-Edu-Data.csv
├── models
│   ├── feature_importance.csv
│   └── pipeline.joblib
├── notebooks
├── output
│   └── predictions.csv
├── task_list.md
└── train_model.py
