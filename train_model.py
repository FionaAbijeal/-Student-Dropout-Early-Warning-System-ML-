
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
import os

# Create directories if not exist
os.makedirs('models', exist_ok=True)
os.makedirs('output', exist_ok=True)

# 1. Load Data
try:
    df = pd.read_csv('data/xAPI-Edu-Data.csv')
    print("Dataset loaded successfully.")
    print(df.head())
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# 2. Preprocessing & Feature Engineering
df['Target'] = df['Class'].apply(lambda x: 1 if x == 'L' else 0)


features = df.drop(columns=['Class', 'Target'])

# Identify categorical and numerical columns
categorical_cols = features.select_dtypes(include=['object']).columns
numerical_cols = features.select_dtypes(include=['int64', 'float64']).columns

print(f"Categorical features: {list(categorical_cols)}")
print(f"Numerical features: {list(numerical_cols)}")

# 3. Pipeline Construction
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

# 4. Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')

pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                           ('classifier', model)])

# Split Data
X = features
y = df['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training model...")
pipeline.fit(X_train, y_train)

# 5. Evaluation
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("Model Evaluation:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

# 6. Save Artifacts
print("Saving artifacts...")
joblib.dump(pipeline, 'models/pipeline.joblib')

# 7. Generate Predictions for ALL students (for the deliverables)
all_predictions = pipeline.predict(X)
all_probs = pipeline.predict_proba(X)[:, 1]

output_df = df.copy()
output_df['risk_score'] = all_probs
output_df['predicted_dropout'] = all_predictions
output_df['risk_label'] = pd.cut(output_df['risk_score'], 
                                 bins=[-0.1, 0.3, 0.7, 1.1], 
                                 labels=['Low', 'Medium', 'High'])

# Save predictions
output_path = 'output/predictions.csv'
output_df.to_csv(output_path, index=False)
print(f"Predictions saved to {output_path}")

# Feature Importance (Simple)
importances = pipeline.named_steps['classifier'].feature_importances_
feature_names = (pipeline.named_steps['preprocessor']
                 .transformers_[1][1]
                 .get_feature_names_out(categorical_cols).tolist() + 
                 list(numerical_cols))

ohe_feature_names = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
all_feat_names = list(numerical_cols) + list(ohe_feature_names) 

feat_imp_df = pd.DataFrame({'feature': all_feat_names, 'importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='importance', ascending=False)
print("\nTop 10 Important Features:")
print(feat_imp_df.head(10))

# Save feature importance for App
feat_imp_df.to_csv('models/feature_importance.csv', index=False)
