
import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(page_title="Student Dropout Early Warning System", layout="wide")

# Title and Header
st.title("Student Dropout Early Warning System")
st.markdown("""
This system predicts students at risk of dropping out based on academic activity and demographics.
**Advisors**: Use this tool to identify high-risk students early and intervene.
""")

# Sidebar
st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload Student CSV", type=["csv"])

# Load Model
@st.cache_resource
def load_model():
    try:
        # Try finding model in local structure
        if os.path.exists('models/pipeline.joblib'):
            return joblib.load('models/pipeline.joblib')
        elif os.path.exists('../models/pipeline.joblib'):
            return joblib.load('../models/pipeline.joblib')
        else:
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

pipeline = load_model()

# Helper to generate risk labels
def get_risk_label(prob):
    if prob < 0.3: return 'Low'
    if prob < 0.7: return 'Medium'
    return 'High'

def get_risk_color(label):
    if label == 'High': return 'red'
    if label == 'Medium': return 'orange'
    return 'green'

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        
        # Check if validation run
        if pipeline:
            # Predict
            # Ensure columns match model expectation
            # We assume the uploaded CSV has same format as xAPI-Edu-Data
            # For demo, we might need to handle 'Class' column if present or not.
            # The model expects specific features.
            
            # Auto-handle missing columns if possible or just try predict
            try:
                # We need to drop 'Class' if it exists, as it is target
                X = df.drop(columns=['Class']) if 'Class' in df.columns else df
                # Also drop 'Target' if present
                X = X.drop(columns=['Target'], errors='ignore')
                
                probs = pipeline.predict_proba(X)[:, 1]
                
                df_out = df.copy()
                df_out['Risk Score'] = probs
                df_out['Risk Label'] = df_out['Risk Score'].apply(get_risk_label)
                
                # Metrics
                total_students = len(df_out)
                high_risk_count = len(df_out[df_out['Risk Label'] == 'High'])
                avg_risk = df_out['Risk Score'].mean()
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Students", total_students)
                c2.metric("High Risk Students", high_risk_count, delta_color="inverse")
                c3.metric("Average Risk Score", f"{avg_risk:.2%}")
                
                st.divider()
                
                # Top High Risk Students
                st.subheader("⚠️ Top High-Risk Students (Action Required)")
                high_risk_df = df_out[df_out['Risk Label'] == 'High'].sort_values(by='Risk Score', ascending=False)
                st.dataframe(high_risk_df[['Risk Label', 'Risk Score'] + [c for c in df_out.columns if c not in ['Risk Label', 'Risk Score', 'Class', 'Target']]].head(20).style.applymap(lambda x: f"color: {get_risk_color(x)}", subset=['Risk Label']))
                
                st.divider()
                
                # Student Detail View
                st.subheader(" Student Failure Analysis")
                selected_student_idx = st.selectbox("Select Student Index", df_out.index)
                
                student_data = df_out.loc[selected_student_idx]
                
                c_left, c_right = st.columns(2)
                
                with c_left:
                    st.info(f"**Risk Label**: {student_data['Risk Label']}")
                    st.progress(float(student_data['Risk Score']))
                    st.write(f"**Probability of Dropout**: {student_data['Risk Score']:.2%}")
                    
                with c_right:
                    st.write("**Key Student Attributes:**")
                    # Show some key attributes
                    attributes = ['raisedhands', 'VisITedResources', 'StudentAbsenceDays', 'ParentSchoolSatisfaction']
                    for attr in attributes:
                        if attr in student_data:
                            st.write(f"- **{attr}**: {student_data[attr]}")
                            
                # Feature Importance (Global) - loading from CSV
                if os.path.exists('models/feature_importance.csv'):
                    st.subheader("Global Risk Factors (Model Insights)")
                    feat_imp = pd.read_csv('models/feature_importance.csv')
                    st.bar_chart(feat_imp.set_index('feature').head(10))
                    
            except Exception as e:
                st.error(f"Prediction failed. Ensure CSV format matches model requirements. Error: {e}")
        else:
            st.warning("Model not loaded. Please train the model first.")
            st.write(df.head())
            
    except Exception as e:
        st.error(f"Error reading file: {e}")

else:
    st.info("Please upload a CSV file to get predictions.")
    
    # Check if we have default data to show demo
    if os.path.exists('output/predictions.csv'):
        st.subheader("Demo Data (Pre-calculated)")
        demo_df = pd.read_csv('output/predictions.csv')
        st.dataframe(demo_df.head())
