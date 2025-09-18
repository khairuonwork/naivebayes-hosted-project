# src/model_utils.py
import joblib
import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "nb_pipeline.pkl")

def load_model():
    # Load the saved model from the pickle file
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["feature_cols"], bundle["target_col"]

def predict(input_data):
    # Load the trained model and get the pipeline
    pipe, feature_cols, target_col = load_model()

    # Convert the input data to a DataFrame
    input_df = pd.DataFrame([input_data])[feature_cols]

    # Predict using the loaded pipeline
    prediction = pipe.predict(input_df)[0]

    return prediction
