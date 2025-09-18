# src/test_model.py
import os
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "nb_pipeline.pkl")

# Load the model from the pickle file
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["feature_cols"], bundle["target_col"]

# Load the test data
def load_testing_data():
    path = os.path.join(PROJECT_ROOT, "datasets", "testing", "DataTestingNaiveBayes.xlsx")
    return pd.read_excel(path)

def preprocess_data(df, feature_cols):
    # Preprocess similar to the training process
    if df["Has GPS"].dtype == object:
        df["Has GPS"] = df["Has GPS"].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )
    return df[feature_cols]

def main():
    # Load model and test data
    pipe, feature_cols, target_col = load_model()
    df_test = load_testing_data()

    # Preprocess test data
    X_test = preprocess_data(df_test, feature_cols)
    y_test = df_test[target_col]

    # Predict with the model
    y_pred = pipe.predict(X_test)

    # Print evaluation results
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred, zero_division=0))

if __name__ == "__main__":
    main()
