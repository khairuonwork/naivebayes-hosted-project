# src/train_pipeline.py
import os
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def load_training_data():
    path = os.path.join(PROJECT_ROOT, "datasets", "training", "DataTrainingNaiveBayes.xlsx")
    return pd.read_excel(path)

def build_pipeline(feature_cols):
    cat_preprocess = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[("cat", cat_preprocess, feature_cols)],
        remainder="drop"
    )

    pipe = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", CategoricalNB())
    ])
    return pipe

def main():
    df = load_training_data()

    feature_cols = [
        "Vehicle Condition", "Vehicle Type", "Vehicle Color", "Owner Type",
        "Registration Location", "Has GPS", "Insurance Status", 
        "Parking Location", "Last Seen", "Vehicle Age (New/Old)"
    ]
    target_col = "Target"

    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in training data: {missing}")

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    if X["Has GPS"].dtype == object:
        X["Has GPS"] = X["Has GPS"].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )

    pipe = build_pipeline(feature_cols)
    pipe.fit(X, y)  # Fit on the entire dataset

    y_pred = pipe.predict(X)  # Predict on the same dataset (not a typical approach for final evaluation)
    print("Accuracy:", accuracy_score(y, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y, y_pred))
    print("Classification report:\n", classification_report(y, y_pred, zero_division=0))

    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, "models", "nb_pipeline.pkl")
    joblib.dump({"pipeline": pipe, "feature_cols": feature_cols, "target_col": target_col}, out_path)
    print(f"Saved pipeline to {out_path}")

if __name__ == "__main__":
    main()
