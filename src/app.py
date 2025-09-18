# src/app.py
from flask import Flask, render_template, request, jsonify
import os, joblib, pandas as pd
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'nb_pipeline.pkl')
TRAIN_XLSX = os.path.join(PROJECT_ROOT, 'datasets', 'training', 'DataTrainingNaiveBayes.xlsx')

app = Flask(__name__)

# --- Load pipeline bundle ---
bundle = joblib.load(MODEL_PATH)
pipe = bundle["pipeline"]
FEATURES = bundle["feature_cols"]     # must be 10
TARGET = bundle["target_col"]

df_train = pd.read_excel(TRAIN_XLSX)

dropdown_data = {
    col: sorted(df_train[col].dropna().astype(str).unique().tolist())
    for col in FEATURES
}
dropdown_data["Has GPS"] = ["True", "False"]

def to_bool_token(x: str) -> bool:
    """Map incoming form string to actual boolean to match training."""
    s = (x or "").strip().lower()
    return s in ("true", "1", "yes", "y", "on")

def _normalize_has_gps_series(s: pd.Series) -> pd.Series:
    """Make sure training 'Has GPS' becomes real booleans for inference."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().map({
        "true": True, "1": True, "yes": True, "y": True, "on": True,
        "false": False, "0": False, "no": False, "n": False, "off": False
    })

try:
    X_all = df_train[FEATURES].copy()
    if "Has GPS" in X_all.columns:
        X_all["Has GPS"] = _normalize_has_gps_series(X_all["Has GPS"])
    y_all = df_train[TARGET]

    y_pred_all = pipe.predict(X_all)

    # Get class order from the classifier in the pipeline (last step)
    clf = pipe.steps[-1][1]
    classes = getattr(clf, "classes_", None)
    if classes is None:
        classes = pd.unique(y_all)
    labels = list(classes)

    cm_mat = confusion_matrix(y_all, y_pred_all, labels=labels)
    # Package metrics
    CONFUSION_MATRIX_FULL = {
        "labels": [str(l) for l in labels],
        "matrix": cm_mat.tolist()
    }
    CONFUSION_MATRIX_NAMED = None
    if len(labels) == 2:
        # Binary breakdown (TN, FP, FN, TP) using the chosen label order
        tn, fp, fn, tp = cm_mat.ravel()
        CONFUSION_MATRIX_NAMED = {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
except Exception as _e:
    CONFUSION_MATRIX_FULL = None
    CONFUSION_MATRIX_NAMED = None

@app.route("/")
def index():
    return render_template("index.html", dropdown_data=dropdown_data)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True) or {}

        # Build the row (ensure exact FEATURE order)
        row = {}
        for col in FEATURES:
            val = data.get(col, "")
            if isinstance(val, str):
                val = val.strip()

            if col == "Has GPS":
                val = to_bool_token(val)
            else:
                if str(val) not in dropdown_data[col]:
                    return jsonify({
                        "error": f"Invalid value for '{col}': {val}. "
                                 f"Allowed: {dropdown_data[col][:10]}{'...' if len(dropdown_data[col])>10 else ''}"
                    }), 400
            row[col] = val

        X = pd.DataFrame([row], columns=FEATURES)

        pred = pipe.predict(X)[0]
        try:
            proba = pipe.predict_proba(X)[0]
            classes = getattr(pipe.steps[-1][1], "classes_", None)
            if classes is not None:
                probs = {str(c): float(p) for c, p in zip(classes, proba)}
        except Exception:
            pass

        cm_payload = CONFUSION_MATRIX_NAMED if CONFUSION_MATRIX_NAMED is not None else CONFUSION_MATRIX_FULL

        return jsonify({
            "prediction": str(pred),
            "probabilities": probs,
            "confusion_matrix": cm_payload
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
