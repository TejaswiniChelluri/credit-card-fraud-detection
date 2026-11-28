import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from flask import Flask, render_template, request, send_file


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "xgboost_fraud_model.json",
)

INFO_PATH = os.path.join(
    MODEL_DIR,
    "feature_info.pkl",
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "fraud_detection_results.csv",
)

# Maximum uploaded request size: 256 MiB.
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024


# =========================================================
# LOAD THE TRAINED XGBOOST MODEL
# =========================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not os.path.exists(INFO_PATH):
    raise FileNotFoundError(
        f"Feature information file not found: {INFO_PATH}"
    )

model = xgb.Booster()
model.load_model(MODEL_PATH)

model_info = joblib.load(INFO_PATH)

FEATURES = model_info["features"]
THRESHOLD = float(model_info.get("threshold", 0.5))

print("Model loaded successfully!")
print("Number of features:", len(FEATURES))
print("Threshold:", THRESHOLD)


# =========================================================
# HOME PAGE AND FRAUD PREDICTION
# =========================================================

@app.route("/", methods=["GET", "POST"])
def home():
    error = None
    stats = None
    records = []
    display_columns = []

    if request.method == "POST":

        uploaded_file = request.files.get("file")

        # -------------------------------------------------
        # CHECK THE UPLOADED FILE
        # -------------------------------------------------

        if uploaded_file is None or uploaded_file.filename == "":
            error = "Please select a CSV file."

        elif not uploaded_file.filename.lower().endswith(".csv"):
            error = "Invalid file format. Please upload a CSV file."

        else:
            try:
                # ---------------------------------------------
                # READ THE CSV FILE
                # ---------------------------------------------

                df = pd.read_csv(uploaded_file)

                if df.empty:
                    raise ValueError(
                        "The uploaded CSV file is empty."
                    )

                # Remove accidental spaces around column names.
                df.columns = [
                    column.strip()
                    if isinstance(column, str)
                    else column
                    for column in df.columns
                ]

                # Reject duplicate column names.
                if df.columns.duplicated().any():
                    raise ValueError(
                        "The CSV contains duplicate column names."
                    )

                # ---------------------------------------------
                # VALIDATE REQUIRED MODEL FEATURES
                # ---------------------------------------------

                missing_columns = [
                    column
                    for column in FEATURES
                    if column not in df.columns
                ]

                if missing_columns:
                    raise ValueError(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                # ---------------------------------------------
                # VALIDATE NUMERIC VALUES
                # ---------------------------------------------

                X = df[FEATURES].copy()

                for column in FEATURES:
                    X[column] = pd.to_numeric(
                        X[column],
                        errors="coerce",
                    )

                if X.isnull().any().any():
                    raise ValueError(
                        "Feature columns contain missing or "
                        "non-numeric values. Please clean your CSV."
                    )

                if not np.isfinite(
                    X.to_numpy(dtype=float)
                ).all():
                    raise ValueError(
                        "Feature columns contain infinite values."
                    )

                # ---------------------------------------------
                # GENERATE FRAUD PREDICTIONS
                # ---------------------------------------------

                data = xgb.DMatrix(
                    X,
                    feature_names=FEATURES,
                )

                probabilities = model.predict(data)

                predictions = (
                    probabilities >= THRESHOLD
                ).astype(int)

                # ---------------------------------------------
                # ADD PREDICTIONS TO THE ORIGINAL DATA
                # ---------------------------------------------

                results = df.copy()

                results["Fraud_Probability"] = probabilities

                results["Prediction"] = np.where(
                    predictions == 1,
                    "FRAUDULENT",
                    "LEGITIMATE",
                )

                # ---------------------------------------------
                # CALCULATE DASHBOARD STATISTICS
                # ---------------------------------------------

                total = len(results)

                fraud_count = int(
                    np.sum(predictions == 1)
                )

                legitimate_count = int(
                    np.sum(predictions == 0)
                )

                fraud_percentage = (
                    fraud_count / total
                ) * 100

                stats = {
                    "total": total,
                    "fraud": fraud_count,
                    "legitimate": legitimate_count,
                    "fraud_percentage": round(
                        fraud_percentage,
                        2,
                    ),
                }

                # ---------------------------------------------
                # SAVE ALL PREDICTION RESULTS
                # ---------------------------------------------

                results.to_csv(
                    OUTPUT_PATH,
                    index=False,
                )

                # ---------------------------------------------
                # PREPARE THE WEBPAGE TABLE
                # ---------------------------------------------

                preferred_columns = [
                    "Time",
                    "Amount",
                    "Class",
                    "Fraud_Probability",
                    "Prediction",
                ]

                display_columns = [
                    column
                    for column in preferred_columns
                    if column in results.columns
                ]

                # Display at most 100 transactions on the page.
                preview = results[
                    display_columns
                ].head(100).copy()

                # Round probabilities for easier reading.
                if "Fraud_Probability" in preview.columns:
                    preview["Fraud_Probability"] = (
                        preview["Fraud_Probability"].round(4)
                    )

                records = preview.to_dict(
                    orient="records"
                )

            # ---------------------------------------------
            # HANDLE EMPTY CSV FILES
            # ---------------------------------------------

            except pd.errors.EmptyDataError:
                error = (
                    "The uploaded CSV file is empty "
                    "or contains no column headers."
                )

            # ---------------------------------------------
            # HANDLE VALIDATION ERRORS
            # ---------------------------------------------

            except ValueError as e:
                error = str(e)

            # ---------------------------------------------
            # HANDLE UNEXPECTED ERRORS
            # ---------------------------------------------

            except Exception:
                app.logger.exception(
                    "CSV processing failed."
                )

                error = (
                    "Unable to process this file. "
                    "Please check that it is a valid CSV "
                    "with the required transaction features."
                )

    # -----------------------------------------------------
    # RENDER THE HTML TEMPLATE
    # -----------------------------------------------------

    return render_template(
    "index.html",
    error=error,
    stats=stats,
    records=records,
    display_columns=display_columns,
    features=FEATURES,
    threshold=THRESHOLD,
    manual_error=None,
    manual_result=None,
)

# =========================================================
# MANUAL TRANSACTION PREDICTION
# =========================================================

@app.route("/predict_manual", methods=["POST"])
def predict_manual():
    manual_error = None
    manual_result = None

    try:
        # Read and validate all 30 model features.
        values = {}

        for feature in FEATURES:
            raw_value = request.form.get(feature, "").strip()

            if not raw_value:
                raise ValueError(
                    f"Please enter a value for {feature}."
                )

            try:
                value = float(raw_value)
            except ValueError:
                raise ValueError(
                    f"{feature} must be a valid number."
                )

            if not np.isfinite(value):
                raise ValueError(
                    f"{feature} must be a finite number."
                )

            values[feature] = value

        # Arrange features in exactly the model's expected order.
        transaction = pd.DataFrame(
            [[values[feature] for feature in FEATURES]],
            columns=FEATURES,
        )

        # Generate the prediction.
        data = xgb.DMatrix(
            transaction,
            feature_names=FEATURES,
        )

        probability = float(model.predict(data)[0])
        is_fraud = probability >= THRESHOLD

        manual_result = {
            "prediction": (
                "FRAUDULENT" if is_fraud else "LEGITIMATE"
            ),
            "probability": probability * 100,
            "amount": values.get("Amount"),
            "threshold": THRESHOLD,
        }

    except ValueError as e:
        manual_error = str(e)

    except Exception:
        app.logger.exception("Manual prediction failed.")
        manual_error = (
            "Unable to generate the prediction. "
            "Please check the entered values and try again."
        )

    return render_template(
    "index.html",
    error=None,
    stats=None,
    records=[],
    display_columns=[],
    features=FEATURES,
    threshold=THRESHOLD,
    manual_error=manual_error,
    manual_result=manual_result,
)
# =========================================================
# DOWNLOAD PREDICTION RESULTS
# =========================================================

@app.route("/download")
def download():
    if not os.path.exists(OUTPUT_PATH):
        return (
            "Please upload a CSV and generate predictions first.",
            404,
        )

    return send_file(
        OUTPUT_PATH,
        as_attachment=True,
        download_name="fraud_detection_results.csv",
        mimetype="text/csv",
    )


# =========================================================
# HANDLE FILES THAT ARE TOO LARGE
# =========================================================

@app.errorhandler(413)
def file_too_large(error):
    return (
        "The uploaded file is too large. "
        "The maximum request size is 256 MiB.",
        413,
    )


# =========================================================
# RUN THE APPLICATION
# =========================================================

if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False,
        host="127.0.0.1",
        port=5000,
    )
