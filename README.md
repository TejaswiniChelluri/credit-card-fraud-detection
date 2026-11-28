# Credit Card Fraud Detection Using Machine Learning

A machine learning-based credit card fraud detection system that uses XGBoost to classify transactions as fraudulent or legitimate. The project includes model comparison, threshold tuning, and a Flask web application for transaction prediction.

## Features

- Credit card transaction classification using XGBoost.
- Comparison of three machine learning models.
- Threshold tuning to improve fraud detection.
- CSV upload for predicting multiple transactions.
- Manual transaction prediction through the web interface.
- Fraud and legitimate transaction summaries.
- Downloadable prediction results.
- Input validation for missing columns, invalid values, and incorrect file formats.

## Tech Stack

- Python
- Flask
- XGBoost
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Pandas and NumPy
- Matplotlib
- HTML, CSS, JavaScript

## Project Structure

```text
credit-card-fraud-detection/
│
├── app.py
├── Credit_Card_Fraud_Detection_ML.ipynb
├── requirements.txt
├── test_app.py
├── test_sample.csv
│
├── model/
│   ├── xgboost_fraud_model.json
│   └── feature_info.pkl
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
├── outputs/
├── .gitignore
└── README.md
```

## Machine Learning Workflow

1. Load and explore the credit card transaction dataset.
2. Preprocess transaction features.
3. Handle class imbalance using SMOTE.
4. Train and compare three machine learning models.
5. Tune the XGBoost classification threshold.
6. Save the trained model and feature information.
7. Use the trained model in the Flask application.

## Dataset

The notebook uses a publicly available credit card fraud detection dataset.

The original dataset is not included in this repository because of its large file size. Download it separately and update the dataset path in the notebook before running it.

The model expects transaction features including `Time`, `V1` to `V28`, and `Amount`. The `Class` column is the target label in the training dataset.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/TejaswiniChelluri/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Flask application

```bash
python3 app.py
```

Open the local address displayed in the terminal in your browser.

## Testing

Run the application validation tests using:

```bash
python3 test_app.py
```

The tests cover:

- Valid CSV uploads.
- Missing required columns.
- Non-numeric values.
- Missing feature values.
- Infinite values.
- Empty CSV files.
- Invalid file formats.

Use `test_sample.csv` as a sample input for testing.

## Model Files

The repository includes:

- `xgboost_fraud_model.json` – trained XGBoost model.
- `feature_info.pkl` – feature information and prediction threshold required by the Flask application.

These files are required to run the application.

## Limitations

- Predictions depend on the features supplied in the uploaded transaction data.
- The original training dataset is not included in this repository.
- The project is intended for educational and demonstration purposes and is not a production banking fraud prevention system.

## Author

**Tejaswini Chelluri**

B.Tech – Computer Science and Engineering

