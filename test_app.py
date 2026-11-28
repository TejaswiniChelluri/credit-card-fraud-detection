import io
import pandas as pd
import numpy as np

from app import app, FEATURES

client = app.test_client()

# Create a valid transaction using the model's expected features
valid_row = {feature: 0.0 for feature in FEATURES}
valid_row["Amount"] = 25.50
valid_csv = pd.DataFrame([valid_row]).to_csv(index=False)

def upload_csv(content, filename="test.csv"):
    return client.post(
        "/",
        data={
            "file": (
                io.BytesIO(content.encode()),
                filename
            )
        },
        content_type="multipart/form-data"
    )

def check(name, response, expected_text=None):
    passed = response.status_code == 200

    if expected_text:
        passed = passed and expected_text in response.get_data(as_text=True)

    print(
        f"{'PASS' if passed else 'FAIL'}: {name} "
        f"(HTTP {response.status_code})"
    )

    if not passed:
        print("Response:", response.get_data(as_text=True)[:500])

print("\nCSV VALIDATION TESTS")
print("=" * 45)

# 1. Valid CSV
response = upload_csv(valid_csv)
check("Valid CSV is processed", response, "LEGITIMATE")

# 2. Missing required feature
missing_df = pd.DataFrame([{"Amount": 25.50}])
response = upload_csv(missing_df.to_csv(index=False))
check("Missing feature is rejected", response, "Missing required columns")

# 3. Non-numeric feature
bad_row = valid_row.copy()
bad_row["V1"] = "not-a-number"
response = upload_csv(pd.DataFrame([bad_row]).to_csv(index=False))
check("Non-numeric value is rejected", response, "non-numeric")

# 4. Missing feature value
null_row = valid_row.copy()
null_row["V1"] = np.nan
response = upload_csv(pd.DataFrame([null_row]).to_csv(index=False))
check("Missing feature value is rejected", response, "missing")

# 5. Infinite feature value
infinite_row = valid_row.copy()
infinite_row["V1"] = np.inf
response = upload_csv(pd.DataFrame([infinite_row]).to_csv(index=False))
check("Infinite feature value is rejected", response, "infinite")

# 6. Empty CSV
response = upload_csv("")
check("Empty CSV is rejected", response, "empty")

# 7. Wrong file extension
response = upload_csv(valid_csv, filename="test.txt")
check("Non-CSV file is rejected", response, "Invalid file format")

print("\nTests completed.")
