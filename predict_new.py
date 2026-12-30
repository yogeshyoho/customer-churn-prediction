
import os
import joblib
import pandas as pd
import numpy as np

# --------------------------------
# 1. Feature Engineering Function
# --------------------------------

def add_features(data):
    data = data.copy()

    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Medium", "Long", "Very Long"]
    ).astype("object")

    data["spend_per_month"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["total_services"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["is_month_to_month"] = (
        data["Contract"] == "Month-to-month"
    ).astype(int)

    data["has_online_security"] = (
        data["OnlineSecurity"] == "Yes"
    ).astype(int)

    return data


# --------------------------------
# 2. Set File Paths
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "results", "final_customer_churn_model.pkl"
)

INPUT_PATH = os.path.join(
    BASE_DIR, "new_data", "new_customers.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "predictions.csv"
)

THRESHOLD = 0.48


# --------------------------------
# 3. Load Model
# --------------------------------

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# --------------------------------
# 4. Read New Customer Data
# --------------------------------

print("\nReading new customer data...")

new_data = pd.read_csv(INPUT_PATH)

print("Number of customers:", len(new_data))


# --------------------------------
# 5. Make Predictions
# --------------------------------

print("\nPredicting customer churn...")

probabilities = model.predict_proba(new_data)[:, 1]

predictions = (probabilities >= THRESHOLD).astype(int)


# --------------------------------
# 6. Prepare Results
# --------------------------------

results = new_data.copy()

results["Churn_Probability"] = probabilities.round(4)

results["Predicted_Churn"] = predictions

results["Churn_Status"] = results["Predicted_Churn"].map({
    0: "No Churn",
    1: "Churn"
})


# --------------------------------
# 7. Save Predictions
# --------------------------------

results.to_csv(OUTPUT_PATH, index=False)

print("\nPREDICTION RESULTS")
print("------------------")

print(
    results[
        ["Churn_Probability", "Predicted_Churn", "Churn_Status"]
    ]
)

print("\nPredictions saved successfully!")
print("Output file:", OUTPUT_PATH)
