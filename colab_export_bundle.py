# =============================================================================
# RUN THIS IN COLAB to produce model_bundle.pkl for the website.
# It rebuilds your exact pipeline (same random_state=42 everywhere) so the
# bundle matches your notebook's results precisely, then packages everything
# the Streamlit app needs into a single file.
# =============================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SVMSMOTE
from xgboost import XGBClassifier

# ---- 1. Reload and preprocess exactly as before ----
df2 = pd.read_csv("teen_phone_addiction_dataset.csv")  # re-upload if needed

bins = [0, 4, 6, 8, 10]
labels = ["Absence", "Mild", "Moderate", "Severe"]
df2["target"] = pd.cut(df2["Addiction_Level"], bins=bins, labels=labels, include_lowest=True)
target_order = {"Absence": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
df2["target"] = df2["target"].map(target_order).astype(int)
df2 = df2.drop(columns=["ID", "Name", "Location", "Addiction_Level"])

grade_order = {"7th": 0, "8th": 1, "9th": 2, "10th": 3, "11th": 4, "12th": 5}
df2["School_Grade"] = df2["School_Grade"].map(grade_order)

categorical_cols = ["Gender", "Phone_Usage_Purpose"]
category_sizes = {}
label_encoders = {}  # <-- IMPORTANT: stored per-column this time, unlike before
for col in categorical_cols:
    le = LabelEncoder()
    df2[col] = le.fit_transform(df2[col])
    category_sizes[col] = df2[col].nunique()
    label_encoders[col] = le  # keep the fitted encoder so the app can reuse it exactly

X2 = df2.drop(columns=["target"])
y2 = df2["target"]
categ_cols = ["Gender", "Phone_Usage_Purpose"]
cont_cols = [c for c in X2.columns if c not in categ_cols]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)

scaler2 = StandardScaler()
X2_train[cont_cols] = scaler2.fit_transform(X2_train[cont_cols])
X2_test[cont_cols] = scaler2.transform(X2_test[cont_cols])

sm2 = SVMSMOTE(random_state=42)
X2_train_bal, y2_train_bal = sm2.fit_resample(X2_train, y2_train)
for col in categ_cols:
    X2_train_bal[col] = X2_train_bal[col].round().astype(int).clip(0, category_sizes[col] - 1)

# ---- 2. Retrain the final XGBoost model (your best, most consistent performer) ----
feature_order = categ_cols + cont_cols  # exact column order the model expects
X2_train_bal_full = X2_train_bal[feature_order]
X2_test_full = X2_test[feature_order]

xgb_final = XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    eval_metric="mlogloss", random_state=42,
)
xgb_final.fit(X2_train_bal_full, y2_train_bal)

from sklearn.metrics import accuracy_score
print("Sanity check accuracy:", accuracy_score(y2_test, xgb_final.predict(X2_test_full)))

# ---- 3. Package everything the website needs into one bundle ----
bundle = {
    "model": xgb_final,
    "scaler": scaler2,
    "label_encoders": label_encoders,
    "categ_cols": categ_cols,
    "cont_cols": cont_cols,
    "feature_order": feature_order,
    "category_sizes": category_sizes,
    "target_labels": ["Absence", "Mild", "Moderate", "Severe"],
    # a small sample of real (scaled) rows, used to draw the global SHAP plot fast
    "background_sample": X2_test_full.sample(n=100, random_state=42),
}

joblib.dump(bundle, "model_bundle.pkl")
print("Saved model_bundle.pkl -- download this file and put it in your project's model/ folder")

from google.colab import files
files.download("model_bundle.pkl")
