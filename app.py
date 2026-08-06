"""
Nomophobia Tendency Detection Dashboard
-----------------------------------------
Live prediction + model comparison + SHAP explainability, backed by the
XGBoost model from the accompanying research project.

Run locally:   streamlit run app.py
Deploy free:   push this repo to GitHub, then deploy on
               https://share.streamlit.io (Streamlit Community Cloud)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Nomophobia Tendency Detector",
    page_icon="\U0001F4F1",
    layout="wide",
)

MODEL_PATH = "model/model_bundle.pkl"
RESULTS_PATH = "assets/final_results.csv"

# -----------------------------------------------------------------------
# Load model bundle (cached so it only loads once per session)
# -----------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_results():
    if os.path.exists(RESULTS_PATH):
        return pd.read_csv(RESULTS_PATH)
    return None


bundle = load_bundle()
results_df = load_results()

SEVERITY_COLORS = {
    "Absence": "#2E7D32",
    "Mild": "#F2A65A",
    "Moderate": "#E07A3F",
    "Severe": "#C0392B",
}

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
st.sidebar.title("\U0001F4F1 Nomophobia Detector")
st.sidebar.markdown(
    "Early detection of nomophobia tendencies from smartphone usage "
    "behavior, using a statistically validated, explainable ML pipeline."
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Project:** Early Detection of Nomophobia Tendencies from Smartphone "
    "Usage Patterns — A Comparative Evaluation of ML and DL Models"
)
st.sidebar.markdown("[View source on GitHub](https://github.com/valarmathi4/nomophobia_tendency_predictor)")

if bundle is None:
    st.sidebar.warning(
        "\u26a0\ufe0f model/model_bundle.pkl not found. The Predict and "
        "Feature Importance tabs need it — see README.md for how to export it "
        "from Colab. Model Comparison still works without it."
    )

tab1, tab2, tab3, tab4 = st.tabs(
    ["\U0001F52E Predict", "\U0001F4CA Model Comparison", "\U0001F9E0 Feature Importance", "\u2139\ufe0f About"]
)

# =========================================================================
# TAB 1: PREDICT
# =========================================================================
with tab1:
    st.header("Check Nomophobia Tendency")
    st.caption(
        "Enter smartphone usage and behavioral details below. This uses the "
        "same XGBoost model validated in the research project (5-fold CV, "
        "significance tested)."
    )

    if bundle is None:
        st.error("Model bundle not found — this tab needs model/model_bundle.pkl. See README.md.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics")
            age = st.slider("Age", 13, 19, 16)
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            grade = st.selectbox("School Grade", ["7th", "8th", "9th", "10th", "11th", "12th"])
            parental_control = st.checkbox("Parental Control enabled?", value=False)

        with col2:
            st.subheader("Usage Behavior")
            daily_usage = st.slider("Daily Usage Hours", 0.0, 12.0, 5.0, 0.1)
            phone_checks = st.slider("Phone Checks Per Day", 0, 160, 80)
            apps_used = st.slider("Apps Used Daily", 1, 25, 12)
            social_media = st.slider("Time on Social Media (hrs)", 0.0, 6.0, 2.5, 0.1)
            gaming = st.slider("Time on Gaming (hrs)", 0.0, 5.0, 1.5, 0.1)
            education_time = st.slider("Time on Education Apps (hrs)", 0.0, 4.0, 1.0, 0.1)
            weekend_usage = st.slider("Weekend Usage Hours", 0.0, 15.0, 6.0, 0.1)
            purpose = st.selectbox("Primary Phone Usage Purpose",
                                    ["Browsing", "Education", "Gaming", "Other", "Social Media"])

        with col3:
            st.subheader("Wellbeing Indicators")
            sleep_hours = st.slider("Sleep Hours", 2.0, 11.0, 7.0, 0.1)
            screen_before_bed = st.slider("Screen Time Before Bed (hrs)", 0.0, 3.0, 1.0, 0.1)
            academic = st.slider("Academic Performance (score)", 40, 100, 75)
            social_interactions = st.slider("Social Interactions per day", 0, 12, 5)
            exercise = st.slider("Exercise Hours per day", 0.0, 5.0, 1.0, 0.1)
            anxiety = st.slider("Anxiety Level (1-10)", 1, 10, 5)
            depression = st.slider("Depression Level (1-10)", 1, 10, 5)
            self_esteem = st.slider("Self Esteem (1-10)", 1, 10, 5)
            family_comm = st.slider("Family Communication (1-10)", 1, 10, 5)

        st.markdown("---")
        if st.button("\U0001F52E Predict Nomophobia Tendency", type="primary", use_container_width=True):
            le_gender = bundle["label_encoders"]["Gender"]
            le_purpose = bundle["label_encoders"]["Phone_Usage_Purpose"]

            raw = {
                "Gender": le_gender.transform([gender])[0],
                "Phone_Usage_Purpose": le_purpose.transform([purpose])[0],
                "Age": age,
                "School_Grade": {"7th": 0, "8th": 1, "9th": 2, "10th": 3, "11th": 4, "12th": 5}[grade],
                "Daily_Usage_Hours": daily_usage,
                "Sleep_Hours": sleep_hours,
                "Academic_Performance": academic,
                "Social_Interactions": social_interactions,
                "Exercise_Hours": exercise,
                "Anxiety_Level": anxiety,
                "Depression_Level": depression,
                "Self_Esteem": self_esteem,
                "Parental_Control": int(parental_control),
                "Screen_Time_Before_Bed": screen_before_bed,
                "Phone_Checks_Per_Day": phone_checks,
                "Apps_Used_Daily": apps_used,
                "Time_on_Social_Media": social_media,
                "Time_on_Gaming": gaming,
                "Time_on_Education": education_time,
                "Family_Communication": family_comm,
                "Weekend_Usage_Hours": weekend_usage,
            }
            row = pd.DataFrame([raw])[bundle["feature_order"]]
            row[bundle["cont_cols"]] = bundle["scaler"].transform(row[bundle["cont_cols"]])

            proba = bundle["model"].predict_proba(row)[0]
            pred_idx = int(np.argmax(proba))
            pred_label = bundle["target_labels"][pred_idx]

            st.markdown(
                f"### Predicted tendency: "
                f"<span style='color:{SEVERITY_COLORS[pred_label]}'>{pred_label}</span>",
                unsafe_allow_html=True,
            )

            proba_df = pd.DataFrame({
                "Severity": bundle["target_labels"],
                "Probability": proba,
            })
            fig, ax = plt.subplots(figsize=(6, 2.2))
            bar_colors = [SEVERITY_COLORS[s] for s in proba_df["Severity"]]
            ax.barh(proba_df["Severity"], proba_df["Probability"], color=bar_colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            st.pyplot(fig)

            st.markdown("#### Why this prediction? (SHAP explanation)")
            explainer = shap.TreeExplainer(bundle["model"])
            shap_values = explainer.shap_values(row)
            sv = shap_values[0, :, pred_idx] if shap_values.ndim == 3 else shap_values[pred_idx][0]

            contrib_df = pd.DataFrame({
                "Feature": bundle["feature_order"],
                "Impact": sv,
            }).sort_values("Impact", key=abs, ascending=True).tail(8)

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            colors2 = ["#C0392B" if v > 0 else "#2E7D32" for v in contrib_df["Impact"]]
            ax2.barh(contrib_df["Feature"], contrib_df["Impact"], color=colors2)
            ax2.axvline(0, color="black", linewidth=0.8)
            ax2.set_xlabel(f"Impact on '{pred_label}' prediction")
            for spine in ["top", "right"]:
                ax2.spines[spine].set_visible(False)
            st.pyplot(fig2)
            st.caption(
                "Red bars push the prediction toward this severity class; "
                "green bars push away from it."
            )

# =========================================================================
# TAB 2: MODEL COMPARISON
# =========================================================================
with tab2:
    st.header("Model Comparison")
    st.caption(
        "All models evaluated under identical preprocessing, with 5-fold "
        "cross-validation and paired statistical significance testing."
    )

    if results_df is None:
        st.error("assets/final_results.csv not found.")
    else:
        metric = st.radio("Metric", ["Accuracy", "Macro F1"], horizontal=True)
        col_name = "Accuracy" if metric == "Accuracy" else "Macro F1"

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#8FA3C7"] * len(results_df)
        colors[results_df["Model"].tolist().index("GB")] = "#2C3E6B"
        colors[results_df["Model"].tolist().index("Proposed")] = "#C0392B"
        bars = ax.bar(results_df["Model"], results_df[col_name], color=colors)
        for bar, val in zip(bars, results_df[col_name]):
            label = f"{val:.2f}%" if metric == "Accuracy" else f"{val:.3f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label,
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_ylabel(col_name)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)

        st.dataframe(results_df, use_container_width=True, hide_index=True)

        st.info(
            "**Honest finding:** Gradient Boosting / XGBoost consistently outperformed "
            "TabTransformer and hybrid deep-learning architectures under 5-fold "
            "cross-validation with statistical significance testing (p < 0.05) — "
            "consistent with well-documented findings that gradient-boosted trees "
            "are difficult to beat on tabular data."
        )

# =========================================================================
# TAB 3: FEATURE IMPORTANCE
# =========================================================================
with tab3:
    st.header("What Drives Nomophobia Tendency Predictions?")
    st.caption("Global SHAP feature importance, computed from the deployed model.")

    if bundle is None:
        st.error("Model bundle not found — this tab needs model/model_bundle.pkl.")
    else:
        with st.spinner("Computing SHAP values..."):
            explainer = shap.TreeExplainer(bundle["model"])
            bg = bundle["background_sample"]
            shap_values = explainer.shap_values(bg)
            sev_idx = bundle["target_labels"].index("Severe")
            sv = shap_values[:, :, sev_idx] if shap_values.ndim == 3 else shap_values[sev_idx]

            mean_abs = np.abs(sv).mean(axis=0)
            imp_df = pd.DataFrame({
                "Feature": bundle["feature_order"],
                "Mean |SHAP value|": mean_abs,
            }).sort_values("Mean |SHAP value|", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ["#C0392B" if v >= imp_df["Mean |SHAP value|"].iloc[-6] else "#B9C2CE"
                  for v in imp_df["Mean |SHAP value|"]]
        ax.barh(imp_df["Feature"], imp_df["Mean |SHAP value|"], color=colors)
        ax.set_xlabel("Mean |SHAP value| (impact on 'Severe' prediction)")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        st.pyplot(fig)
        st.caption(
            "Computed live from a background sample of real (held-out) test rows — "
            "top predictors are usage-behavior features, not demographics."
        )

# =========================================================================
# TAB 4: ABOUT
# =========================================================================
with tab4:
    st.header("About This Project")
    st.markdown("""
**Early Detection of Nomophobia Tendencies from Smartphone Usage Patterns:
A Comparative Evaluation of Machine Learning and Deep Learning Models**

This dashboard deploys the best-performing model from a research project that:

- Benchmarked 6+ ML/DL models (Decision Tree, Random Forest, SVM, Gradient
  Boosting, XGBoost, TabTransformer) plus a novel TabTransformer-XGBoost
  hybrid architecture
- Validated every result with **stratified 5-fold cross-validation** and
  **paired statistical significance testing** — addressing a gap in prior
  nomophobia detection research (Jangir et al., 2026), which relied on a
  single train-test split with no significance testing
- Used **SHAP explainability** to identify which behavioral features
  actually drive predictions — another gap the base paper left as future work

**Dataset:** Teen Smartphone Usage & Addiction Impact Dataset (public,
3,000 records) — usage behavior, sleep, academic performance, and
psychosocial indicators.

**Tech stack:** Python, scikit-learn, XGBoost, PyTorch (TabTransformer),
SHAP, Streamlit.
""")
    st.caption(
        "Note: predictions reflect behavioral risk indicators correlated with "
        "nomophobia, not a clinical NMP-Q diagnosis."
    )
