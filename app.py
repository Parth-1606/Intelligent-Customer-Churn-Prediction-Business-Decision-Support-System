"""Streamlit Business Decision Support System for Customer Churn Prediction."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.data_prep import add_engineered_features

MODEL_PATH = Path("models/churn_pipeline.joblib")
META_PATH = Path("models/model_metadata.json")
FIGURES_DIR = Path("reports/figures")


@st.cache_resource
def load_model_and_metadata():
    """Load persisted sklearn Pipeline and metadata JSON."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train` first."
        )
    pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def validate_inputs(tenure: int, monthly_charges: float, total_charges: float) -> list[str]:
    """Validate numerical customer inputs and return any warnings/errors."""
    errors = []
    if tenure < 0 or tenure > 120:
        errors.append("Tenure must be between 0 and 120 months.")
    if monthly_charges < 0 or monthly_charges > 500:
        errors.append("Monthly Charges must be between $0 and $500.")
    if total_charges < 0:
        errors.append("Total Charges cannot be negative.")
    if tenure == 0 and total_charges > 0:
        errors.append("Total Charges should be $0.00 when Tenure is 0 months.")
    return errors


def get_tailored_recommendations(row: dict, prob: float) -> tuple[list[str], list[str]]:
    """Return observed risk drivers and practical retention actions for a customer."""
    drivers = []
    actions = []

    if row["Contract"] == "Month-to-month":
        drivers.append("Month-to-month contract (historically ~42.7% churn rate)")
        actions.append("Offer a 1-year or 2-year contract upgrade with a loyalty discount or waived fee.")
    if row["tenure"] <= 12:
        drivers.append(f"Early tenure ({row['tenure']} months; 0–12m cohort has ~47.7% churn)")
        actions.append("Enroll customer in a 90-day onboarding check-in and proactive satisfaction call.")
    if row["InternetService"] == "Fiber optic":
        drivers.append("Fiber optic service (higher monthly cost & elevated historical churn)")
        actions.append("Review service quality/speed tickets and offer a bundle discount.")
    if row["PaymentMethod"] == "Electronic check":
        drivers.append("Electronic check payment (historically highest churn payment method)")
        actions.append("Incentivize switching to automatic bank transfer or credit card autopay.")
    if row["InternetService"] != "No" and row["TechSupport"] == "No":
        drivers.append("No Tech Support add-on despite active internet service")
        actions.append("Offer a complimentary 3-month Tech Support or Online Security trial.")
    if row["MonthlyCharges"] >= 70:
        drivers.append(f"High monthly charge (${row['MonthlyCharges']:.2f}/mo)")
        actions.append("Audit plan fit to ensure the customer is not overpaying for unused features.")

    if not drivers:
        drivers.append("Customer profile aligns with lower-risk retention segments.")
    if not actions:
        if prob >= 0.5:
            actions.append("Assign to retention specialist for personalized outreach and account review.")
        else:
            actions.append("Maintain standard engagement; no immediate discount intervention required.")

    return drivers, actions


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Decision Support System",
        page_icon="📊",
        layout="wide",
    )

    st.title("Intelligent Customer Churn Prediction & Decision Support System")
    st.caption(
        "End-to-end ML workflow on the IBM Telco Customer Churn dataset (7,043 customers). "
        "Designed for proactive retention planning with human-in-the-loop review."
    )

    try:
        pipeline, metadata = load_model_and_metadata()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    tab_predict, tab_eval, tab_eda = st.tabs(
        [
            "Live Churn Predictor",
            "Model Evaluation & Interpretability",
            "EDA & Business Insights",
        ]
    )

    with tab_predict:
        st.subheader("Enter Customer Attributes")
        st.markdown(
            "Adjust the customer profile below to estimate churn probability and receive "
            "segment-specific retention recommendations."
        )

        with st.form("churn_prediction_form"):
            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.markdown("**Demographics & Account**")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=6, step=1)

            with c2:
                st.markdown("**Contract & Billing**")
                contract = st.selectbox(
                    "Contract Type", ["Month-to-month", "One year", "Two year"]
                )
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly_charges = st.number_input(
                    "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=79.50, step=0.5
                )
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=50000.0,
                    value=float(round(tenure * monthly_charges, 2)),
                    step=10.0,
                )

            with c3:
                st.markdown("**Core Services**")
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox(
                    "Multiple Lines", ["No", "Yes", "No phone service"]
                )
                internet_service = st.selectbox(
                    "Internet Service", ["Fiber optic", "DSL", "No"]
                )
                online_security = st.selectbox(
                    "Online Security", ["No", "Yes", "No internet service"]
                )
                online_backup = st.selectbox(
                    "Online Backup", ["No", "Yes", "No internet service"]
                )

            with c4:
                st.markdown("**Add-On Services & Threshold**")
                device_protection = st.selectbox(
                    "Device Protection", ["No", "Yes", "No internet service"]
                )
                tech_support = st.selectbox(
                    "Tech Support", ["No", "Yes", "No internet service"]
                )
                streaming_tv = st.selectbox(
                    "Streaming TV", ["No", "Yes", "No internet service"]
                )
                streaming_movies = st.selectbox(
                    "Streaming Movies", ["No", "Yes", "No internet service"]
                )
                threshold = st.slider(
                    "Decision Threshold",
                    min_value=0.20,
                    max_value=0.80,
                    value=0.50,
                    step=0.05,
                    help="Lower threshold increases Recall (catches more churners) at the cost of more False Positives.",
                )

            submitted = st.form_submit_button("Predict Churn Risk", type="primary")

        if submitted:
            errors = validate_inputs(int(tenure), float(monthly_charges), float(total_charges))
            if errors:
                for err in errors:
                    st.error(err)
            else:
                raw_row = {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": int(tenure),
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": float(monthly_charges),
                    "TotalCharges": float(total_charges),
                }

                input_df = add_engineered_features(pd.DataFrame([raw_row]))
                feature_order = (
                    metadata["numeric_features"] + metadata["categorical_features"]
                )
                input_df = input_df[feature_order]

                try:
                    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
                    predicted_churn = churn_prob >= threshold
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.stop()

                st.divider()
                res_col1, res_col2 = st.columns([1, 2])

                with res_col1:
                    st.metric("Estimated Churn Probability", f"{churn_prob:.1%}")
                    st.progress(min(max(churn_prob, 0.0), 1.0))
                    if predicted_churn:
                        st.error(
                            f"**Predicted Class: CHURN RISK (Yes)** — exceeds threshold ({threshold:.0%})"
                        )
                    else:
                        st.success(
                            f"**Predicted Class: RETAIN (No)** — below threshold ({threshold:.0%})"
                        )

                    st.info(
                        "**Disclaimer:** This probability is a statistical risk score estimated from "
                        "historical customer patterns. It is **not a guarantee** that a customer will "
                        "or will not churn. Always combine model scores with human review."
                    )

                with res_col2:
                    drivers, actions = get_tailored_recommendations(raw_row, churn_prob)
                    st.markdown("#### Key Observed Risk Drivers")
                    for d in drivers:
                        st.markdown(f"- {d}")

                    st.markdown("#### Recommended Retention Actions")
                    for a in actions:
                        st.markdown(f"- {a}")

    with tab_eval:
        st.subheader(f"Model Comparison (Selected Final Model: {metadata['best_model']})")
        comp_df = pd.DataFrame(metadata["model_comparison"])
        display_df = comp_df.drop(columns=["confusion_matrix"])
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            roc_img = FIGURES_DIR / "06_model_comparison_roc.png"
            if roc_img.exists():
                st.image(str(roc_img), caption="ROC Curve Comparison (Held-Out Test Set)")
        with col_img2:
            cm_img = FIGURES_DIR / "07_confusion_matrix_best.png"
            if cm_img.exists():
                st.image(str(cm_img), caption=f"Confusion Matrix — {metadata['best_model']}")

        imp_img = FIGURES_DIR / "08_feature_importance.png"
        if imp_img.exists():
            st.image(str(imp_img), caption="Top 12 Features by Permutation Importance (ROC-AUC)")

    with tab_eda:
        st.subheader("Exploratory Data Analysis & Key Business Insights")
        st.markdown(
            """
1. **Class Imbalance (26.5% Churn):** 1,869 of 7,043 customers churned. Accuracy alone is insufficient; we evaluate with ROC-AUC, Recall, and F1-score.
2. **Contract Type is the Strongest Structural Signal:** Month-to-month customers churn at ~42.7% vs. ~11.3% (1-year) and ~2.8% (2-year).
3. **Early-Tenure Vulnerability:** Customers in months 0–12 churn at ~47.7%, compared to <10% after 48 months.
4. **Payment Method & Pricing Pressure:** Electronic check users churn at ~45.3% (more than double autopay methods), and churned users cluster at higher monthly charges ($70–$105/mo).
5. **Service Ecosystem Stickiness:** Customers without Tech Support or Online Security churn at >41%, vs. ~15% for subscribers with those add-ons.

*Note: These patterns represent statistical associations in historical data, not proven causal effects.*
"""
        )

        eda_col1, eda_col2 = st.columns(2)
        with eda_col1:
            p1 = FIGURES_DIR / "02_contract_and_payment_churn.png"
            if p1.exists():
                st.image(str(p1), caption="Churn Rate by Contract Type and Payment Method")
        with eda_col2:
            p2 = FIGURES_DIR / "03_tenure_and_charges_kde.png"
            if p2.exists():
                st.image(str(p2), caption="Tenure & Monthly Charges Distributions")


if __name__ == "__main__":
    main()
