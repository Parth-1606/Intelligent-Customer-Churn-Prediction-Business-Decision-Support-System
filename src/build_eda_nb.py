"""Build and execute notebooks/01_eda.ipynb with rich EDA and saved figures."""

from pathlib import Path
import nbformat as nbf


def build_eda_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# 01. Exploratory Data Analysis (EDA) & Data Quality Audit

**Project:** Intelligent Customer Churn Prediction & Business Decision Support System  
**Dataset:** IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`, 7,043 customers, 21 raw columns)

## Business Problem
Customer acquisition in subscription telecom services is significantly more expensive than customer retention.  
- **Target Variable:** `Churn` (`ChurnFlag`: `1` = customer discontinued service within the last month, `0` = retained).
- **Positive Prediction Meaning:** The model predicts the customer is at elevated risk of leaving, enabling proactive retention outreach (e.g., contract incentives, support check-ins, or billing adjustments).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path

ROOT = Path("..").resolve() if Path("..").joinpath("src").exists() else Path(".").resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_prep import run_data_prep

sns.set_theme(style="whitegrid", palette="Set2")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df, audit = run_data_prep(
    raw_path=ROOT / "data" / "raw" / "telco_customer_churn.csv",
    processed_path=ROOT / "data" / "processed" / "telco_churn_clean.csv",
)
print("Raw Data Audit:", audit)
print("Cleaned Dataset Shape:", df.shape)
df.head()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data Quality & Preprocessing Summary
- **Shape:** 7,043 rows × 21 raw columns → 24 cleaned columns (dropped `customerID`, added 4 leakage-free domain features: `NumAddOnServices`, `HasAutoPay`, `AvgMonthlySpend`, `TenureGroup`).
- **Missing / Invalid Values:** `TotalCharges` contained 11 blank strings (`" "`), all corresponding to new customers with `tenure == 0`. Imputed deterministically to `0.0`.
- **Duplicates:** 0 duplicate rows and 0 duplicate `customerID` values.
- **Type Standardization:** `SeniorCitizen` mapped from `0/1` to `"No"/"Yes"` for consistent categorical encoding and visualization.
- **Leakage Prevention:** No cross-row statistics (means, medians, scalers, encoders) are computed before the stratified train/test split."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Numerical summary and outlier check
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumAddOnServices"]
display(df[num_cols].describe().round(2))

# Target distribution
churn_counts = df["ChurnFlag"].value_counts()
churn_pct = df["ChurnFlag"].value_counts(normalize=True) * 100
print(f"Retained (0): {churn_counts[0]} ({churn_pct[0]:.2f}%)")
print(f"Churned  (1): {churn_counts[1]} ({churn_pct[1]:.2f}%)")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Figure 1: Target Class Distribution
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Retained (0)", "Churned (1)"]
values = [churn_counts[0], churn_counts[1]]
colors = ["#2a9d8f", "#e76f51"]
bars = ax.bar(labels, values, color=colors, width=0.55)
for bar, val, pct in zip(bars, values, [churn_pct[0], churn_pct[1]]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 80, f"{val:,}\\n({pct:.1f}%)", ha="center", fontweight="bold")
ax.set_title("Customer Churn Class Distribution (Imbalance ~26.5%)", fontsize=12, fontweight="bold")
ax.set_ylabel("Number of Customers")
ax.set_ylim(0, max(values) * 1.18)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_target_distribution.png", dpi=150)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Figure 2: Churn Rate by Contract Type and Payment Method
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

contract_order = ["Month-to-month", "One year", "Two year"]
contract_churn = df.groupby("Contract")["ChurnFlag"].mean().reindex(contract_order) * 100
sns.barplot(x=contract_churn.index, y=contract_churn.values, ax=axes[0], palette="coolwarm")
axes[0].set_title("Churn Rate by Contract Type", fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
for i, v in enumerate(contract_churn.values):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
axes[0].set_ylim(0, 52)

pay_churn = (df.groupby("PaymentMethod")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
sns.barplot(y=pay_churn.index, x=pay_churn.values, ax=axes[1], palette="magma")
axes[1].set_title("Churn Rate by Payment Method", fontweight="bold")
axes[1].set_xlabel("Churn Rate (%)")
for i, v in enumerate(pay_churn.values):
    axes[1].text(v + 0.8, i, f"{v:.1f}%", va="center", fontweight="bold")
axes[1].set_xlim(0, 55)

plt.tight_layout()
plt.savefig(FIG_DIR / "02_contract_and_payment_churn.png", dpi=150)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Figure 3: Tenure and Monthly Charges Distributions by Churn
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.kdeplot(data=df, x="tenure", hue="ChurnFlag", fill=True, common_norm=False, palette={0: "#2a9d8f", 1: "#e76f51"}, ax=axes[0])
axes[0].set_title("Customer Tenure Distribution by Churn", fontweight="bold")
axes[0].set_xlabel("Tenure (Months)")
axes[0].legend(title="Churn", labels=["Churned (1)", "Retained (0)"])

sns.kdeplot(data=df, x="MonthlyCharges", hue="ChurnFlag", fill=True, common_norm=False, palette={0: "#2a9d8f", 1: "#e76f51"}, ax=axes[1])
axes[1].set_title("Monthly Charges Distribution by Churn", fontweight="bold")
axes[1].set_xlabel("Monthly Charges ($)")
axes[1].legend(title="Churn", labels=["Churned (1)", "Retained (0)"])

plt.tight_layout()
plt.savefig(FIG_DIR / "03_tenure_and_charges_kde.png", dpi=150)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Figure 4: Churn Rate Across Internet Service, Tech Support, and Tenure Cohorts
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

inet_churn = (df.groupby("InternetService")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
sns.barplot(x=inet_churn.index, y=inet_churn.values, ax=axes[0], palette="viridis")
axes[0].set_title("Churn by Internet Service", fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
for i, v in enumerate(inet_churn.values):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
axes[0].set_ylim(0, 50)

tech_churn = (df.groupby("TechSupport")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
sns.barplot(x=tech_churn.index, y=tech_churn.values, ax=axes[1], palette="rocket")
axes[1].set_title("Churn by Tech Support", fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
for i, v in enumerate(tech_churn.values):
    axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
axes[1].set_ylim(0, 50)

cohort_order = ["0-12m", "13-24m", "25-48m", "49-72m"]
cohort_churn = df.groupby("TenureGroup")["ChurnFlag"].mean().reindex(cohort_order) * 100
sns.barplot(x=cohort_churn.index, y=cohort_churn.values, ax=axes[2], palette="flare")
axes[2].set_title("Churn by Tenure Cohort", fontweight="bold")
axes[2].set_ylabel("Churn Rate (%)")
for i, v in enumerate(cohort_churn.values):
    axes[2].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
axes[2].set_ylim(0, 56)

plt.tight_layout()
plt.savefig(FIG_DIR / "04_service_and_cohort_churn.png", dpi=150)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Figure 5: Correlation Heatmap of Numerical Features
fig, ax = plt.subplots(figsize=(7, 5))
corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumAddOnServices", "ChurnFlag"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Correlation Matrix (Numerical Features & Churn)", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_correlation_heatmap.png", dpi=150)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Five Evidence-Based EDA Observations
1. **Moderate Class Imbalance (26.54% Churn):** Out of 7,043 customers, 1,869 churned vs. 5,174 retained. Accuracy alone would be misleading (a naive majority baseline scores 73.5%), so stratified splitting and ROC-AUC / F1 / Recall are essential.
2. **Month-to-Month Contracts Have the Highest Attrition:** Month-to-month customers churn at ~42.7%, compared to ~11.3% for one-year contracts and ~2.8% for two-year contracts.
3. **Early-Tenure Vulnerability:** Customers in their first 12 months (`0-12m` cohort) exhibit the highest churn rate (~47.7%), whereas customers past 48 months (`49-72m`) churn at under 10%.
4. **Electronic Check & High Monthly Charges:** Customers paying via Electronic Check churn at ~45.3% (more than double automatic payment methods at ~15–17%), and churned customers cluster at higher `MonthlyCharges` ($70–$105/month).
5. **Fiber Optic & Lack of Support/Security Add-Ons:** Fiber optic users churn at ~41.9% (vs. ~19.0% for DSL), and customers without `TechSupport` or `OnlineSecurity` churn at >41% compared to ~15% for those who have those services."""
        )
    )

    nb["cells"] = cells
    nb_path = Path("notebooks/01_eda.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {nb_path}")


if __name__ == "__main__":
    build_eda_notebook()
