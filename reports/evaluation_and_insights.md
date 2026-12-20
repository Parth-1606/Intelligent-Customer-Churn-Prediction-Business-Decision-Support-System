# Model Evaluation Summary & Business Insights

## 1. Model Comparison (Stratified 80/20 Split: 5,634 Train / 1,409 Test)

| Model | 5-Fold CV ROC-AUC | Train ROC-AUC | Test ROC-AUC | Overfit Gap | Test Accuracy | Test Precision | Test Recall | Test F1 | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **0.8491 ± 0.0113** | 0.8857 | **0.8444** | 0.0413 | 0.7999 | 0.6597 | 0.5080 | 0.5740 | 937 / 98 / 184 / 190 |
| **Logistic Regression** (`balanced`) | 0.8457 ± 0.0112 | 0.8504 | 0.8420 | **0.0084** | 0.7331 | 0.4983 | **0.7914** | 0.6116 | 737 / 298 / 78 / 296 |
| **Random Forest** (`balanced`) | 0.8461 ± 0.0100 | 0.9225 | 0.8410 | 0.0815 | 0.7601 | 0.5327 | 0.7834 | **0.6342** | 778 / 257 / 81 / 293 |
| **Decision Tree** (`balanced`) | 0.8267 ± 0.0086 | 0.8650 | 0.8280 | 0.0370 | 0.7303 | 0.4950 | **0.7914** | 0.6091 | 733 / 302 / 78 / 296 |

### Why Gradient Boosting Was Selected (and How Thresholds Work)
- **Best Ranking Performance:** Gradient Boosting achieved the highest 5-fold CV ROC-AUC (`0.8491`) and held-out Test ROC-AUC (`0.8444`) with a controlled train–test gap (`0.0413`, compared to `0.0815` for Random Forest).
- **Why Not Rely on Accuracy Alone?** With a `26.54%` churn rate (`5,174` retained vs. `1,869` churned), a naive majority-class baseline achieves `73.46%` accuracy while catching `0%` of churners.
- **False Positives vs. False Negatives Trade-Off:**
  - **False Negative (FN):** Missing a customer who churns costs recurring monthly revenue plus high new-customer acquisition cost.
  - **False Positive (FP):** Flagging a loyal customer costs a modest retention outreach (e.g., support check-in or targeted discount).
  - Because `Gradient Boosting` produces well-calibrated probabilities, operations teams can lower the decision threshold in the Streamlit app (e.g., from `0.50` to `0.30–0.35`) to raise Recall when retention budget allows, or use `Logistic Regression` / `Random Forest` if a fixed `0.50` high-recall cutoff is preferred.

## 2. Top Feature Drivers (Permutation Importance on Test ROC-AUC)
1. `Contract` (`0.06564 ± 0.00564`)
2. `tenure` (`0.03017 ± 0.00234`)
3. `TotalCharges` (`0.01418 ± 0.00320`)
4. `OnlineSecurity` (`0.00898 ± 0.00163`)
5. `InternetService` (`0.00688 ± 0.00386`)
6. `MonthlyCharges` (`0.00668 ± 0.00300`)
7. `TechSupport` (`0.00424 ± 0.00136`)
8. `PaperlessBilling` (`0.00302 ± 0.00156`)

## 3. Five Evidence-Based Business Insights & Retention Recommendations
> **Causal Disclaimer:** All findings below reflect statistical associations in historical data; **correlation does not prove causation**. Controlled A/B tests are recommended before rolling out large-scale pricing or discount changes.

1. **Month-to-Month Contracts Drive the Highest Churn Risk:** Month-to-month subscribers churn at ~42.7% vs. ~11.3% (1-year) and ~2.8% (2-year), and `Contract` is the #1 predictor (`0.0656` permutation importance).  
   - *Action:* Offer targeted 1-year contract migration incentives (e.g., 10% loyalty discount or waived upgrade fee) to high-risk month-to-month customers.
2. **First 12 Months Are the Critical Retention Window:** Customers in the `0-12m` tenure cohort churn at ~47.7% compared to <10% after 48 months.  
   - *Action:* Implement a structured 30/60/90-day onboarding check-in program for new subscribers to resolve early billing or setup friction.
3. **Electronic Check Payment Associates With Elevated Churn:** Electronic check users churn at ~45.3% vs. ~15–17% for automatic bank/card payments.  
   - *Action:* Provide a small one-time bill credit to encourage switching from manual electronic checks to automatic payment methods.
4. **Fiber Optic & High Monthly Charges Signal Price/Value Sensitivity:** Fiber optic customers churn at ~41.9% (vs. ~19.0% for DSL), and churners cluster around $70–$105/month.  
   - *Action:* Proactively audit service quality/speed tickets for Fiber optic accounts and offer right-sized plan bundles before renewal.
5. **Security & Tech Support Add-Ons Associate With Stronger Retention:** Customers lacking `OnlineSecurity` or `TechSupport` churn at >41%, compared to ~15% for those with those services.  
   - *Action:* Bundle a complimentary 3-month `TechSupport` or `OnlineSecurity` trial for internet-only subscribers at elevated risk.

## 4. Operational Usage, Limitations & Human Review
- **How to Use in Operations:** Score active accounts weekly/monthly, rank by predicted churn probability, and route top-risk segments to retention specialists via the Streamlit Decision Support interface.
- **Required Human Review:** Retention agents must review account notes, recent support tickets, and customer lifetime value before offering discounts—preventing unnecessary margin erosion on false positives or inappropriate offers to customers with unresolved technical outages.
- **Limitations & Data Constraints:** The dataset is a static historical snapshot (7,043 records) without time-series usage logs, competitor pricing, or customer support sentiment. Model performance may drift over time and requires periodic retraining and monitoring.
