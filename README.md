# Intelligent Customer Churn Prediction & Business Decision Support System

An end-to-end, reproducible machine learning workflow and Streamlit decision support application that predicts telecom customer churn, explains key risk drivers, and recommends segment-specific retention actions.

## Dataset Source & Usage Note
- **Dataset:** IBM Telco Customer Churn (`Telco-Customer-Churn.csv`)
- **Source:** [IBM Sample Data Repository on GitHub](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Size & Target:** 7,043 customer records, 21 raw columns. Target variable `Churn` (`Yes` = `1` / 26.54%, `No` = `0` / 73.46%).
- **Usage Note:** Publicly available IBM sample dataset for educational, analytical, and portfolio/assessment use.

## Project Structure
```text
├── app.py                              # Streamlit Business Decision Support UI
├── requirements.txt                    # Python dependencies
├── README.md                           # Setup, usage, and documentation
├── data/
│   ├── raw/telco_customer_churn.csv    # Original IBM dataset
│   └── processed/telco_churn_clean.csv # Cleaned & feature-engineered dataset
├── notebooks/
│   ├── 01_eda.ipynb                    # Executed EDA notebook with visualizations
│   └── 02_modeling_evaluation.ipynb    # Executed training & evaluation notebook
├── src/
│   ├── data_prep.py                    # Auditing, cleaning, leakage-free features
│   ├── train.py                        # Pipeline training, CV, evaluation, saving
│   ├── build_eda_nb.py                 # Reproducible generator for 01_eda.ipynb
│   └── build_modeling_nb.py            # Reproducible generator for 02_modeling_evaluation.ipynb
├── models/
│   ├── churn_pipeline.joblib           # Saved sklearn Pipeline (preprocessor + model)
│   └── model_metadata.json             # Metrics, feature schema, importances
└── reports/
    ├── evaluation_and_insights.md      # Model evaluation & 5+ business insights
    └── figures/                        # Saved EDA & evaluation PNG charts
```

## Environment & Installation
Tested on **Python 3.14.7** (Windows PowerShell):

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

## Execution Steps
1. **Run Data Preparation & Audit:**
   ```powershell
   python src\data_prep.py
   ```
2. **Train, Evaluate & Save Model Pipeline:**
   ```powershell
   python -m src.train
   ```
3. **Launch the Streamlit Decision Support App:**
   ```powershell
   streamlit run app.py
   ```
4. *(Optional)* **Re-execute Jupyter Notebooks:**
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks\02_modeling_evaluation.ipynb
   ```

## Model Summary
- **Selected Final Model:** `GradientBoostingClassifier` (`Test ROC-AUC = 0.8444`, `5-Fold CV ROC-AUC = 0.8491 ± 0.0113`)
- **Compared Models:** Logistic Regression (`balanced`), Decision Tree (`balanced`), Random Forest (`balanced`), Gradient Boosting
- **Key Interpretability Findings:** Top permutation importance drivers are `Contract`, `tenure`, `TotalCharges`, `OnlineSecurity`, `InternetService`, `MonthlyCharges`, and `TechSupport`.
- See [reports/evaluation_and_insights.md](reports/evaluation_and_insights.md) for the full metrics table, confusion matrices, business insights, and limitations.

## Acknowledgement & AI Assistance Disclosure
- **Dataset & Libraries:** Built using the public IBM Telco Customer Churn dataset and open-source Python libraries (`pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `streamlit`, `joblib`, `jupyter`).
- **AI Assistance:** AI coding assistance was used to structure boilerplate, generate notebook scaffolding, and format documentation. All preprocessing rules, model comparisons, evaluation metrics, and business recommendations were executed, verified, and reviewed directly against the dataset outputs.
