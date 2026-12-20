"""Build notebooks/02_modeling_evaluation.ipynb documenting training, evaluation, and interpretation."""

from pathlib import Path
import nbformat as nbf


def build_modeling_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# 02. Feature Engineering, Model Selection, Evaluation & Interpretation

This notebook executes the end-to-end reproducible ML pipeline defined in `src/train.py`, compares four classification models using 5-fold Stratified Cross-Validation and a held-out 20% test set, checks for overfitting, and interprets feature importance.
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

import pandas as pd
from IPython.display import Image, display
from src.train import train_and_evaluate

meta = train_and_evaluate(
    data_path=ROOT / "data" / "processed" / "telco_churn_clean.csv",
    models_dir=ROOT / "models",
    figures_dir=ROOT / "reports" / "figures",
)

print(f"Selected Best Model: {meta['best_model']}")
print(f"Train rows: {meta['train_rows']} | Test rows: {meta['test_rows']} | Positive Rate: {meta['positive_rate']:.2%}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Model Comparison Table
comp_df = pd.DataFrame(meta["model_comparison"])
display(comp_df.drop(columns=["confusion_matrix"]))

print("\\nConfusion Matrices (tn, fp, fn, tp):")
for row in meta["model_comparison"]:
    print(f"  {row['model']}: {row['confusion_matrix']}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Display saved evaluation & interpretation plots
fig_dir = ROOT / "reports" / "figures"
for img_name in [
    "06_model_comparison_roc.png",
    "07_confusion_matrix_best.png",
    "08_feature_importance.png",
]:
    print(img_name)
    display(Image(filename=str(fig_dir / img_name)))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Key Evaluation & Business Trade-Off Notes
- **Why not Accuracy alone?** Because 73.46% of customers do not churn, a trivial majority-class classifier gets 73.5% accuracy with 0% recall on churners. We prioritize **ROC-AUC**, **Recall**, and **F1-score**.
- **False Positives vs. False Negatives:**
  - **False Negative (missed churner):** Losing an existing customer's recurring revenue and incurring much higher customer acquisition costs to replace them.
  - **False Positive (false alarm):** Offering a low-cost retention incentive (e.g., discount, proactive support call) to a customer who would have stayed.
  - In most subscription businesses, False Negatives are substantially more expensive than False Positives, so probability thresholds and `class_weight="balanced"` can be tuned to business retention budgets.
- **Overfitting Check:** Comparing `train_roc_auc` against `test_roc_auc` and 5-fold `cv_roc_auc_mean` ensures the selected model generalizes cleanly without memorizing training noise."""
        )
    )

    nb["cells"] = cells
    nb_path = Path("notebooks/02_modeling_evaluation.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {nb_path}")


if __name__ == "__main__":
    build_modeling_notebook()
