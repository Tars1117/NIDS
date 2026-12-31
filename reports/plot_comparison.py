from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path("results/experiment_200k")
out = Path("reports")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(root / "comparison_test_full.csv")

# Descriptive summaries only: highest F1 within each feature set.
best = (
    df.sort_values(["feature_set", "f1", "roc_auc"],
                   ascending=[True, False, False])
      .groupby("feature_set", sort=False)
      .head(1)
      .copy()
)

metrics = [
    ("f1", "F1-score", "01_f1_by_feature_set.png"),
    ("roc_auc", "ROC-AUC", "02_roc_auc_by_feature_set.png"),
    ("fpr", "False-positive rate", "03_fpr_by_feature_set.png"),
]

for column, label, filename in metrics:
    plot_df = best.sort_values(column, ascending=(column == "fpr"))
    plt.figure(figsize=(8, 5))
    plt.bar(plot_df["feature_set"], plot_df[column])
    plt.ylabel(label)
    plt.xlabel("Feature-selection approach")
    plt.title(f"{label} on the held-out test set")
    plt.tight_layout()
    plt.savefig(out / filename, dpi=200)
    plt.close()

# Compare the descriptive F1 result with feature count.
plot_df = best.sort_values("n_features")
plt.figure(figsize=(8, 5))
plt.bar(plot_df["feature_set"], plot_df["f1"])
plt.ylabel("F1-score")
plt.xlabel("Feature-selection approach")
plt.title("F1-score with different feature counts")
for i, (_, row) in enumerate(plot_df.iterrows()):
    plt.text(i, row["f1"], f'{int(row["n_features"])} features',
             ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(out / "04_f1_and_feature_count.png", dpi=200)
plt.close()

print("Charts saved:")
for filename in [
    "01_f1_by_feature_set.png",
    "02_roc_auc_by_feature_set.png",
    "03_fpr_by_feature_set.png",
    "04_f1_and_feature_count.png",
]:
    print(out / filename)

print("\nDescriptive rows used:")
print(best[["feature_set", "stage", "model", "n_features",
            "f1", "roc_auc", "fpr"]].to_string(index=False))
print("\nReminder: these are test-set summaries, not model-selection results.")
