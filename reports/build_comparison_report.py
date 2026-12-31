from pathlib import Path
import pandas as pd

root = Path("results/experiment_200k")
metrics_path = root / "metrics_holdout.csv"
timing_path = root / "timing_holdout.csv"

metrics = pd.read_csv(metrics_path)
timing = pd.read_csv(timing_path)

# Keep only final held-out test results for the main comparison.
test = metrics.loc[metrics["eval_set"] == "test_full"].copy()

# Check timing records against the metrics file before interpreting them.
keys = ["feature_set", "mode", "stage", "model", "eval_set"]
timing_check = test.merge(
    timing[keys + ["train_time_s", "cumulative_train_time_s",
                   "predict_time_s"]],
    on=keys,
    how="left",
    suffixes=("_metrics", "_timing"),
    indicator=True,
)

timing_check["train_time_match"] = (
    timing_check["train_time_s_metrics"].fillna(-1)
    - timing_check["train_time_s_timing"].fillna(-1)
).abs() < 1e-6

print("=== TIMING MATCH CHECK ===")
print("Rows in test metrics:", len(test))
print("Rows matched to timing file:",
      int((timing_check["_merge"] == "both").sum()))
print("Training times matching:",
      int(timing_check["train_time_match"].sum()), "/", len(timing_check))

# Select columns that are useful for comparative analysis.
columns = [
    "feature_set", "stage", "model", "n_features", "n_eval",
    "accuracy", "precision", "recall", "f1", "fpr", "roc_auc",
    "train_time_s", "cumulative_train_time_s", "predict_time_s",
    "tn", "fp", "fn", "tp",
]
comparison = test[columns].copy()

# Order all models by F1, then ROC-AUC.
comparison = comparison.sort_values(
    ["f1", "roc_auc"], ascending=[False, False]
)
comparison.to_csv(root / "comparison_test_full.csv", index=False)

# One highest-F1 row per feature set. The full table preserves all models.
best = (
    test.sort_values(["feature_set", "f1", "roc_auc"],
                     ascending=[True, False, False])
    .groupby("feature_set", sort=False)
    .head(1)[columns]
)
best.to_csv(root / "best_by_feature_set_test_full.csv", index=False)

top = comparison.head(15)
top.to_csv(root / "top_15_models_test_full.csv", index=False)

print("\n=== BEST-F1 MODEL PER FEATURE SET: FINAL TEST ===")
print(best.to_string(index=False))

print("\n=== TOP 15 MODELS: FINAL TEST ===")
print(top.to_string(index=False))

print("\nSaved reports:")
print(root / "comparison_test_full.csv")
print(root / "best_by_feature_set_test_full.csv")
print(root / "top_15_models_test_full.csv")
