from pathlib import Path
import pandas as pd

root = Path("results/experiment_200k")
metrics = pd.read_csv(root / "metrics_holdout.csv")

# Read the candidates selected on validation from the saved selection record.
import json
selection = json.loads(
    (root / "best_model_holdout.json").read_text(encoding="utf-8")
)

records = []
for feature_set, chosen in selection["per_feature_set"].items():
    candidate = metrics[
        (metrics["feature_set"] == feature_set)
        & (metrics["stage"] == chosen["stage"])
        & (metrics["model"] == chosen["model"])
        & (metrics["eval_set"].isin(["val30", "test_full"]))
    ].copy()

    for _, row in candidate.iterrows():
        records.append({
            "feature_set": feature_set,
            "selected_model": chosen["model"],
            "stage": chosen["stage"],
            "eval_set": row["eval_set"],
            "n_features": row["n_features"],
            "n_eval": row["n_eval"],
            "accuracy": row["accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "fpr": row["fpr"],
            "roc_auc": row["roc_auc"],
            "fp": row["fp"],
            "fn": row["fn"],
        })

result = pd.DataFrame(records)
result.to_csv(root / "validation_vs_test_selected_models.csv", index=False)

print("=== VALIDATION-SELECTED CANDIDATES: VALIDATION VS TEST ===")
print(result.sort_values(
    ["feature_set", "eval_set"]
).to_string(index=False))

print("\nSaved:")
print(root / "validation_vs_test_selected_models.csv")

print("\nOverall validation-selected model:")
print(selection["overall"]["feature_set"],
      selection["overall"]["model"])
