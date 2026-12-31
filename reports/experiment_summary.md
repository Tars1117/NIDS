# CICIDS2017 Network Intrusion Detection — Experiment Summary

## 1. Experiment objective

Compare individual machine-learning classifiers and ensemble models
using four feature configurations: FULL, RF, MutInfo, and EnFS.

The task is binary classification:
- BENIGN: label 0
- ATTACK: label 1

## 2. Dataset and experimental scope

- Dataset: CICIDS2017
- Experiment mode: holdout
- Sample size: 200,000 rows
- Test set: 50,000 rows
- Validation evaluation (`val30`): 13,500 rows
- Random state: 42
- Test split setting: 25%
- Feature scaling: enabled; scaler fitted on training data

These results describe the sampled experiment, not the entire
CICIDS2017 dataset or live network traffic.

## 3. Feature configurations

- FULL: all 78 features
- RF: 20 features selected using Random Forest feature importance
- MutInfo: 20 features selected using mutual information
- EnFS: 20 features selected by the implemented ensemble feature-selection method

The saved feature definitions are in `results/experiment_200k/feature_sets.json`.

## 4. Model-selection procedure

The saved selection record specifies this rule:
highest validation F1, then lower false-positive rate, then lower training time.

The overall validation-selected candidate is:
- Feature set: RF
- Model: Ens_DT
- Features: 20
- Validation rows: 13,500
- Validation F1: 0.997782
- Validation ROC-AUC: 0.998753
- Validation false positives: 28
- Validation false negatives: 2

This selection rule is documented as a project decision, not a rule
attributed to the research paper.

## 5. Final held-out test results

The following are the saved results for the validation-selected
model within each feature configuration.

| Feature set | Model | Features | F1 | ROC-AUC | FPR | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| FULL | Ens_LR | 78 | 0.997540 | 0.999034 | 0.002600 | 65 | 58 |
| RF | Ens_DT | 20 | 0.996927 | 0.999122 | 0.005280 | 132 | 22 |
| MutInfo | Ens_DT | 20 | 0.996662 | 0.998682 | 0.003840 | 96 | 71 |
| EnFS | Ens_DT | 20 | 0.993240 | 0.995406 | 0.009680 | 242 | 97 |

FPR means false-positive rate; FP means false positives; FN means
false negatives. F1 and ROC-AUC measure different aspects of performance.

## 6. Preliminary findings

- FULL with Ens_LR has the highest F1 among these four candidates.
- RF with Ens_DT uses 20 features and has the highest ROC-AUC among
  these candidates.
- RF with Ens_DT has fewer false negatives than the other listed
  candidates, but more false positives than FULL with Ens_LR.
- EnFS with Ens_DT has the lowest F1 and highest false-positive count
  among the four listed candidates.

These are descriptive findings from this experiment. The final model
should not be reselected based on test-set results.

## 7. Limitations

1. The experiment uses a stratified 200,000-row sample rather than
   the full dataset.
2. Classification is binary BENIGN-versus-ATTACK; attack categories
   are not distinguished in these reported metrics.
3. The test set is approximately balanced, so precision and accuracy
   may differ substantially under real-world attack prevalence.
4. These results do not establish performance on live network traffic.
5. The implemented methods and pipeline should be checked against the
   research paper before claiming exact reproduction.
6. The meaning of training-time fields must be kept consistent:
   stage training time and cumulative training time are different.

## 8. Reproducibility artifacts

- `results/experiment_200k/metrics_holdout.csv`
- `results/experiment_200k/timing_holdout.csv`
- `results/experiment_200k/feature_sets.json`
- `results/experiment_200k/best_model_holdout.json`
- `results/experiment_200k/run_config_holdout.json`
- `results/experiment_200k/validation_vs_test_selected_models.csv`
- `results/experiment_200k/comparison_test_full.csv`

Charts are stored in the `reports/` directory.

## 9. Pending work

- Verify the implemented methodology against the research paper.
- Verify that the website displays the correct saved results.
- Decide on additional experiments only after reviewing the paper's requirements.
