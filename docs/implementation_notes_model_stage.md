# Model-stage implementation notes (CICIDS2017 sprint)

Labels: [PAPER] stated in the paper, [INFERENCE], [OUR DECISION], [UNRESOLVED], [VERIFIED ENVIRONMENT].
These notes describe what was implemented. They do not edit `model_decision_record.md`; copy the
new [OUR DECISION] items into it when you are ready.

## Implemented here
- Stage-1 factories: DT, LR, NB (BernoulliNB), NN (MLPClassifier), SVM (SVC) with Table III values.
- Stage-2: Ens_LR, Ens_DT, Ens_NB, Ens_NN, Ens_SVM (same params as stage 1) and Ens_MV.
- 5-column prediction matrix (DT | LR | NB | NN | SVM) + `y_true`.
- Central metrics, best-model selection, stratified subsampling, train-only scaling, artifacts.
- Two-stage pipeline with two matrix-source modes (see below), per feature set.

## Deviations from the paper (all recorded in code docstrings and tests)
1. LR `multi_class='multinomial'` not passed [VERIFIED ENVIRONMENT: TypeError in sklearn 1.9.0] (RI-2).
2. Ens_NN `novelty=True` not passed [VERIFIED ENVIRONMENT: TypeError] (RI-1). Recorded in
   `ensemble_models.NOT_APPLIED_PAPER_PARAMS` and `parameter_report()`; no substitute estimator.
3. F1 = 2TP/(2TP+FP+FN) [OUR DECISION]; the paper's printed formula is not used (RI-6).
4. Seeds: DT and SVM random_state=42 [OUR DECISION]; split random_state=42 [OUR DECISION].
5. Best model: highest F1, then lower FPR, then lower training time, then model name
   [OUR DECISION]; selected on the `val30` rows (the same 30% matrix rows for all 11 models).
6. Ens_MV: unweighted hard-label majority of the five stage-1 columns [OUR DECISION]; even column
   counts are rejected (the paper gives no tie rule). Its ROC-AUC uses hard labels (`auc_source`).
7. Expensive models: SVM stage-1 training is capped by a deterministic stratified subsample
   (`--svm-cap`, default 20,000, random_state=42) [OUR DECISION]; NN is uncapped unless `--nn-cap`.
   Cap sizes are recorded in `meta["stage1"][model]["n_train"]` and in the metrics CSV (`n_train`).
8. Matrix source (the one design decision beyond the record): default mode `holdout` builds the
   prediction matrix from held-out TRAINING rows so test labels never train anything. Mode `paper`
   reproduces the paper's flow (matrix from TEST predictions); its concern (stage-2 trained on
   test-derived rows; individual vs ensemble on different rows) is recorded, not fixed.

## No-leakage guarantees (tested)
- MinMax scaler is fitted on the training split only (`tests/pipeline/test_pipeline_leakage.py`).
- Feature selectors receive training rows only.
- In `holdout` mode, stage-1 training rows, matrix rows and test rows are pairwise disjoint.

## Wiring needed (not inspectable from the chat)
`src/pipeline/adapters.py` has two functions to connect to the existing code:
- `load_cicids2017_frame()` -> (df, label_col): cleaned, NOT scaled, numeric features + binary label.
  If the existing cleaner already scales the full dataset before splitting, that is a leakage
  risk; scaling here must happen after the split.
- `get_feature_selectors()` -> (selectors, enfs): callables `fn(X_train, y_train, k) -> list[str]`.

## Run
    python -m pytest tests -v
    python -m src.pipeline.run_cicids2017 --mode holdout --k 20 --max-rows 100000 --svm-cap 10000
