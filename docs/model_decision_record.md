# Model-Stage Decision Record

**Project:** Network Intrusion Detection, a paper-based reproduction of Das et al., "Network Intrusion Detection and Comparative Analysis using Ensemble Machine Learning and Feature Selection," IEEE TNSM, vol. 19, no. 1, 2022
**Stage:** Model classification (documentation only; no classifier is implemented yet)
**Date:** 2026-10-03

---

## 14. Decision classification legend (read this first)

Every statement in this document carries one of these labels. An implementation choice must never be read as something the paper states.

| Label | Meaning |
|---|---|
| `[PAPER]` | Explicitly stated in the paper |
| `[INFERENCE]` | Reasonable interpretation of paper evidence or of the library API; not stated by the paper |
| `[OUR DECISION]` | A choice we made because the paper does not determine it; not the authors' decision |
| `[UNRESOLVED]` | Cannot be determined from the paper, or deliberately left open |
| `[VERIFIED ENVIRONMENT]` | Confirmed by running a command in the project's actual environment (scikit-learn 1.9.0) |

---

## 1. Scope

This document records implementation decisions for the **model-classification stage** of the paper-based NIDS project: the five individual classifiers, the six ensemble classifiers, the Table III hyperparameters, and how they connect to feature selection and evaluation.

It is a documentation record only. It does not cover preprocessing, feature selection or evaluation code, and it authorizes no implementation. Our feature selection (EnFS) is a documented 8-method variant with a 5-of-8 rule; SFPR is intentionally not implemented because the paper does not give enough information to reproduce it.

---

## 2. The paper's five individual classifiers

`[PAPER]` Sec. I, Sec. IV-D, Fig. 1, Table III, Algorithm 1 lines 4-5.

| Paper term | Short name | Stage-1 use (individual) | Stage-2 reuse (ensemble) |
|---|---|---|---|
| Logistic regression | LR | Trained on training data, tested on testing data | Ens_LR |
| Decision tree | DT | same | Ens_DT |
| Naive Bayes | NB | same | Ens_NB (written "Ens-NB" in Table III) |
| Neural network | NN | same | Ens_NN |
| Support vector machine | SVM | same | Ens_SVM |

- `[PAPER]` Stage 1 trains these five on the training data using the selected feature subset; their test outputs form the prediction matrix. Stage 2 trains the ensemble classifiers on that prediction matrix plus the actual target.
- `[PAPER]` Random Forest, LASSO, LRL1 and RFE appear only as feature-selection methods, not as classifiers. The "RF" rows in Tables IV-VI are a feature set.
- `[INFERENCE]` scikit-learn classes for LR, DT and SVM (`LogisticRegression`, `DecisionTreeClassifier`, `SVC`) are inferred from the paper's statement that scikit-learn was used (Sec. V-A) and the Table III parameter names. The paper names none of them. This mapping has **not yet been approved**.

---

## 3. The paper's six ensemble classifiers

`[PAPER]` Sec. IV-D, Fig. 1, Table III. Terminology is preserved exactly as the paper uses it:

| Paper term | Short name |
|---|---|
| Ensemble majority voting | Ens_MV |
| Ensemble logistic regression | Ens_LR |
| Ensemble naive bayes | Ens_NB |
| Ensemble neural network | Ens_NN |
| Ensemble decision tree | Ens_DT |
| Ensemble support vector machine | Ens_SVM |

- `[PAPER]` Terms the paper uses: "ensemble", "ensemble classifiers", "two-stage classification", "prediction matrix", "Ensemble Supervised Framework", SupEnML (once written SupEnFS in Sec. V-D).
- `[PAPER]` The paper does **not** use the word "stacking" or "meta-learner" for its own method. It uses "bagging" and "boosting" only when describing other work.
- `[OUR DECISION]` In our own documentation we use the paper's terms. If we ever say the structure resembles stacking, that is **our interpretation**, not the paper's terminology.

---

## 4. Table III hyperparameters (exactly as stated)

`[PAPER]` Table III. Nothing below was added by us.

| Model | Values stated by the paper |
|---|---|
| LR | random_state=0, solver='lbfgs', multi_class='multinomial' |
| DT | default parameters |
| NB | alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None |
| NN | solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(5, 2), random_state=1 |
| SVM | C=1.0, kernel='rbf', degree=3, gamma='scale', coef0=0.0, shrinking=True, probability=True |
| Ens_MV | none |
| Ens_DT | default parameters |
| Ens-NB | alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None |
| Ens_LR | random_state=0, solver='lbfgs', multi_class='multinomial' |
| Ens_NN | solver='lbfgs', alpha=1e-5, novelty=True, hidden_layer_sizes=(5, 2), random_state=1 |
| Ens_SVM | C=1.0, kernel='rbf', degree=3, gamma='scale', coef0=0.0, shrinking=True, probability=True |

- `[PAPER]` Sec. IV-D says hyperparameters were tuned by grid search and "listed in our paper earlier [25]". The search space and scoring metric are not given.
- `[UNRESOLVED]` The paper does not state its scikit-learn version, nor any parameter not listed above (for example max_iter, DT settings, class_weight).
- `[UNRESOLVED]` Whether the Table III values differ by dataset. One set is shown.

---

## 5. Naive Bayes decision

- `[PAPER]` Table III gives alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None for NB and Ens-NB. The paper calls it only "Naive Bayes" and does **not** name `BernoulliNB`.
- `[VERIFIED ENVIRONMENT]` `inspect.signature(BernoulliNB.__init__)` in scikit-learn 1.9.0 returns `(self, *, alpha=1.0, force_alpha=True, binarize=0.0, fit_prior=True, class_prior=None)`.
- `[INFERENCE]` **BernoulliNB** is the chosen estimator **as an implementation inference**: it is the stock scikit-learn Naive Bayes class whose signature accepts all four Table III parameters, including `binarize`. This is a library-API inference, not a paper statement, and must never be described as paper-stated.
- `[PAPER]` / `[VERIFIED ENVIRONMENT]` `force_alpha=True` exists in 1.9.0. It is **not** specified by the paper. It is a scikit-learn library parameter/default and must not be attributed to the paper. Whether it is passed explicitly or left at the library default is `[UNRESOLVED]` until code is written, and will be documented separately.
- `[INFERENCE]` Consequence of `binarize=0.0` on MinMax-scaled input (`[PAPER]` Sec. IV-B states MinMax scaling to 0-1): each feature becomes 1 if its value is above 0.0 and 0 otherwise, so a scaled feature carries only "above the scaled minimum or not" and magnitude information is discarded. A test value below the training minimum maps to 0 if the scaler was fit on training data only. For Ens_NB the inputs are already 0/1 prediction columns, so `binarize=0.0` has no effect there.
- `[UNRESOLVED]` Whether the authors' NB actually ran on binarized scaled features, and whether their scaler was fit on training data only.

---

## 6. Neural network decision (contains RI-1: `novelty=True`)

- `[PAPER]` The paper calls the model "Neural network (NN)" and states, for NN: solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(5, 2), random_state=1. These four are paper-stated.
- `[INFERENCE]` **MLPClassifier** is the chosen estimator as an implementation inference. The paper does not name it.
- **RI-1** `[PAPER]` Table III also lists `novelty=True` for Ens_NN.
- `[VERIFIED ENVIRONMENT]` `MLPClassifier(novelty=True)` raises `TypeError: MLPClassifier.__init__() got an unexpected keyword argument 'novelty'` in scikit-learn 1.9.0.
- `[OUR DECISION]` Record `novelty=True` as: *"Paper-stated, but unsupported by MLPClassifier in the project's scikit-learn 1.9.0 environment; therefore not passed to the estimator."* It is not passed to the constructor, it is not silently removed from this record or from configuration notes, and no other estimator (for example `LocalOutlierFactor`) is substituted.
- `[UNRESOLVED]` What the authors' run did with this parameter. This is a paper reproducibility / API incompatibility.
- Consequence: Ens_NN would be configured with the same four valid values as NN.
- `[UNRESOLVED]` max_iter, activation and any other unlisted settings.

---

## 7. Logistic Regression compatibility issue (RI-2: `multi_class='multinomial'`)

- `[PAPER]` Table III specifies for LR and Ens_LR: random_state=0, solver='lbfgs', **multi_class='multinomial'**.
- `[VERIFIED ENVIRONMENT]` The project environment is scikit-learn 1.9.0. Running `LogisticRegression(random_state=0, solver='lbfgs', multi_class='multinomial')` raises `TypeError: LogisticRegression.__init__() got an unexpected keyword argument 'multi_class'`. This is a confirmed incompatibility.
- `[UNRESOLVED]` The paper does not state the scikit-learn version the authors used or how this parameter was handled.
- `[UNRESOLVED]` **Handling of `multi_class='multinomial'` is not finalized.** It must not be silently removed or replaced. No decision is made here about using the newer default behavior or any compatibility mechanism.
- `[PAPER]` random_state=0 and solver='lbfgs' remain paper-stated and are not affected by this finding.

---

## 7A. RI-3: 10-fold Cross-Validation

**Status: PARTIALLY RESOLVED.** Investigation only; nothing is implemented, and no unresolved item below has been turned into an implementation decision.

### Paper evidence

- `[PAPER]` The paper mentions cross-validation in exactly one place: Sec. IV-D "Model Classification", manuscript page 6. It says the authors performed "10-fold cross-validation during the model training time over a randomly divided dataset", and gives the purpose as avoiding overfitting.
- `[PAPER]` The sentence immediately before it says the hyperparameters of "these classifiers" were tuned by grid search (see RI-4, Section 7B). The sentence before that says the six ensemble classifiers were trained and tested. The sentence after it compares the eleven models.
- `[PAPER]` Algorithm 1 contains no cross-validation step. It evaluates individual models on `test_X` (line 23) and ensemble models on the held-out 30% (line 32).

### Established by the paper

- `[PAPER]` 10-fold cross-validation was performed; k = 10.
- `[PAPER]` It occurred "during the model training time", to avoid overfitting, over a "randomly divided dataset".

### Not established by the paper

- `[UNRESOLVED]` Scope: individual classifiers, ensemble classifiers, both, feature selection, or the final model.
- `[UNRESOLVED]` Which dataset was divided (training data, the prediction-matrix dataset, or another).
- `[UNRESOLVED]` KFold vs StratifiedKFold; shuffling mechanism; random seed; scoring metric; repetitions.
- `[UNRESOLVED]` Order relative to the 70/30 prediction-matrix split; whether it is run separately for each of the eleven feature sets.
- `[UNRESOLVED]` Relationship to grid search.
- `[UNRESOLVED]` Whether the numbers in Tables IV-VI are cross-validation averages or held-out-test results.

### Inferences (not paper facts)

- `[INFERENCE]` "These classifiers" in the preceding sentence most likely refers to the six ensemble classifiers because of adjacency. Table III covers both stages, so the scope could also be both.
- `[INFERENCE, weak]` The cross-validation may have been inside the grid search or a separate overfitting check. The text supports either reading.
- `[INFERENCE]` "Randomly divided" suggests random fold assignment, but not the mechanism, seed or stratification.
- `[INFERENCE]` The headline numbers probably come from held-out test partitions, because Algorithm 1 evaluates on them. The tables do not confirm this.

### Reproducibility impact

- `[UNRESOLVED]` The exact cross-validation procedure cannot be reproduced from the paper; every operational detail is missing.
- Table III gives final hyperparameter values and Algorithm 1 evaluates on held-out data, so the pipeline could follow them without cross-validation. Omitting it would skip a step the paper says it performed and would have to be documented as a deviation.
- Any cross-validation we add would be `[OUR DECISION]`, labelled as a deviation or addition. **No such decision has been made.**

### RI-3 decision table

| Item | Paper evidence | Finding | Classification | Implementation consequence |
|---|---|---|---|---|
| 10-fold CV | Sec. IV-D, p. 6, one sentence | Performed, k=10, during model training, to avoid overfitting | `[PAPER]` | Document as paper-stated; not implemented |
| CV scope | Sentence follows the ensemble-tuning sentence | Individual, ensemble, both, FS or final model not stated | `[UNRESOLVED]`; adjacency to ensembles `[INFERENCE]` | No scope assumed |
| CV vs 70/30 split, feature sets | Not mentioned | Order relative to the split and per-feature-set use not stated | `[UNRESOLVED]` | None assumed |
| Dataset divided | "randomly divided dataset" | Randomness stated; which dataset not | `[PAPER]` wording; `[UNRESOLVED]` dataset | None assumed |
| CV stratification | Not mentioned | KFold vs StratifiedKFold not stated | `[UNRESOLVED]` | No default adopted |
| CV shuffling | Only "randomly divided" | Shuffling not explicitly stated | `[UNRESOLVED]`; randomness `[INFERENCE]` | No default adopted |
| CV random seed | None; Table III `random_state` belongs to models | No CV seed given | `[UNRESOLVED]` | None assumed |
| CV scoring metric | Not mentioned | None given | `[UNRESOLVED]` | None assumed |
| CV repetitions | Not mentioned | None given | `[UNRESOLVED]` | None assumed |
| CV and grid search | Grid-search sentence precedes the CV sentence | Not stated whether combined | `[UNRESOLVED]` | None assumed |
| CV and final test set | Alg. 1 lines 23, 32 evaluate on test partitions; CV absent from Alg. 1 | Source of Tables IV-VI numbers not stated | `[PAPER]` algorithm; `[UNRESOLVED]` tables | No claim about reported numbers |
| Exact reproduction | See above | Not possible from the paper | `[UNRESOLVED]` | Any CV in our code is `[OUR DECISION]`; not decided |

---

## 7B. RI-4: Grid Search for Model Hyperparameters

**Status: PARTIALLY RESOLVED.** Investigation only. Nothing is implemented, and no unresolved item below has been turned into an implementation decision. Reference [25] was not accessed.

### Paper evidence

- `[PAPER]` Sec. IV-D, manuscript page 6: the authors tuned the hyperparameters of "these classifiers" "using a grid search algorithm to obtain the best valued hyper-parameters". The paper says the values are listed in the authors' earlier paper [25].
- `[PAPER]` The Table III caption describes it as the hyperparameter values used for the individual and ensemble classifiers. DT and Ens_DT are listed as "default parameters"; Ens_MV as "none".
- `[PAPER]` The reference list gives [25] as "A holistic approach for detecting DDoS attacks by using ensemble unsupervised machine learning" (Das, Venugopal, Shiva).
- `[PAPER]` Algorithm 1 contains no grid search. The word "GridSearchCV" does not appear in the paper.
- `[PAPER]` Grid search is also mentioned for feature-selection methods and feature counts (Sec. I contribution 1, Sec. IV-C). That is a different stage and is not covered by RI-4.

### Established by the paper

- `[PAPER]` A grid search was used to tune classifier hyperparameters.
- `[PAPER]` Table III gives a single value per parameter (no ranges), and gives each ensemble classifier the same values as its individual counterpart (Ens_NN additionally lists `novelty=True`; see RI-1).

### Not established by the paper

- `[UNRESOLVED]` Search space, scoring metric, selection criterion ("best valued" only).
- `[UNRESOLVED]` Whether cross-validation ran inside the grid search, fold count, seed, shuffling, stratification, train/validation split, refit behavior.
- `[UNRESOLVED]` The data the search ran on; whether it ran per dataset, per feature set or per stage.
- `[UNRESOLVED]` Which classifiers were searched (individual, ensemble, both).
- `[UNRESOLVED]` Provenance of Table III values: search output, defaults, or a selection from [25].
- `[UNRESOLVED]` Whether grid search and the 10-fold cross-validation (RI-3) are the same procedure.

### Inferences (not paper facts)

- `[INFERENCE]` "These classifiers" most likely means the six ensemble classifiers (adjacency). Ens_MV has no hyperparameters, so it cannot have been searched. Table III covers both stages, so the scope could be both.
- `[INFERENCE]` The identical values across individual/ensemble pairs suggest sharing or reuse rather than a per-model search; the paper does not say.
- `[INFERENCE]` Table III records final values; it is not a search space.
- `[INFERENCE, low confidence]` [25] concerns unsupervised models while this paper's classifiers are supervised; this may relate to the unsupported `novelty=True`. [25] was not checked.

### Reproducibility impact

- `[UNRESOLVED]` The grid search cannot be reproduced from this paper: no grid, metric, folds, seed or data scope.
- Table III supplies final values, so the pipeline need not run a search to obtain them. Skipping a search would deviate from the described procedure and must be documented. Any search we add would be `[OUR DECISION]`, labelled as ours. **No such decision has been made.**

### RI-4 decision table

| Item | Paper evidence | Finding | Classification | Implementation consequence |
|---|---|---|---|---|
| Grid search existence | Sec. IV-D, p. 6, one sentence | Hyperparameters tuned by "a grid search algorithm" | `[PAPER]` | Document as paper-stated; not implemented |
| Grid search scope | Sentence follows the ensemble-classifier sentence; Ens_MV has "none" | "These classifiers" not defined; ensembles likely, both possible | `[UNRESOLVED]`; ensembles `[INFERENCE]` | No scope assumed |
| Search space | Table III lists single values | No grid given | `[UNRESOLVED]` | None invented |
| Selected parameters | Table III caption says "used"; text points to [25] | Final-value record; unclear whether it is the search output | `[PAPER]` values; `[UNRESOLVED]` provenance | Use Table III values as stated, except those flagged RI-1 and RI-2; do not call them tuned results |
| Scoring metric | Not mentioned | None given | `[UNRESOLVED]` | None assumed |
| CV relationship | RI-3: adjacency only | Not stated | `[UNRESOLVED]` | Do not treat 10-fold CV as grid-search CV |
| CV fold count | Not mentioned | None given | `[UNRESOLVED]` | None assumed |
| Random seed | Table III `random_state` belongs to models | No grid-search seed | `[UNRESOLVED]` | None assumed |
| Stratification/shuffling | Not mentioned | None given | `[UNRESOLVED]` | None assumed |
| Selection criterion | "best valued" only | Metric and rule not stated | `[UNRESOLVED]` | None assumed |
| Reference [25] | Sec. IV-D; reference list | Values "listed in" an earlier unsupervised-ensemble paper | `[PAPER]` pointer; content `[UNRESOLVED]` | Not accessed; consult only if requested |
| Exact reproducibility | See above | Not possible from this paper | `[UNRESOLVED]` | Any search we add is `[OUR DECISION]`; not decided |

---

## 8. Ens_MV

- `[PAPER]` Ens_MV is named in Sec. IV-D, drawn in the "Ensemble Classifiers" box in Fig. 1, and listed in Table III with hyperparameters "none".
- `[PAPER]` The paper does **not** specify the exact voting rule, whether voting uses hard labels or probabilities, or tie handling. Algorithm 1 (line 5) lists only LR, DT, NB, NN, SVM as ensemble models and has no MV entry. The "majority voting" the paper does define is for feature selection (Sec. IV-C), not Ens_MV.
- `[INFERENCE]` Ens_MV's inputs are the five stage-1 prediction columns (LR, DT, NB, NN, SVM): the prediction matrix has five columns (Sec. IV-D, Alg. 1) and Fig. 1 places Ens_MV among the ensemble classifiers. The paper does not state this explicitly for Ens_MV.
- `[OUR DECISION]` Ens_MV is **unweighted hard-label majority voting across the five individual-classifier prediction columns** (LR, DT, NB, NN, SVM predictions). This is our implementation decision, **not** a paper statement, and must not be claimed as the authors' rule.
- `[OUR DECISION]` Probability/score voting is not introduced, because the paper provides no evidence for it. The `probability=True` setting appears only in the SVM rows of Table III.
- `[UNRESOLVED]` Tie handling at the paper level. (With five 0/1 labels and an unweighted count a tie cannot occur; that is a property of our chosen rule, not a paper statement.)
- `[UNRESOLVED]` Ens_MV evaluation details: whether it is scored on the 30% subset and how it sits in the 70/30 split.

---

## 9. Two-stage prediction flow

`[PAPER]` Sec. IV-D, Fig. 1, Algorithm 1 lines 21-34:

```text
Training data
      |
5 individual classifiers (LR, DT, NB, NN, SVM)
      |
Testing data
      |
5 predictions
      |
Prediction matrix  +  Actual target (label from testing data)
      |
70/30 split
      |
6 ensemble classifiers (Ens_MV, Ens_LR, Ens_NB, Ens_NN, Ens_DT, Ens_SVM)
      |
Ensemble evaluation
```

- `[PAPER]` The paper describes this as two-stage classification. Individual metrics are computed on the test set (Alg. 1 line 23); ensemble metrics are computed on the 30% portion (Alg. 1 line 32).
- `[OUR DECISION]` We do not call this architecture "stacking". Any such comparison is **our interpretation**, not the paper's terminology.
- `[UNRESOLVED]` 70/30 split details: seed, shuffling, stratification.

---

## 10. Classification labels

- `[PAPER]` The task is binary. Sec. IV-D describes prediction-matrix values as "e.g; 1 for anomalous, 0 for benign", and Fig. 1 shows 1/0 values. Table II counts "Benign" and "Attack".
- Working convention, where supported by that description: `0 = benign`, `1 = anomalous/attack`.
- `[PAPER]` The "e.g." means this encoding is given as an example. We do not claim more than this.

---

## 11. Evaluation

- `[PAPER]` Metrics (Sec. V-C, Tables IV-VI, VIII): Accuracy, Precision, Recall (also called TPR, sensitivity), FPR, F1-score, ROC-AUC (ROC curves in Figs. 4-6), and elapsed time (Elp_time in the tables; the text calls it training time).
- `[PAPER]` Tables IV, V, VI report the best classifier per feature set for NSL-KDD, UNSW-NB15 and CICIDS2017. Table VII compares accuracy with other published methods. Table VIII reports verification-set results.
- `[PAPER]` Best models are identified by analyzing F1-score, FPR and training time (Sec. V-D). **No combining formula is given, and none is invented here.**
- `[UNRESOLVED]` The printed F1 formula (2TP/(2TN+FP+FN)) conflicts with the paper's own description "harmonic average of precision and recall". The metric definitions also still say "DDoS".
- `[UNRESOLVED]` Whether ROC-AUC is computed from labels or scores. The ROC legends in Figs. 4(b), 5(b) and 6(b) list ten models and no Ens_MV, although the text says "all 11 models".

---

## 12. Feature-selection relationship

- `[PAPER]` Feature selection is fitted on the training data (Alg. 1 line 12). Selected features are used to train the individual models and evaluate them on the test data (Alg. 1 lines 22-23).
- `[PAPER]` Eleven feature sets are discussed per dataset: nine from the individual FS methods, one from EnFS, and the full feature set (Sec. V-D).
- `[PAPER]` Each feature set is evaluated with 5 individual + 6 ensemble models = 11 models, giving **121 model evaluations per dataset**.
- `[PAPER]` Feature counts considered in the text: 5, 10, 15, 20, 25, 30 and full (Sec. IV-C). The paper says only that k=20 was best "in most of the cases"; it is not hard-coded.
- **Known discrepancy, recorded and not resolved:** Algorithm 1 trains the classifiers only on the EnFS feature set (`en_k_feature`) and loops over k = [5, 10, 15, 20, 25, 30] without "full", while the text evaluates all eleven feature sets including the full set. Algorithm 1 also omits Ens_MV from its ensemble list, and its threshold `len(fs)/2` differs from the prose "more than half" when the number of methods is even (8 in our variant).
- `[OUR DECISION]` Our EnFS is the documented 8-method variant with a 5-of-8 rule, not claimed to be the paper's exact implementation.

---

## 13. Items intentionally not resolved yet

No assumptions are made for these; each needs its own decision.

- `[UNRESOLVED]` LR `multi_class='multinomial'` compatibility (Section 7).
- `[UNRESOLVED]` Ens_NN `novelty=True` (Section 6): not applied; authors' behavior unknown.
- `[UNRESOLVED]` Exact NB class: the paper does not name it; BernoulliNB is an inference only (Section 5).
- `[UNRESOLVED]` scikit-learn classes for LR, DT, SVM: inferences not yet approved.
- `[UNRESOLVED]` RI-3, 10-fold cross-validation (Section 7A): scope, dataset divided, order relative to the 70/30 split, per-feature-set use, KFold vs StratifiedKFold, shuffling, seed, scoring metric, repetitions, relationship to grid search, and whether Tables IV-VI are CV averages or held-out-test results.
- `[UNRESOLVED]` RI-4, grid search (Section 7B): scope, search space, scoring metric, selection criterion, CV relationship and fold count, seed, shuffling/stratification, data scope, provenance of Table III values, and the content of reference [25] (not accessed).
- `[UNRESOLVED]` Random seeds where unspecified (DT, SVM, the 70/30 split, CV).
- `[UNRESOLVED]` Shuffling.
- `[UNRESOLVED]` Stratification.
- `[UNRESOLVED]` 70/30 split implementation details.
- `[UNRESOLVED]` The exact Ens_MV rule in the paper (our rule is `[OUR DECISION]`).
- `[UNRESOLVED]` Ens_MV evaluation details and tie handling at paper level.
- `[UNRESOLVED]` k-selection criterion, and which k each row of Tables IV-VI used.
- `[UNRESOLVED]` Whether Table III parameters vary by dataset.
- `[UNRESOLVED]` Best-model selection rule (F1, FPR and time are named without a combination rule).
- `[UNRESOLVED]` Verification-set implementation (construction of the 1000 instances and passage through both stages).
- `[UNRESOLVED]` Exact reproduction of the paper's reported results. This is not claimed; reasons include unknown seeds, unspecified dataset subsampling, and the items above.
- `[UNRESOLVED]` Unpublished/custom encoding details: the paper says non-numeric data was converted "using our algorithm" without publishing it.
- `[UNRESOLVED]` SFPR reproducibility: SFPR is not reproducible from the paper and is not implemented. The paper's nine-method EnFS and its feature sets therefore cannot be matched exactly, which affects every model-stage comparison.
- `[UNRESOLVED]` Algorithm 1 vs. text discrepancy (Section 12).
- `[UNRESOLVED]` Comparability: individual models are scored on the full test set, ensembles on the 30% split.

---

## 15. Final decision table

| Item | Paper evidence | Finding | Classification | Implementation status |
|---|---|---|---|---|
| LR | Table III: random_state=0, solver='lbfgs', multi_class='multinomial' | Class name not stated; `LogisticRegression` is the inferred class | `[INFERENCE]` | Not implemented; class mapping not yet approved |
| `multi_class` | Table III (LR, Ens_LR) | Rejected by `LogisticRegression` in scikit-learn 1.9.0 (TypeError) | `[PAPER]` + `[VERIFIED ENVIRONMENT]` + `[UNRESOLVED]` | Handling not decided; must not be silently removed or replaced |
| DT | Table III: "default parameters" | Class not named; `DecisionTreeClassifier` is the inferred class; no explicit parameters | `[INFERENCE]` | Not implemented; class mapping not yet approved |
| NB | Table III: alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None | `BernoulliNB` accepts all four; class not named | `[INFERENCE]` | Decided as inference; not implemented |
| NB `force_alpha` | Not in the paper | Library parameter/default in 1.9.0 | `[VERIFIED ENVIRONMENT]` (not `[PAPER]`) | Not attributed to the paper; handling documented separately later |
| NN | Table III: solver, alpha, hidden_layer_sizes, random_state | The four values are paper-stated; `MLPClassifier` inferred | `[PAPER]` values, `[INFERENCE]` class | Decided; not implemented |
| `novelty` | Table III (Ens_NN only) | `MLPClassifier` rejects it in 1.9.0 (TypeError) | `[PAPER]` + `[VERIFIED ENVIRONMENT]` | Not passed; recorded as incompatibility; no substitute estimator |
| SVM | Table III: C, kernel, degree, gamma, coef0, shrinking, probability | Class not named; `SVC` is the inferred class | `[PAPER]` values, `[INFERENCE]` class | Not implemented; class mapping not yet approved |
| Ens_MV | Named in Sec. IV-D, Fig. 1, Table III ("none") | Voting rule, hard/soft and ties unspecified | `[UNRESOLVED]` (paper) | Our rule: unweighted hard-label majority over the five columns |
| Ens_MV adopted rule | Not in the paper | Unweighted hard-label majority; no probability voting | `[OUR DECISION]` | Decided; not implemented |
| 70/30 split | Sec. IV-D, Fig. 1, Alg. 1 line 29 | Ratio stated; seed, shuffle, stratification not | `[PAPER]` ratio; `[UNRESOLVED]` details | Not implemented |
| Prediction matrix | Sec. IV-D, Fig. 1, Alg. 1 lines 6-7, 25-28 | Five 0/1 prediction columns plus the actual target | `[PAPER]` | Not implemented |
| 10-fold CV (RI-3) | Sec. IV-D, p. 6: performed during model training over a "randomly divided dataset" | k=10 and purpose stated; scope, dataset, split relationship, stratification, shuffling, seed, metric, repetitions unspecified | `[PAPER]` existence/k; `[UNRESOLVED]` details | Not implemented; no procedure adopted; see Section 7A |
| CV vs grid search and test set (RI-3) | Grid-search sentence precedes CV sentence; Alg. 1 evaluates on test partitions and has no CV step | Relationship to grid search not stated; source of Tables IV-VI numbers not stated | `[UNRESOLVED]` | None assumed |
| Grid search (RI-4) | Sec. IV-D, p. 6: tuned "using a grid search algorithm"; values "listed in" [25]; Table III caption | Existence stated; scope, search space, metric, CV relationship, seed, selection criterion unspecified | `[PAPER]` existence; `[UNRESOLVED]` details | Not implemented; no search adopted; see Section 7B |
| Table III provenance (RI-4) | Table III gives single values; DT/Ens_DT "default parameters" | Unclear whether values are search output, defaults or selected from [25] | `[PAPER]` values; `[UNRESOLVED]` provenance | Use as stated except RI-1 and RI-2; do not call them tuned results |
| Ens_LR, Ens_NB, Ens_NN, Ens_DT, Ens_SVM | Table III; Sec. IV-D | Same parameters as their stage-1 counterparts (except `novelty`) | `[PAPER]` | Not implemented |
| Evaluation metrics | Sec. V-C; Tables IV-VI, VIII | Accuracy, Precision, Recall, FPR, F1, ROC-AUC, elapsed time; no best-model formula | `[PAPER]`; formula `[UNRESOLVED]` | Not implemented |
| Environment | Not in the paper | scikit-learn 1.9.0 in `D:\network_intrusion_detection` | `[VERIFIED ENVIRONMENT]` | Recorded |
