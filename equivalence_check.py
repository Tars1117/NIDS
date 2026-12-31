"""Before/after regression check for the performance patch. SYNTHETIC data and stand-in selectors only:
it never touches CICIDS2017. It runs your REAL run_experiment / split / models / metrics code and writes
the results (without timing columns) so you can prove they are identical before and after the patch.

Run from the project root, once BEFORE applying the patch and once AFTER:
    python equivalence_check.py before
    python equivalence_check.py after
then:  fc before_metrics.csv after_metrics.csv   and   fc before_featuresets.json after_featuresets.json
(no output other than 'no differences encountered' means identical)."""
import json, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))
import pandas as pd
from sklearn.datasets import make_classification

from src.pipeline.experiment import run_experiment
from src.pipeline.two_stage import TwoStageConfig


class Sel:                                   # stand-in selector object exposing select(X, y, k)
    def __init__(self, off): self.off = off
    def select(self, X, y, k):
        c = list(X.columns); return [c[(self.off + i) % len(c)] for i in range(k)]

class FakeEnFS:                              # votes over the SAME selector instances, like the real EnFS
    def __init__(self, sels): self.sels = sels
    def select(self, X, y, k):
        v = {}
        for s in self.sels:
            for f in s.select(X, y, k): v[f] = v.get(f, 0) + 1
        return [f for f in X.columns if v.get(f, 0) >= 3]

prefix = sys.argv[1] if len(sys.argv) > 1 else "run"
X, y = make_classification(n_samples=600, n_features=8, n_informative=5, class_sep=1.5, random_state=3)
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]); df["label"] = y
sels = [Sel(i) for i in range(4)]
out = run_experiment(df, "label", {f"S{i}": s for i, s in enumerate(sels)}, FakeEnFS(sels), 5,
                     TwoStageConfig(svm_max_train_samples=150))
cols = ["feature_set", "model", "eval_set", "n_eval", "n_train", "accuracy", "precision", "recall", "f1",
        "fpr", "roc_auc", "tp", "fp", "tn", "fn"]
out.metrics[cols].to_csv(f"{prefix}_metrics.csv", index=False)
Path(f"{prefix}_featuresets.json").write_text(json.dumps(out.feature_sets, indent=1))
print(f"wrote {prefix}_metrics.csv ({len(out.metrics)} rows) and {prefix}_featuresets.json; "
      f"best = {out.best_overall['feature_set']} / {out.best_overall['model']}")