"""Adapters wiring the model-stage pipeline to the project's EXISTING, tested code.

Nothing here re-implements preprocessing or feature selection.
"""
from __future__ import annotations

from pathlib import Path

from src.feature_selection.enfs import EnsembleFeatureSelector
from src.feature_selection.methods.anova import ANOVASelector
from src.feature_selection.methods.chi_squared import ChiSquaredSelector
from src.feature_selection.methods.lasso import LassoSelector
from src.feature_selection.methods.logistic_l1 import LogisticL1Selector
from src.feature_selection.methods.mutual_information import MutualInformationSelector
from src.feature_selection.methods.pearson import PearsonCorrelationSelector
from src.feature_selection.methods.random_forest import RandomForestSelector
from src.feature_selection.methods.rfe import RFESelector
from src.preprocessing.cicids2017_cleaner import CICIDS2017Cleaner

# src/pipeline/adapters.py -> parents[2] is the project root, independent of the caller's cwd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"

LABEL_COLUMN = "Label_binary"            # BENIGN = 0, attack = 1
NON_FEATURE_COLUMNS = ("Label_original",)  # must never be used as a model feature


def load_cicids2017_frame(balance: bool = False):
    """
    Load, clean, and encode the CICIDS2017 dataset.

    Parameters
    ----------
    balance : bool, default=False
        If True, apply the existing BaseCleaner.balance() method
        to balance the cleaned frame on Label_binary before the
        pipeline applies --max-rows and performs the 75/25 split.

    Returns
    -------
    tuple
        (DataFrame, label_column)
    """

    cleaner = CICIDS2017Cleaner(str(RAW_DATA_DIR))
    df = cleaner.run_all()

    if LABEL_COLUMN not in df.columns:
        raise KeyError(f"{LABEL_COLUMN!r} missing from the cleaned frame")

    if balance:
        df = cleaner.balance(df, LABEL_COLUMN)

    return df, LABEL_COLUMN

def get_feature_selectors():
    """Return (selectors, enfs) built from the existing implementations.

    The eight selector instances are created ONCE; the dict and the 5-of-8 EnsembleFeatureSelector
    share them (in the verified EnFS order), so EnFS never uses a different set of selectors.
    Each exposes select(X, y, k) -> list[str] and must be given training data only.
    """
    anova, chi2, lasso, lrl1 = ANOVASelector(), ChiSquaredSelector(), LassoSelector(), LogisticL1Selector()
    rf, rfe, pearson, mutinfo = (
        RandomForestSelector(), RFESelector(), PearsonCorrelationSelector(), MutualInformationSelector(),
    )
    selectors = {
        "ANOVA": anova,
        "Chi2": chi2,
        "LASSO": lasso,
        "LRL1": lrl1,
        "RF": rf,
        "RFE": rfe,
        "Pearson": pearson,
        "MutInfo": mutinfo,
    }
    enfs = EnsembleFeatureSelector([anova, chi2, lasso, lrl1, rf, rfe, pearson, mutinfo])
    return selectors, enfs