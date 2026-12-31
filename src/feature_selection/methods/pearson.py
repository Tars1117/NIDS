"""
pearson.py

Pearson Correlation feature selection method.

PAPER BASIS:
Das et al. 2022 (Section IV-C) explicitly names "Pearson Correlation"
as one of the nine feature-selection methods in their EnFS approach.
The paper does NOT specify whether signed or absolute correlation is
used, how non-finite (undefined) correlations should be handled, or
any tie-breaking rule - these are all this project's own implementation
decisions, documented below.

IMPLEMENTATION DECISION (not paper-specified):
Uses the ABSOLUTE VALUE of each feature's Pearson correlation with the
binary target as its importance score. Both a strong positive and a
strong negative linear relationship indicate association with the
target; ranking by signed correlation alone would incorrectly treat a
strongly negatively-correlated feature as unimportant. Higher absolute
correlation = higher rank = selected first.

COMPUTATION:
Uses pandas.Series.corr() (Pearson, pandas' default method) between
each feature column and y. No sklearn estimator, no other FS criterion
(ANOVA/chi-squared/mutual information/etc.) is used here - this
selector is specifically and only Pearson correlation.

EDGE CASE HANDLING (implementation decision, not paper-specified):
A constant feature (zero variance) or a constant target produces a
mathematically undefined Pearson correlation (the formula's denominator
is zero). Rather than calling pandas'/NumPy's correlation computation
on such a column and letting it internally perform a 0/0 division
(which emits a RuntimeWarning: "invalid value encountered in divide"
and still yields NaN), this selector EXPLICITLY CHECKS each column's
(and the target's) standard deviation FIRST. If either side of the
pair has zero (or non-finite) standard deviation, the correlation is
set directly to NaN WITHOUT invoking .corr() at all - the mathematical
result is identical (undefined -> NaN), but no warning is produced,
since the undefined division is never actually attempted. This is a
narrowly-scoped precondition check, not a suppression of warnings, and
it changes no ranking outcome.

Any non-finite correlation (NaN, or in principle +/-inf) is treated as
the LOWEST possible rank - consistent with the non-finite-handling
pattern already used by ANOVASelector, ChiSquaredSelector, and
RandomForestSelector in this project.

Ties (including the natural case of two features with exactly equal
absolute correlation, e.g. perfectly positively- and perfectly
negatively-correlated features both having |correlation| = 1.0, and
the case of multiple non-finite correlations) are broken
deterministically using original column order (earlier column in X
wins the tie). No randomness is introduced anywhere in this module.

SCALING / NUMERIC INPUT ASSUMPTION:
This selector assumes X already contains only numeric, preprocessed
feature columns (this project's pipeline uses MinMaxScaler upstream).
Pearson correlation is mathematically invariant to positive linear
rescaling, so scaling does not change the ranking in principle - but
no scaling is performed here regardless, consistent with every other
selector in this project. No encoding of non-numeric columns is
performed; a non-numeric column would surface as a natural
pandas/type error during correlation calculation rather than being
silently handled.
"""

import numpy as np
import pandas as pd

from src.feature_selection.base_selector import BaseSelector


class PearsonCorrelationSelector(BaseSelector):
    """
    Feature selector using the absolute value of each feature's Pearson
    correlation with the binary target.

    Named in Das et al. 2022, Section IV-C, as one of the nine
    feature-selection methods. Implementation details below (absolute
    value, non-finite handling via explicit zero-variance precondition
    checks, and tie-breaking) are this project's own decisions, not
    paper-specified.
    """

    def __init__(self):
        super().__init__(method_name="Pearson Correlation")

    def select(self, X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
        """
        Select the top-k features by descending absolute Pearson
        correlation with y.

        See module docstring for the explicit zero-variance precondition
        check (which avoids RuntimeWarnings while preserving identical
        NaN/non-finite results) and tie-breaking rules.
        """
        self._validate_inputs(X, y, k)

        column_names = list(X.columns)
        abs_correlations = np.empty(len(column_names), dtype=float)

        y_std = y.std()
        target_is_constant = (not np.isfinite(y_std)) or y_std == 0

        for i, col in enumerate(column_names):
            if target_is_constant:
                # Correlation is undefined for every feature when the
                # target itself has zero variance - skip .corr() entirely.
                abs_correlations[i] = np.nan
                continue

            col_std = X[col].std()
            if (not np.isfinite(col_std)) or col_std == 0:
                # Constant feature -> correlation undefined -> skip
                # .corr() entirely, avoiding the internal 0/0 division.
                abs_correlations[i] = np.nan
            else:
                abs_correlations[i] = abs(X[col].corr(y))

        # Non-finite correlations (NaN, from the explicit checks above)
        # are deterministically treated as the lowest possible rank.
        rank_keys = np.where(
            np.isfinite(abs_correlations), abs_correlations, -np.inf
        )

        # Deterministic ranking: primary key = descending rank_key,
        # tie-break = ascending original column index (earlier column
        # wins ties). No randomness anywhere in this sort.
        ranked_indices = sorted(
            range(len(column_names)),
            key=lambda i: (-rank_keys[i], i),
        )

        top_k_indices = ranked_indices[:k]
        selected_features = [column_names[i] for i in top_k_indices]

        return selected_features