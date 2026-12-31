"""
enfs.py

Ensemble Feature Selection (EnFS) - combines multiple individual
feature-selection methods via majority voting.

PAPER-SUPPORTED FACTS:
Das et al. 2022 (Section IV-C) names their ensemble technique "EnFS"
and describes it as majority voting among individual feature-selection
methods: "Ensemble feature selection is a process of identifying the
best feature subset based on the majority voting technique... we rank
the features according to majority voting where more than half of the
FS methods select the features." The paper uses NINE methods with a
5-of-9 threshold, and evaluates candidate feature counts 5/10/15/20/
25/30/full (Section IV-C, Section V-D).

PROJECT IMPLEMENTATION DECISIONS (NOT the paper's exact specification):
The paper's ninth method, "SFPR," was investigated extensively and
found to be insufficiently defined in the paper (no formula, acronym
expansion, procedure, or reproducible parameters - see this project's
SFPR investigation notes) and is therefore NOT implemented. This
project instead implements an explicitly documented 8-METHOD
REPRODUCIBLE EnFS VARIANT using: ANOVA, Chi-Squared, LASSO, Logistic
Regression L1, Random Forest, RFE, Pearson Correlation, and Mutual
Information - in that fixed logical order. Consequently:
  - Majority threshold = 5 of 8 votes (NOT the paper's 5-of-9; adjusted
    for this project's 8-method variant).
  - Candidate feature counts (5/10/15/20/25/30/full) are paper-aligned,
    but this implementation does NOT assume or hard-code 20 as optimal
    - the caller specifies k explicitly for each run.
  - The exact final-ranking tie-break (vote count descending, then
    original DataFrame column order) is this project's own
    deterministic choice - the paper does not specify tie-breaking.
  - The fallback behavior when fewer than k features reach the 5-vote
    majority threshold (fill remaining positions with the
    next-highest-vote features) is this project's own documented
    decision - the paper's own EnFS set sizes (e.g. 20/43 for NSL-KDD)
    emerge naturally from the threshold and are NOT forced to a target
    count, unlike this implementation's select(X, y, k), which always
    returns exactly k features by design (a deliberate, documented
    deviation made so this EnFS component has a well-defined contract
    usable by later pipeline stages).

VOTING RULE (this project's implementation):
For a requested k, each of the 8 selectors independently returns its
own top-k features (selector.select(X, y, k)). A feature receives one
vote per selector whose top-k list includes it. Final ranking: higher
vote count first; ties broken by original DataFrame column order
(earlier column wins). The returned list is the top k features under
this ranking.

NOTE ON THE "MAJORITY-FIRST, THEN FALLBACK" WORDING: mathematically,
ranking ALL features once by (votes descending, column order) and
taking the top k is equivalent to "first include every feature with
>=5 votes, then fill remaining positions with the next-highest vote
counts" - a feature with >=5 votes can never rank behind one with <5
votes under a pure descending-vote sort. This implementation therefore
uses one single, simple sort rather than two separate phases, while
still satisfying that exact behavior.

PERFORMANCE NOTE: each call to select() re-runs all 8 selectors for
the given k. No caching/memoization or multiprocessing is implemented
in this first version, per the project's preference for a simple,
understandable implementation over premature optimization - caching
across different k values can be added later if profiling shows it is
genuinely needed.
"""

from typing import Union

import numpy as np
import pandas as pd

from src.feature_selection.base_selector import BaseSelector


class EnsembleFeatureSelector(BaseSelector):
    """
    Combines 8 individual feature-selection methods via majority
    voting, per this project's documented 8-method EnFS variant.
    See module docstring for what is paper-supported versus this
    project's own implementation decision.
    """

    EXPECTED_SELECTOR_COUNT = 8
    MAJORITY_THRESHOLD = 5

    # Reference list of candidate feature counts the paper evaluates
    # (Section IV-C) - informational only. select() does NOT assume or
    # default to any of these; the caller must always pass an explicit k.
    CANDIDATE_K_VALUES = (5, 10, 15, 20, 25, 30)
    FULL = "full"

    def __init__(self, selectors: list[BaseSelector]):
        super().__init__(method_name="EnFS")

        if len(selectors) != self.EXPECTED_SELECTOR_COUNT:
            raise ValueError(
                f"EnsembleFeatureSelector requires exactly "
                f"{self.EXPECTED_SELECTOR_COUNT} selectors (this "
                f"project's documented 8-method reproducible EnFS "
                f"variant - see module docstring). Got "
                f"{len(selectors)}."
            )

        self.selectors = list(selectors)

    def resolve_k(self, k: Union[int, str], n_available_features: int) -> int:
        """
        Resolves k to a concrete integer. Accepts either a positive
        integer, or the string "full" (case-insensitive) meaning "use
        all available features" - supporting the paper's "full set"
        candidate option (Section IV-C) without the caller needing to
        know the exact column count in advance.
        """
        if isinstance(k, str):
            if k.strip().lower() == self.FULL:
                return n_available_features
            raise ValueError(
                f"String k must be exactly '{self.FULL}' (case-"
                f"insensitive). Got {k!r}."
            )
        return k

    def _validate_X_and_y_types(self, X, y) -> None:
        """
        Validates ONLY that X is a DataFrame and y is a Series, BEFORE
        anything (including resolve_k) touches DataFrame-specific
        attributes like X.shape. The full validation (row counts, k
        bounds, etc.) still happens afterward via self._validate_inputs(),
        once k has been resolved to a concrete integer - this method
        exists solely to guarantee type-checking happens first.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(X)}")
        if not isinstance(y, pd.Series):
            raise TypeError(f"y must be a pandas Series, got {type(y)}")

    def select(self, X: pd.DataFrame, y: pd.Series, k: Union[int, str]) -> list[str]:
        """
        Run all 8 selectors at the given k, tally votes, and return the
        top-k feature names by (vote count descending, original column
        order ascending). See module docstring for the exact voting
        rule and the majority-vs-fallback equivalence.
        """
        self._validate_X_and_y_types(X, y)
        resolved_k = self.resolve_k(k, n_available_features=X.shape[1])
        self._validate_inputs(X, y, resolved_k)

        vote_counts, _per_method_selected = self._compute_votes(X, y, resolved_k)
        ranked_features = self._rank_by_votes(vote_counts, list(X.columns))

        return ranked_features[:resolved_k]

    def get_vote_details(self, X: pd.DataFrame, y: pd.Series, k: Union[int, str]) -> dict:
        """
        Same computation as select(), but returns full inspectable
        detail rather than just the final feature list. Useful for
        understanding/debugging which methods voted for which features.

        Returns a dict with:
            "vote_counts": {feature_name: int} for every feature in X
            "per_method_selected": {selector.method_name: [feature_name, ...]}
            "majority_features": [feature_name, ...] with votes >= MAJORITY_THRESHOLD,
                                  in the same (votes desc, column order) rank order
            "final_selection": the same list select() would return for this k
        """
        self._validate_X_and_y_types(X, y)
        resolved_k = self.resolve_k(k, n_available_features=X.shape[1])
        self._validate_inputs(X, y, resolved_k)

        vote_counts, per_method_selected = self._compute_votes(X, y, resolved_k)
        ranked_features = self._rank_by_votes(vote_counts, list(X.columns))

        majority_features = [
            name for name in ranked_features
            if vote_counts[name] >= self.MAJORITY_THRESHOLD
        ]

        return {
            "vote_counts": vote_counts,
            "per_method_selected": per_method_selected,
            "majority_features": majority_features,
            "final_selection": ranked_features[:resolved_k],
        }

    def _compute_votes(
        self, X: pd.DataFrame, y: pd.Series, k: int
    ) -> tuple[dict, dict]:
        """
        Runs each of the 8 selectors with the SAME X, y, and k, and
        tallies one vote per feature per selector whose top-k list
        includes that feature.
        """
        vote_counts = {column: 0 for column in X.columns}
        per_method_selected = {}

        for selector in self.selectors:
            selected = selector.select(X, y, k)
            per_method_selected[selector.method_name] = selected
            for feature_name in selected:
                vote_counts[feature_name] += 1

        return vote_counts, per_method_selected

    def _rank_by_votes(self, vote_counts: dict, column_order: list[str]) -> list[str]:
        """
        Deterministic ranking: primary key = descending vote count,
        tie-break = ascending original column index. No randomness, no
        reliance on dict/set iteration order - column_order (a list,
        not a set) governs the tie-break explicitly.
        """
        index_of = {name: i for i, name in enumerate(column_order)}

        ranked = sorted(
            column_order,
            key=lambda name: (-vote_counts[name], index_of[name]),
        )
        return ranked