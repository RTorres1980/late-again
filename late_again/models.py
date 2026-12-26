"""Two simple rules and two trained models, all behind the same score(X) interface."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import CATEGORY_FEATURES, FEATURES, NUMERIC_FEATURES

SEED = 7


class LastYearRule:
    """The one-line rule: late last year, so late next year."""

    def fit(self, X, y):
        self.rates_ = {k: float(np.mean(y[X["late_now"].values == k])) for k in (0, 1)}
        return self

    def score(self, X):
        return X["late_now"].map(self.rates_).to_numpy(float)


class TwoYearRule:
    """The same rule with a longer memory: how often plans with this two-year record were late."""

    def _key(self, X):
        return X["late_now"] * 2 + X["late_before"]

    def fit(self, X, y):
        self.base_ = float(np.mean(y))
        self.rates_ = pd.Series(np.asarray(y)).groupby(self._key(X).values).mean().to_dict()
        return self

    def score(self, X):
        return self._key(X).map(self.rates_).fillna(self.base_).to_numpy(float)


class Trained:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def fit(self, X, y):
        self.pipeline.fit(X[FEATURES], y)
        return self

    def score(self, X):
        return self.pipeline.predict_proba(X[FEATURES])[:, 1]


def logistic(C=0.1):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), CATEGORY_FEATURES),
    ])
    return Trained(make_pipeline(prep, LogisticRegression(C=C, max_iter=2000)))


def boosting(learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, max_iter=200):
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORY_FEATURES),
        ("num", "passthrough", NUMERIC_FEATURES),
    ])
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization, max_iter=max_iter, early_stopping=False,
        categorical_features=[0, 1], random_state=SEED)
    return Trained(make_pipeline(prep, model))


BUILDERS = {"last-year rule": LastYearRule, "two-year rule": TwoYearRule,
            "logistic regression": logistic, "gradient boosting": boosting}

# Small, fixed search. Settings are chosen on the validation year, never on the test year.
GRID = {
    "last-year rule": [{}],
    "two-year rule": [{}],
    "logistic regression": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "gradient boosting": [
        {"learning_rate": lr, "max_leaf_nodes": n, "min_samples_leaf": m, "max_iter": it}
        for lr, it in ((0.03, 300), (0.08, 150)) for n in (7, 15, 31) for m in (100, 500)
    ],
}
