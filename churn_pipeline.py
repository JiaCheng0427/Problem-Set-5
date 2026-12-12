"""Churn model pipeline (ECON 5200 PS5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, train_test_split
)
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

NUMERIC = [
    'tenure', 'monthly_fee', 'usage',
    'support_calls', 'late_payments'
]

CATEGORICAL = ['segment', 'contract']


def build_pipeline(
    X: pd.DataFrame,
    y: pd.Series
) -> Pipeline:
    """Fit a churn pipeline using cross-validation."""

    numeric = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical = Pipeline([
        ('imputer', SimpleImputer(
            strategy='most_frequent'
        )),
        ('encoder', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric, NUMERIC),
        ('cat', categorical, CATEGORICAL)
    ])

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        pipeline,
        {'model__C': [0.01, 0.1, 1, 10]},
        scoring='average_precision',
        cv=cv,
        n_jobs=-1
    )

    search.fit(X, y)

    return search.best_estimator_


def evaluate(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series
) -> dict:
    """Return prediction and calibration metrics."""

    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)

    observed, predicted = calibration_curve(
        y, p, n_bins=10, strategy='quantile'
    )

    assert len(p) == len(y)
    assert np.all((p >= 0) & (p <= 1))

    order = np.argsort(-p)
    k = int(np.ceil(0.10 * len(y)))
    top_rate = np.asarray(y)[order[:k]].mean()

    return {
        'Accuracy': accuracy_score(y, pred),
        'Precision': precision_score(
            y, pred, zero_division=0
        ),
        'Recall': recall_score(
            y, pred, zero_division=0
        ),
        'F1': f1_score(
            y, pred, zero_division=0
        ),
        'ROC AUC': roc_auc_score(y, p),
        'Average Precision': average_precision_score(y, p),
        'Brier Score': brier_score_loss(y, p),
        'Log Loss': log_loss(y, p),
        'Calibration Error': np.mean(
            np.abs(predicted - observed)
        ),
        'Top-decile Lift': top_rate / np.mean(y)
    }


def targeting_value(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cost: float,
    depth: float,
    save_rate: float
) -> float:
    """Return expected net retained revenue over 12 months."""

    assert 0 < depth <= 1
    assert 0 <= save_rate <= 1
    assert cost >= 0
    assert len(X) == len(y)

    p = model.predict_proba(X)[:, 1]

    k = int(np.ceil(depth * len(X)))
    selected = np.argsort(-p)[:k]

    imputer = (
        model.named_steps['preprocessor']
        .named_transformers_['num']
        .named_steps['imputer']
    )

    fee_median = imputer.statistics_[
        NUMERIC.index('monthly_fee')
    ]

    fees = X['monthly_fee'].fillna(
        fee_median
    ).to_numpy()

    gross_revenue = np.sum(
        p[selected] * save_rate
        * fees[selected] * 12
    )

    return float(gross_revenue - k * cost)


def assert_no_leakage(
    model: Pipeline,
    X_train: pd.DataFrame
) -> None:
    """Check that preprocessing uses training data only."""

    numeric = (
        model.named_steps['preprocessor']
        .named_transformers_['num']
    )

    imputer = numeric.named_steps['imputer']
    scaler = numeric.named_steps['scaler']

    expected_medians = (
        X_train[NUMERIC].median().to_numpy()
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians,
        err_msg='Imputation leakage detected'
    )

    expected_means = (
        X_train[NUMERIC]
        .fillna(X_train[NUMERIC].median())
        .mean()
        .to_numpy()
    )

    np.testing.assert_allclose(
        scaler.mean_,
        expected_means,
        err_msg='Scaling leakage detected'
    )

    assert np.all(
        np.asarray(scaler.n_samples_seen_) == len(X_train)
    ), 'Preprocessing used data outside the training set'


if __name__ == "__main__":

    rng = np.random.default_rng(42)
    n = 1000

    X = pd.DataFrame({
        'tenure': rng.uniform(1, 48, n),
        'monthly_fee': rng.uniform(30, 100, n),
        'usage': rng.uniform(0, 40, n),
        'support_calls': rng.poisson(3, n),
        'late_payments': rng.poisson(1, n),
        'segment': rng.choice(
            ['High risk', 'Responsive',
             'Moderate', 'Loyal'], n
        ),
        'contract': rng.choice(
            ['Monthly', 'Annual'], n
        )
    })

    p = 1 / (
        1 + np.exp(
            -(-1 + 0.3 * X['support_calls']
              - 0.04 * X['tenure'])
        )
    )

    y = pd.Series(rng.binomial(1, p))

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25,
        random_state=42, stratify=y
    )

    Xte = Xte.copy()

    # Shift held-out data to make leakage detectable
    Xte['monthly_fee'] += 100

    model = build_pipeline(Xtr, ytr)

    assert_no_leakage(model, Xtr)

    print('Clean preprocessing test passed.')

    # Deliberately introduce leakage
    from sklearn.base import clone

    leaky_model = clone(model)

    leaky_model.fit(
        pd.concat([Xtr, Xte]),
        pd.concat([ytr, yte])
    )

    try:
        assert_no_leakage(leaky_model, Xtr)
    except AssertionError:
        print('Deliberate leakage successfully detected.')
    else:
        raise AssertionError(
            'Leakage test failed to detect leakage.'
        )

    print(evaluate(model, Xte, yte))

    print(
        'Expected net retained revenue:',
        targeting_value(
            model, Xte, yte,
            cost=20, depth=0.10,
            save_rate=0.30
        )
    )
