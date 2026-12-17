"""Offline tests for the data pipeline. No Azure, MLflow server or network needed."""
from sklearn.linear_model import LogisticRegression

from config import DATA_PATH
from data_preprocessing import (
    CATEGORICAL_FEATURES,
    DROP_COLS,
    NUMERIC_FEATURES,
    TARGET,
    load_and_split,
    load_dataframe,
    make_pipeline,
)

LEAKY_COLUMNS = {"TWF", "HDF", "PWF", "OSF", "RNF"}


def test_dataset_is_present_and_has_expected_shape():
    assert DATA_PATH.exists()
    df = load_dataframe()
    assert len(df) == 10_000
    assert TARGET in df.columns
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert col in df.columns


def test_failure_mode_columns_are_treated_as_leakage():
    assert LEAKY_COLUMNS <= set(DROP_COLS)


def test_split_excludes_leaky_columns_and_is_stratified():
    X_train, X_test, y_train, y_test = load_and_split()
    assert LEAKY_COLUMNS.isdisjoint(X_train.columns)
    assert list(X_train.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(X_train) == 8_000 and len(X_test) == 2_000
    # Stratification keeps the minority-class rate nearly identical.
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_split_is_reproducible():
    a = load_and_split()
    b = load_and_split()
    assert a[0].index.equals(b[0].index)


def test_pipeline_fits_and_predicts_probabilities():
    X_train, X_test, y_train, _ = load_and_split()
    pipe = make_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
