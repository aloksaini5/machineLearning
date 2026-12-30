"""Unit tests for the data processing and model functions."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from starter.clean_data import clean_census
from starter.ml.data import CAT_FEATURES, LABEL, process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    load_artifacts,
    save_artifacts,
    train_model,
)
from starter.train_model import load_data


@pytest.fixture(scope="module")
def splits():
    """A small stratified train/test split of the cleaned census data."""
    data = load_data().sample(n=3000, random_state=0)
    return train_test_split(data, test_size=0.3, random_state=0,
                            stratify=data[LABEL])


@pytest.fixture(scope="module")
def processed(splits):
    """Processed train and test arrays plus the fitted encoder and lb."""
    train, test = splits
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label=LABEL, training=False,
        encoder=encoder, lb=lb,
    )
    return X_train, y_train, X_test, y_test, encoder, lb


@pytest.fixture(scope="module")
def model(processed):
    """A model trained on the small training split."""
    X_train, y_train, *_ = processed
    return train_model(X_train, y_train)


def test_clean_census_strips_spaces(tmp_path):
    """clean_census removes the spaces after the commas."""
    raw = tmp_path / "raw.csv"
    raw.write_text("age, marital-status, salary\n39, Never-married, <=50K\n")
    clean = tmp_path / "clean.csv"
    assert clean_census(raw, clean) == 1
    df = pd.read_csv(clean)
    assert list(df.columns) == ["age", "marital-status", "salary"]
    assert df.loc[0, "marital-status"] == "Never-married"


def test_process_data_returns_aligned_arrays(splits, processed):
    """process_data returns numeric arrays with matching rows and columns."""
    train, test = splits
    X_train, y_train, X_test, y_test, encoder, lb = processed
    assert isinstance(X_train, np.ndarray)
    assert X_train.shape[0] == len(train) == y_train.shape[0]
    assert X_test.shape == (len(test), X_train.shape[1])
    assert set(np.unique(y_train)) <= {0, 1}
    assert list(lb.classes_) == ["<=50K", ">50K"]


def test_train_model_returns_fitted_random_forest(model, processed):
    """train_model returns a fitted RandomForestClassifier."""
    X_train = processed[0]
    assert isinstance(model, RandomForestClassifier)
    assert model.n_features_in_ == X_train.shape[1]


def test_inference_returns_binary_predictions(model, processed):
    """inference returns one 0/1 prediction per row."""
    X_test = processed[2]
    preds = inference(model, X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X_test.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics_known_values():
    """compute_model_metrics matches hand-computed precision/recall/F1."""
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)


def test_compute_slice_metrics_one_row_per_value(model, splits, processed):
    """compute_slice_metrics returns one result for each distinct value."""
    test = splits[1]
    encoder, lb = processed[4], processed[5]
    results = compute_slice_metrics(model, test, "sex", CAT_FEATURES, LABEL,
                                    encoder, lb)
    assert [r["value"] for r in results] == sorted(test["sex"].unique())
    assert sum(r["n"] for r in results) == len(test)
    for r in results:
        assert 0 <= r["precision"] <= 1 and 0 <= r["fbeta"] <= 1


def test_save_and_load_artifacts_roundtrip(model, processed, tmp_path):
    """Saved artifacts load back and give the same predictions."""
    X_test, encoder, lb = processed[2], processed[4], processed[5]
    save_artifacts(model, encoder, lb, tmp_path)
    loaded_model, loaded_encoder, loaded_lb = load_artifacts(tmp_path)
    np.testing.assert_array_equal(inference(loaded_model, X_test),
                                  inference(model, X_test))
    assert list(loaded_lb.classes_) == list(lb.classes_)
    assert loaded_encoder.categories_[0].tolist() == \
        encoder.categories_[0].tolist()
