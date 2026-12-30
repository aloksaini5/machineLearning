"""Train the census income model, save it, and report metrics on data slices.

Run from the project root:

    python -m starter.train_model

Outputs
-------
model/model.pkl, model/encoder.pkl, model/lb.pkl
    Trained random forest and the fitted preprocessing artifacts.
slice_output.txt
    Test-set precision, recall and F1 for every value of every categorical
    feature.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.clean_data import CLEAN_PATH, clean_census
from starter.ml.data import CAT_FEATURES, LABEL, process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    save_artifacts,
    train_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SLICE_OUTPUT_PATH = PROJECT_ROOT / "slice_output.txt"


def load_data():
    """Return the cleaned census data, creating the clean file if needed.

    Returns
    -------
    data : pd.DataFrame
    """
    if not CLEAN_PATH.exists():
        clean_census()
    return pd.read_csv(CLEAN_PATH)


def write_slice_output(model, test, encoder, lb, path=SLICE_OUTPUT_PATH):
    """Write the slice metrics of every categorical feature to a text file.

    Inputs
    ------
    model : RandomForestClassifier
        Trained model.
    test : pd.DataFrame
        Test data with features and label.
    encoder : sklearn.preprocessing.OneHotEncoder
        Fitted encoder.
    lb : sklearn.preprocessing.LabelBinarizer
        Fitted label binarizer.
    path : pathlib.Path
        Output file.
    Returns
    -------
    None
    """
    lines = ["Model metrics on test-set slices (one feature held fixed)", ""]
    for feature in CAT_FEATURES:
        lines.append(f"=== {feature}")
        lines.append(f"{'value':<28}{'n':>6}{'precision':>11}"
                     f"{'recall':>9}{'fbeta':>9}")
        for row in compute_slice_metrics(model, test, feature, CAT_FEATURES,
                                         LABEL, encoder, lb):
            lines.append(f"{row['value']:<28}{row['n']:>6}"
                         f"{row['precision']:>11.4f}{row['recall']:>9.4f}"
                         f"{row['fbeta']:>9.4f}")
        lines.append("")
    Path(path).write_text("\n".join(lines))


def main():
    """Clean, split, train, evaluate and save the model, then slice it."""
    data = load_data()
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label=LABEL, training=False,
        encoder=encoder, lb=lb,
    )

    model = train_model(X_train, y_train)
    precision, recall, fbeta = compute_model_metrics(
        y_test, inference(model, X_test)
    )
    print(f"Test set ({len(test)} rows): precision={precision:.4f} "
          f"recall={recall:.4f} fbeta={fbeta:.4f}")

    save_artifacts(model, encoder, lb)
    write_slice_output(model, test, encoder, lb)
    print(f"Saved model artifacts and {SLICE_OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
