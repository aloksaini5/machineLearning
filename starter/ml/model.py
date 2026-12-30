"""Train, evaluate, save and load the census income classifier."""
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from starter.ml.data import process_data

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def save_artifacts(model, encoder, lb, model_dir=MODEL_DIR):
    """
    Save the model, the fitted OneHotEncoder and the LabelBinarizer.

    Inputs
    ------
    model : RandomForestClassifier
        Trained model.
    encoder : sklearn.preprocessing.OneHotEncoder
        Fitted encoder for the categorical features.
    lb : sklearn.preprocessing.LabelBinarizer
        Fitted label binarizer.
    model_dir : pathlib.Path
        Folder that receives model.pkl, encoder.pkl and lb.pkl.
    Returns
    -------
    None
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.pkl")
    joblib.dump(encoder, model_dir / "encoder.pkl")
    joblib.dump(lb, model_dir / "lb.pkl")


def load_artifacts(model_dir=MODEL_DIR):
    """
    Load the model, encoder and label binarizer saved by save_artifacts.

    Inputs
    ------
    model_dir : pathlib.Path
        Folder that holds model.pkl, encoder.pkl and lb.pkl.
    Returns
    -------
    model : RandomForestClassifier
    encoder : sklearn.preprocessing.OneHotEncoder
    lb : sklearn.preprocessing.LabelBinarizer
    """
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.pkl")
    encoder = joblib.load(model_dir / "encoder.pkl")
    lb = joblib.load(model_dir / "lb.pkl")
    return model, encoder, lb


def compute_slice_metrics(model, data, feature, categorical_features,
                          label, encoder, lb):
    """
    Compute the model metrics for each value of one feature held fixed.

    Inputs
    ------
    model : RandomForestClassifier
        Trained model.
    data : pd.DataFrame
        Data with features and label (normally the test set).
    feature : str
        Feature whose distinct values define the slices.
    categorical_features : list[str]
        Categorical features passed to process_data.
    label : str
        Name of the label column.
    encoder : sklearn.preprocessing.OneHotEncoder
        Fitted encoder.
    lb : sklearn.preprocessing.LabelBinarizer
        Fitted label binarizer.
    Returns
    -------
    results : list[dict]
        One entry per distinct value, with keys feature, value, n, precision,
        recall and fbeta, sorted by value.
    """
    results = []
    for value in sorted(data[feature].unique()):
        slice_df = data[data[feature] == value]
        X_slice, y_slice, _, _ = process_data(
            slice_df, categorical_features=categorical_features, label=label,
            training=False, encoder=encoder, lb=lb,
        )
        preds = inference(model, X_slice)
        precision, recall, fbeta = compute_model_metrics(y_slice, preds)
        results.append({
            "feature": feature,
            "value": value,
            "n": len(slice_df),
            "precision": precision,
            "recall": recall,
            "fbeta": fbeta,
        })
    return results
