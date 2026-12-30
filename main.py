"""FastAPI app that serves the census income model.

GET  /         welcome message
POST /predict  predicts whether a person earns more than $50K a year

Run locally from the project root with:  uvicorn main:app --reload
"""
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import CAT_FEATURES, process_data
from starter.ml.model import inference, load_artifacts

# Resolve paths from this file so the app works from any working directory,
# locally and on the hosting platform.
MODEL_DIR = Path(__file__).resolve().parent / "model"
model, encoder, lb = load_artifacts(MODEL_DIR)

HIGH_INCOME_EXAMPLE = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States",
}


class CensusRecord(BaseModel):
    """One person's census attributes, using the dataset's column names."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"examples": [HIGH_INCOME_EXAMPLE]},
    )

    age: int = Field(..., examples=[52])
    workclass: str = Field(..., examples=["Self-emp-inc"])
    fnlgt: int = Field(..., examples=[287927])
    education: str = Field(..., examples=["Doctorate"])
    education_num: int = Field(..., alias="education-num", examples=[16])
    marital_status: str = Field(
        ..., alias="marital-status", examples=["Married-civ-spouse"]
    )
    occupation: str = Field(..., examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(..., alias="capital-gain", examples=[15024])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[50])
    native_country: str = Field(
        ..., alias="native-country", examples=["United-States"]
    )


class Prediction(BaseModel):
    """Model output: the predicted salary class."""

    prediction: str = Field(..., examples=[">50K"])


app = FastAPI(
    title="Census Income Prediction API",
    description="Predicts whether income exceeds $50K/yr from census data.",
    version="1.0.0",
)


@app.get("/")
async def welcome() -> dict[str, str]:
    """Return a welcome message."""
    return {"message": "Welcome to the Census Income Prediction API!"}


@app.post("/predict")
async def predict(record: CensusRecord) -> Prediction:
    """Predict the salary class (<=50K or >50K) of one person."""
    # Use the original hyphenated column names, in training column order.
    data = pd.DataFrame([record.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        data, categorical_features=CAT_FEATURES, training=False,
        encoder=encoder, lb=lb,
    )
    pred = inference(model, X)
    return Prediction(prediction=lb.inverse_transform(pred)[0])
