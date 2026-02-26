# api/schemas.py
from __future__ import annotations
from typing import List

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0)

    PhoneService: str
    MultipleLines: str

    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_label: str
    threshold_used: float
    model_version: str

class BatchPredictionRequest(BaseModel):
    records: List[CustomerFeatures]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]