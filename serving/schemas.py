from typing import Optional
from pydantic import BaseModel, Field

class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., example="CUST_00123")
    tenure_months: Optional[float] = Field(None, ge=0, le=120, example=14.0)
    monthly_charges: Optional[float] = Field(None, ge=0, le=500, example=85.5)
    total_charges: Optional[float] = Field(None, ge=0, example=1197.0)
    support_calls: Optional[float] = Field(None, ge=0, le=50, example=3.0)
    contract_length_months: Optional[float] = Field(None, ge=1, le=60, example=1.0)
    usage_gb: Optional[float] = Field(None, ge=0, example=28.4)
    plan_type: Optional[str] = Field("Basic", example="Basic")
    payment_method: Optional[str] = Field("Electronic_Check", example="Electronic_Check")
    region: Optional[str] = Field("South", example="South")

class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    risk_tier: str
    model_version: str
    fallback_used: bool
