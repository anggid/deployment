from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any

class TrainRequest(BaseModel):
    model_name: str = Field(..., example="rf_model_v1")
    target_col: str = Field(..., example="target")
    model_type: str = Field(..., example="rf")
    exclude_cols: Optional[str] = Field(None, example="id,date")

class TrainResponse(BaseModel):
    model_name: str
    model_folder: str
    model_file: str
    metrics: Dict[str, float]
    classification_report: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]

class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(..., example={"age": 45, "income": 50000, "gender": 1})

class PredictResponse(BaseModel):
    prediction: int
    probabilities: Dict[str, float]

class DeployRequest(BaseModel):
    model_name: str = Field(..., example="rf_model_v1")

class DeployResponse(BaseModel):
    model_name: str
    model_folder: str
    model_file: str
    status: str = Field(..., example="deployed")
