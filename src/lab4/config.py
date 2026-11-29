from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    path: str
    target_column: str = "target"
    test_size: float = Field(gt=0, lt=1)
    validation_size: float = Field(gt=0, lt=1)
    random_state: int


class ValidatorConfig(BaseModel):
    confidence_threshold: float = Field(ge=0, le=1)
    distance_percentile: float = Field(gt=50, lt=100)
    covariance_regularization: float = Field(gt=0)
    chunk_size: int = Field(gt=0)
    ood_shift: float = Field(gt=0)
    outlier_scale: float = Field(gt=1)


class MLflowConfig(BaseModel):
    experiment_name: str
    tracking_uri: str


class Lab4Config(BaseModel):
    variant: str
    data: DataConfig
    validator: ValidatorConfig
    mlflow: MLflowConfig

    @field_validator("variant")
    @classmethod
    def variant_is_wine(cls, value):
        if value != "02_Wine":
            raise ValueError("Lab 4 configuration must use variant 02_Wine")
        return value


def load_config(path="configs/lab4.yaml"):
    with Path(path).open(encoding="utf-8") as f:
        return Lab4Config.model_validate(yaml.safe_load(f))
