from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class ServiceSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(ge=1, le=65535)


class MonitoringSettings(BaseModel):
    interval_seconds: float = Field(gt=0)
    samples: int = Field(gt=0)
    metrics_path: str


class ValidationSettings(BaseModel):
    requests_per_endpoint: int = Field(gt=0)
    concurrent_predict_requests: int = Field(gt=0)
    min_success_ratio: float = Field(gt=0, le=1)


class Lab6Settings(BaseModel):
    variant: str
    service: ServiceSettings
    monitoring: MonitoringSettings
    validation: ValidationSettings

    @field_validator("variant")
    @classmethod
    def validate_variant(cls, value):
        if value != "02_Wine":
            raise ValueError("Lab 6 supports only variant 02_Wine")
        return value


def load_config(path="configs/lab6.yaml"):
    with Path(path).open(encoding="utf-8") as stream:
        return Lab6Settings.model_validate(yaml.safe_load(stream))
