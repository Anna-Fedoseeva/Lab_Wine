from pathlib import Path

import yaml
from pydantic import BaseModel, Field, PositiveInt, field_validator


class DataConfig(BaseModel):
    path: str
    target_column: str = "target"
    test_size: float = Field(gt=0, lt=1)
    random_state: int


class TrainingConfig(BaseModel):
    chunk_size: PositiveInt
    random_seed: int
    bootstrap_iterations: PositiveInt


class ModelConfig(BaseModel):
    name: str
    parameters: dict


class PreprocessingConfig(BaseModel):
    scaling: bool
    imputation: bool


class MLflowConfig(BaseModel):
    experiment_name: str
    tracking_uri: str


class LabConfig(BaseModel):
    variant: str
    data: DataConfig
    training: TrainingConfig
    model: ModelConfig
    preprocessing: PreprocessingConfig
    mlflow: MLflowConfig

    @field_validator("variant")
    @classmethod
    def check_variant(cls, value):
        if value != "02_Wine":
            raise ValueError("Для этого проекта используется вариант 02_Wine")
        return value


def load_config(path: str = "configs/lab2.yaml") -> LabConfig:
    config_path = Path(path)

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return LabConfig.model_validate(raw_config)
