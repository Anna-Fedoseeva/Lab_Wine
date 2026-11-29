from pathlib import Path
import yaml
from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    path: str
    target_column: str = "target"
    test_size: float = Field(gt=0, lt=1)
    validation_size: float = Field(gt=0, lt=1)
    random_state: int


class TrainingConfig(BaseModel):
    batch_size: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    random_seed: int
    patience: int = Field(gt=0)
    min_delta: float = Field(ge=0)
    bootstrap_iterations: int = Field(gt=0)


class ModelConfig(BaseModel):
    hidden_sizes: list[int]
    dropout: float = Field(ge=0, lt=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)


class MLflowConfig(BaseModel):
    experiment_name: str
    tracking_uri: str


class Lab3Config(BaseModel):
    variant: str
    data: DataConfig
    training: TrainingConfig
    model: ModelConfig
    mlflow: MLflowConfig

    @field_validator("variant")
    @classmethod
    def valid_variant(cls, v):
        if v != "02_Wine":
            raise ValueError("Ожидается вариант 02_Wine")
        return v


def load_lab3_config(path="configs/lab3.yaml"):
    with Path(path).open(encoding="utf-8") as f:
        return Lab3Config.model_validate(yaml.safe_load(f))
