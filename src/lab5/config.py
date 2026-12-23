from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class GeneratorConfig(BaseModel):
    mode: Literal["similar", "random"]
    n_samples: int = Field(gt=0, le=1_000_000)
    seed: int = Field(ge=0)
    chunk_size: int = Field(gt=0, le=100_000)
    mean_shift: float = Field(ge=0, le=10)
    class_proportions: list[float] = Field(min_length=3, max_length=3)
    label_flip_rate: float = Field(ge=0, le=1)
    output_path: str
    noise_scale: float = Field(ge=0, le=1)
    psi_bins: int = Field(ge=2, le=50)

    @field_validator("class_proportions")
    @classmethod
    def validate_proportions(cls, values):
        if any(v < 0 or v > 1 for v in values):
            raise ValueError("class_proportions must be in [0, 1]")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError("class_proportions must sum to 1")
        return values


class Lab5Config(BaseModel):
    variant: str
    generator: GeneratorConfig

    @field_validator("variant")
    @classmethod
    def validate_variant(cls, value):
        if value != "02_Wine":
            raise ValueError("Lab 5 supports only variant 02_Wine")
        return value


def load_config(path: str = "configs/lab5.yaml") -> Lab5Config:
    with Path(path).open(encoding="utf-8") as stream:
        return Lab5Config.model_validate(yaml.safe_load(stream))
