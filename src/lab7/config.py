from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class Lab7Config(BaseModel):
    variant: str = "02_Wine"
    window_size: int = Field(default=100, ge=30, le=10000)
    window_step: int = Field(default=50, ge=1, le=10000)
    drift_psi_threshold: float = Field(default=0.20, gt=0)
    drift_ks_pvalue: float = Field(default=0.05, gt=0, lt=1)
    benchmark_samples: int = Field(default=5000, ge=50, le=10000)
    benchmark_repeats: int = Field(default=5, ge=2, le=30)
    warmup_runs: int = Field(default=2, ge=1, le=10)
    max_workers: int | None = Field(default=None, ge=1)
    seed: int = 42
    output_dir: Path = Path("reports/LAB7")

    @model_validator(mode="after")
    def validate_workers(self):
        import os

        if self.max_workers is not None and self.max_workers > (os.cpu_count() or 1):
            raise ValueError("max_workers не может превышать число доступных ядер")
        if self.window_step > self.window_size:
            raise ValueError("window_step не может превышать window_size")
        return self
