from pydantic import BaseModel, ConfigDict, Field


class WineFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    alcohol: float = Field(ge=11.03, le=14.83)
    malic_acid: float = Field(ge=0.74, le=5.80)
    ash: float = Field(ge=1.36, le=3.23)
    alcalinity_of_ash: float = Field(ge=10.60, le=30.00)
    magnesium: float = Field(ge=70.0, le=162.0)
    total_phenols: float = Field(ge=0.98, le=3.88)
    flavanoids: float = Field(ge=0.34, le=5.08)
    nonflavanoid_phenols: float = Field(ge=0.13, le=0.66)
    proanthocyanins: float = Field(ge=0.41, le=3.58)
    color_intensity: float = Field(ge=1.28, le=13.00)
    hue: float = Field(ge=0.48, le=1.71)
    od280_od315_of_diluted_wines: float = Field(
        alias="od280/od315_of_diluted_wines", ge=1.27, le=4.00
    )
    proline: float = Field(ge=278.0, le=1680.0)

    def as_model_row(self) -> dict[str, float]:
        return self.model_dump(by_alias=True)


class PredictResponse(BaseModel):
    prediction: int
    model_version: str
    model_hash: str
    status: str


class HealthResponse(BaseModel):
    status: str
    active_version: str
    requests_total: int
    requests_failed: int
