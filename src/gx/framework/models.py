"""Model registry and YAML loader with pinned 40-hex revision and mandatory quantization."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from gx.registry import Registry
from gx.validation import SHA, StrictModel

__all__ = [
    "DEFAULT_MODELS_CONFIG_PATH",
    "ModelDtype",
    "ModelEntry",
    "ModelRegistry",
    "ModelRegistryConfig",
    "QuantizationMode",
    "ServingMode",
    "load_model_registry",
]

DEFAULT_MODELS_CONFIG_PATH = Path("configs/models.yaml")
ServingMode = Literal["vllm", "snapshot", "synthetic", "none"]
QuantizationMode = Literal["none", "bitsandbytes", "fp8", "compressed-tensors"]
ModelDtype = Literal["bfloat16", "float16", "float32"]


class ModelEntry(StrictModel):
    model_id: str = Field(min_length=1)
    revision: str
    serving_mode: ServingMode
    quantization: QuantizationMode
    dtype: ModelDtype
    license_gate: bool | str = False

    @model_validator(mode="after")
    def validate_revision_sha(self) -> Self:
        if not SHA.fullmatch(self.revision):
            raise ValueError(
                f"Model '{self.model_id}' revision must be a 40-character lowercase hex SHA, got: {self.revision!r}"
            )
        return self


class ModelRegistryConfig(StrictModel):
    models: list[ModelEntry] = Field(default_factory=list)


class ModelRegistry(Registry[ModelEntry]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda model_id: ValueError(f"Duplicate model_id: {model_id}"),
            unknown_error=lambda model_id: ValueError(f"Unknown model_id: {model_id}"),
        )

    def register_model(self, entry: ModelEntry) -> None:
        self.register(entry.model_id, entry)


def load_model_registry(path: str | Path = DEFAULT_MODELS_CONFIG_PATH) -> ModelRegistry:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {"models": []}
    config = ModelRegistryConfig.model_validate(raw)
    registry = ModelRegistry()
    for entry in config.models:
        registry.register_model(entry)
    return registry
