from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RuntimeConfig(BaseModel):
    mode: Literal["mock", "hardware"] = "mock"
    display: bool = False
    save_annotated_frame: bool = True
    save_json: bool = True
    output_directory: Path = Path("data/outputs")


class CameraConfig(BaseModel):
    index: int = 0
    source_path: Path | None = None
    width: int = Field(default=1280, gt=0)
    height: int = Field(default=720, gt=0)


class CalibrationConfig(BaseModel):
    file_path: Path = Path("configs/calibration.example.yaml")


class SegmentationConfig(BaseModel):
    backend: Literal["mock", "yolo"] = "mock"
    model_path: Path = Path("models/yolo-seg.pt")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    device: str = "cpu"


class SerialConfig(BaseModel):
    port: str | None = None
    baud_rate: int = Field(default=115200, gt=0)
    timeout_seconds: float = Field(default=1.0, gt=0.0)
    min_distance_mm: float = Field(default=50.0, gt=0.0)
    max_distance_mm: float = Field(default=5000.0, gt=0.0)
    median_window: int = Field(default=5, gt=0)
    stale_after_seconds: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def validate_distance_range(self) -> SerialConfig:
        if self.max_distance_mm <= self.min_distance_mm:
            raise ValueError("max_distance_mm must be greater than min_distance_mm")
        return self


class MockConfig(BaseModel):
    distance_mm: float = Field(default=600.0, gt=0.0)


class MaskConfig(BaseModel):
    morphology_kernel_size: int = Field(default=5, ge=1)
    opening_iterations: int = Field(default=1, ge=0)
    closing_iterations: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def validate_odd_kernel(self) -> MaskConfig:
        if self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be odd")
        return self


class QuadtreeConfig(BaseModel):
    target_cell_size_mm: float = Field(default=12.0, gt=0.0)
    min_pixel_cell_size: int = Field(default=3, ge=1)
    max_pixel_cell_size: int = Field(default=96, ge=1)
    maximum_depth: int = Field(default=9, ge=0)
    outside_threshold: float = Field(default=0.001, ge=0.0, lt=1.0)
    inside_threshold: float = Field(default=0.999, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> QuadtreeConfig:
        if self.inside_threshold <= self.outside_threshold:
            raise ValueError("inside_threshold must exceed outside_threshold")
        if self.max_pixel_cell_size < self.min_pixel_cell_size:
            raise ValueError("max_pixel_cell_size must be at least min_pixel_cell_size")
        return self


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SIZE_ESTIMATOR_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    runtime: RuntimeConfig = RuntimeConfig()
    camera: CameraConfig = CameraConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    segmentation: SegmentationConfig = SegmentationConfig()
    serial: SerialConfig = SerialConfig()
    mock: MockConfig = MockConfig()
    mask: MaskConfig = MaskConfig()
    quadtree: QuadtreeConfig = QuadtreeConfig()


def load_config(path: Path) -> AppConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return AppConfig.model_validate(raw)
