from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RuntimeConfig(BaseModel):
    mode: Literal["mock", "simulation", "hardware"] = "mock"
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
    backend: Literal["mock", "yolo", "hybrid"] = "mock"
    model_path: Path = Path("models/yolo-seg.pt")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    device: str = "cpu"
    image_size: int = Field(default=640, gt=0)
    refinement_model_path: Path = Path("models/yoloe-26s-seg-pf.pt")
    refinement_confidence_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    refinement_image_size: int = Field(default=640, gt=0)
    everyday_candidate_enabled: bool = True
    everyday_model_path: Path = Path("models/yolo26m-seg.pt")
    everyday_selector_path: Path = Path("models/everyday-object-selector.json")
    everyday_confidence_threshold: float = Field(default=0.025, ge=0.0, le=1.0)
    everyday_image_size: int = Field(default=640, gt=0)
    minimum_primary_containment: float = Field(default=0.8, ge=0.0, le=1.0)
    minimum_fallback_expansion: float = Field(default=1.15, gt=0.0)
    maximum_fallback_expansion: float = Field(default=20.0, gt=0.0)
    always_compare_fallback: bool = True
    minimum_competing_confidence_advantage: float = Field(default=0.5, ge=0.0, le=1.0)
    maximum_competing_quality_deficit: float = Field(default=0.1, ge=0.0, le=1.0)
    maximum_competing_area_ratio: float = Field(default=3.0, gt=0.0)
    fallback_model_path: Path = Path("models/sam2.1_t.pt")
    fallback_confidence_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    box_refinement_enabled: bool = True
    minimum_box_refinement_agreement: float = Field(default=0.5, ge=0.0, le=1.0)
    minimum_box_refinement_area_ratio: float = Field(default=0.85, gt=0.0)
    maximum_box_refinement_area_ratio: float = Field(default=1.2, gt=0.0)

    @model_validator(mode="after")
    def validate_fallback_expansion(self) -> SegmentationConfig:
        if self.maximum_fallback_expansion < self.minimum_fallback_expansion:
            raise ValueError("Maximum fallback expansion must be at least the minimum")
        if self.maximum_box_refinement_area_ratio < self.minimum_box_refinement_area_ratio:
            raise ValueError("Maximum box-refinement area ratio must be at least the minimum")
        return self


class SerialConfig(BaseModel):
    port: str | None = None
    baud_rate: int = Field(default=115200, gt=0)
    timeout_seconds: float = Field(default=1.0, gt=0.0)
    min_distance_mm: float = Field(default=10.0, gt=0.0)
    max_distance_mm: float = Field(default=10000.0, gt=0.0)
    median_window: int = Field(default=5, gt=0)
    stale_after_seconds: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def validate_distance_range(self) -> SerialConfig:
        if self.max_distance_mm <= self.min_distance_mm:
            raise ValueError("max_distance_mm must be greater than min_distance_mm")
        return self


class MockConfig(BaseModel):
    distance_mm: float = Field(default=600.0, gt=0.0)


class DistanceProfileConfig(BaseModel):
    waveform: Literal["static", "sine", "triangle"] = "static"
    base_distance_mm: float = Field(default=600.0, gt=0.0)
    amplitude_mm: float = Field(default=0.0, ge=0.0)
    period_seconds: float = Field(default=8.0, gt=0.0)
    min_distance_mm: float = Field(default=100.0, gt=0.0)
    max_distance_mm: float = Field(default=3000.0, gt=0.0)

    @model_validator(mode="after")
    def validate_profile(self) -> DistanceProfileConfig:
        if self.max_distance_mm <= self.min_distance_mm:
            raise ValueError("Distance profile maximum must exceed its minimum")
        if not self.min_distance_mm <= self.base_distance_mm <= self.max_distance_mm:
            raise ValueError("Base distance must be inside the profile limits")
        return self


class SimulatedCameraConfig(BaseModel):
    object_width_mm: float = Field(default=220.0, gt=0.0)
    object_height_mm: float = Field(default=160.0, gt=0.0)
    gaussian_noise_std: float = Field(default=1.5, ge=0.0)
    exposure_jitter_fraction: float = Field(default=0.04, ge=0.0, le=0.5)
    blur_kernel_size: int = Field(default=3, ge=1)
    motion_fraction: float = Field(default=0.04, ge=0.0, le=0.4)
    motion_period_frames: int = Field(default=60, gt=0)
    dropout_every_n_frames: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_blur_kernel(self) -> SimulatedCameraConfig:
        if self.blur_kernel_size % 2 == 0:
            raise ValueError("Simulated camera blur_kernel_size must be odd")
        return self


class SimulatedLaserConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=7000, ge=0, le=65535)
    sample_rate_hz: float = Field(default=30.0, gt=0.0, le=1000.0)
    gaussian_noise_std_mm: float = Field(default=1.0, ge=0.0)
    bias_mm: float = 0.0
    malformed_every_n_samples: int = Field(default=0, ge=0)
    dropout_every_n_samples: int = Field(default=0, ge=0)
    outlier_every_n_samples: int = Field(default=0, ge=0)
    outlier_amount_mm: float = 250.0
    disconnect_after_samples: int = Field(default=0, ge=0)


class SimulationAcceptanceConfig(BaseModel):
    minimum_valid_fraction: float = Field(default=0.95, ge=0.0, le=1.0)
    max_mean_absolute_distance_error_mm: float = Field(default=8.0, ge=0.0)
    max_mean_dimension_relative_error: float = Field(default=0.1, ge=0.0)


class HardwareSimulationConfig(BaseModel):
    seed: int = 2026
    frame_count: int = Field(default=20, gt=0)
    frame_interval_seconds: float = Field(default=0.1, ge=0.0)
    save_every_n_frames: int = Field(default=5, ge=0)
    distance: DistanceProfileConfig = DistanceProfileConfig()
    camera: SimulatedCameraConfig = SimulatedCameraConfig()
    laser: SimulatedLaserConfig = SimulatedLaserConfig()
    acceptance: SimulationAcceptanceConfig = SimulationAcceptanceConfig()


class MaskConfig(BaseModel):
    morphology_kernel_size: int = Field(default=5, ge=1)
    opening_iterations: int = Field(default=1, ge=0)
    closing_iterations: int = Field(default=1, ge=0)
    minimum_measurement_quality: float = Field(default=0.25, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_odd_kernel(self) -> MaskConfig:
        if self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be odd")
        return self


class QuadtreeConfig(BaseModel):
    mode: Literal["grid", "quadtree"] = "grid"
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
    simulation: HardwareSimulationConfig = HardwareSimulationConfig()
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
