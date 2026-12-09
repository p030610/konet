"""Imported by render_ko.py: a MotionStitch (official Ditto inference code) that also records, for every frame, the pose
it actually used and the exact keypoints passed to the warping network. Results of the native calls are unchanged.
render_ko.py uses the record to check that the head stayed at the source picture's pose and to keep the predicted
expression values."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Final, TypedDict
from typing_extensions import assert_never
from pydantic import BaseModel, ConfigDict
from typing_extensions import NotRequired

import numpy as np
from numpy.typing import NDArray

from core.atomic_components import motion_stitch as native

FloatArray = NDArray[np.float32]
POSE_KEYS: Final = ("pitch", "yaw", "roll", "t", "scale", "kp")
LIPS: Final = (6, 12, 14, 17, 19, 20)
ANCHORS: Final = tuple(i for i in range(21) if i not in LIPS)


class DriverInfo(TypedDict):
    kp: NotRequired[FloatArray]
    pitch: FloatArray
    yaw: FloatArray
    roll: FloatArray
    t: FloatArray
    scale: FloatArray
    exp: FloatArray


class PoseInfo(TypedDict):
    pitch: FloatArray
    yaw: FloatArray
    roll: FloatArray
    t: FloatArray
    scale: FloatArray
    exp: FloatArray
    kp: FloatArray


class TraceReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    anchor_max_abs_error_vs_source: float
    lip_max_temporal_range: float
    source_pose_error_max: float


class TraceStitch(native.MotionStitch):
    """Mutable per-case recorder; preserves all native call results exactly."""

    effective: list[PoseInfo]
    raw: list[DriverInfo]
    source: list[PoseInfo]
    boundary_source: list[FloatArray]
    boundary_driver: list[FloatArray]

    def __init__(self, stitch_network_cfg) -> None:
        super().__init__(stitch_network_cfg)
        self.effective = []
        self.raw = []
        self.source = []
        self.boundary_source = []
        self.boundary_driver = []

    def reset_trace(self) -> None:
        self.effective = []
        self.raw = []
        self.source = []
        self.boundary_source = []
        self.boundary_driver = []

    def __call__(self, source: PoseInfo, driver: DriverInfo, **kwargs: float) -> tuple[FloatArray, FloatArray]:
        transform = native.transform_keypoint
        captured: list[PoseInfo] = []

        def capture(info: PoseInfo) -> FloatArray:
            captured.append(copy.deepcopy(info))
            return np.asarray(transform(dict(info)), dtype=np.float32)

        native.transform_keypoint = capture
        try:
            x_s, x_d = super().__call__(source, copy.deepcopy(driver), **kwargs)
        finally:
            native.transform_keypoint = transform
        x_s = np.asarray(x_s, dtype=np.float32)
        x_d = np.asarray(x_d, dtype=np.float32)
        self.source.append(copy.deepcopy(source))
        self.raw.append(copy.deepcopy(driver))
        self.effective.append(captured[-1])
        self.boundary_source.append(x_s.copy())
        self.boundary_driver.append(x_d.copy())
        return x_s, x_d

    def save_trace(self, directory: Path) -> TraceReport:
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for key in (*POSE_KEYS, "exp"):
            arrays[f"source_{key}"] = np.stack([item[key] for item in self.source])
            match key:
                case "kp":
                    raw_values = [item["kp"] for item in self.raw if "kp" in item]
                case "pitch" | "yaw" | "roll" | "t" | "scale" | "exp":
                    raw_values = [item[key] for item in self.raw]
                case unreachable:
                    assert_never(unreachable)
            if raw_values:
                arrays[f"raw_{key}"] = np.stack(raw_values)
            arrays[f"effective_{key}"] = np.stack([item[key] for item in self.effective])
        x_s, x_d = np.stack(self.boundary_source), np.stack(self.boundary_driver)
        arrays.update(renderer_source=x_s, renderer_driver=x_d)
        np.savez_compressed(directory / "renderer-boundary.npz", **arrays)
        summary: dict[str, float | int | str | list[str] | bool] = {
            "frames": len(x_d), "use_d_keys": list(self.use_d_keys),
            "relative_d": self.relative_d, "drive_eye": self.drive_eye,
            "flag_stitching": self.flag_stitching,
            "fade_type": self.fade_type,
            "anchor_max_abs_error_vs_source": float(np.max(np.abs(x_d[:, :, ANCHORS] - x_s[:, :, ANCHORS]))),
            "anchor_temporal_max_abs_delta": float(np.max(np.abs(x_d[:, :, ANCHORS] - x_d[:1, :, ANCHORS]))),
            "lip_max_temporal_range": float(np.max(np.ptp(x_d[:, :, LIPS], axis=0))),
            "effective_lip_expression_range": float(np.max(np.ptp(arrays["effective_exp"].reshape(len(x_d), 1, 21, 3)[:, :, LIPS], axis=0))),
        }
        for key in POSE_KEYS:
            summary[f"effective_{key}_max_abs_error_vs_source"] = float(np.max(np.abs(arrays[f"effective_{key}"] - arrays[f"source_{key}"])))
            if key in self.raw[0]:
                summary[f"raw_{key}_temporal_range"] = float(np.max(np.ptp(arrays[f"raw_{key}"], axis=0)))
        for key in ("pitch", "yaw", "roll"):
            summary[f"source_{key}_degrees"] = float(native.bin66_to_degree(self.source[0][key]).item())
        summary["source_pose_error_max"] = max(float(np.max(np.abs(arrays[f"effective_{key}"] - arrays[f"source_{key}"]))) for key in POSE_KEYS)
        report = TraceReport.model_validate(summary)
        (directory / "summary.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

