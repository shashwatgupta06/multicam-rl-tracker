"""Loading the MTMC_Tracking_2026 scene files: calibration.json and ground_truth.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "PhysicalAI-SmartSpaces" / "MTMC_Tracking_2026"

CLASS_NAMES = ["Person", "Forklift", "NovaCarter", "Transporter", "FourierGR1T2", "AgilityDigit", "PalletTruck"]
CLASS_ID = {n: i for i, n in enumerate(CLASS_NAMES)}


@dataclass
class Camera:
    id: str
    K: np.ndarray  # 3x3 intrinsics
    R: np.ndarray  # 3x3 world -> camera rotation
    t: np.ndarray  # 3 translation, X_cam = R X_world + t
    P: np.ndarray  # 3x4 camera matrix as stored (scaled so P[2,3] = 1)
    H: np.ndarray  # 3x3 floor homography as stored (P columns 0, 1, 3)
    width: int
    height: int

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t


def scene_dir(scene: str, split: str | None = None) -> Path:
    if split is None:
        for s in ("train", "val", "test"):
            if (DATA_ROOT / s / scene).exists():
                return DATA_ROOT / s / scene
        raise FileNotFoundError(scene)
    return DATA_ROOT / split / scene


def load_cameras(scene: str) -> dict[str, Camera]:
    calib = json.loads((scene_dir(scene) / "calibration.json").read_text())
    cams = {}
    for s in calib["sensors"]:
        if s.get("type") != "camera":
            continue
        attrs = {a["name"]: a["value"] for a in s.get("attributes", [])}
        E = np.asarray(s["extrinsicMatrix"], float)
        cams[s["id"]] = Camera(
            id=s["id"],
            K=np.asarray(s["intrinsicMatrix"], float),
            R=E[:, :3],
            t=E[:, 3],
            P=np.asarray(s["cameraMatrix"], float),
            H=np.asarray(s["homography"], float),
            width=int(attrs.get("frameWidth", 1920)),
            height=int(attrs.get("frameHeight", 1080)),
        )
    return cams


def load_ground_truth(scene: str) -> dict[int, list[dict]]:
    """frame index -> list of objects, exactly as stored in ground_truth.json."""
    raw = json.loads((scene_dir(scene) / "ground_truth.json").read_text())
    return {int(k): v for k, v in raw.items()}
