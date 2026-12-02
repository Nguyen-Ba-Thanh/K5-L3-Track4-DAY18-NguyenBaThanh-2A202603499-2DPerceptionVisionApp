"""Adapters for Ultralytics tracking and TrackNetV3 temporal inference."""
from dataclasses import dataclass
from pathlib import Path
import logging

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.geometry import Calibration, from_model, project
from src.vendor.tracknet import TrackNet

LOGGER = logging.getLogger(__name__)
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
        "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")


@dataclass
class Person:
    track: int
    box: np.ndarray
    confidence: float
    joints: np.ndarray

    def foot(self) -> tuple:
        ankles = self.joints[15:17]
        visible = ankles[ankles[:, 2] >= .45]
        if len(visible):
            return visible[:, :2].mean(axis=0), float(visible[:, 2].mean()), "ankle_estimate"
        x1, _, x2, y2 = self.box
        return np.array([(x1+x2)/2, y2]), self.confidence*.45, "box_estimate"


class People:
    def __init__(self, model: Path, device: str, config: dict):
        self.model = YOLO(str(model))
        self.device = device
        self.config = config

    def predict(self, image: np.ndarray) -> list[Person]:
        result = self.model.track(image, persist=True, tracker="bytetrack.yaml",
                                  device=self.device, imgsz=self.config["player_imgsz"],
                                  conf=self.config["player_confidence"], verbose=False)[0]
        if result.boxes.id is None or result.keypoints is None:
            return []
        result = result.cpu().numpy()
        return [Person(int(track), box, float(score), joints)
                for track, box, score, joints in zip(result.boxes.id, result.boxes.xyxy,
                                                     result.boxes.conf, result.keypoints.data)]


class Court:
    def __init__(self, model: Path, device: str, config: dict):
        self.model = YOLO(str(model))
        self.device = device
        self.config = config

    def predict(self, image: np.ndarray) -> Calibration | None:
        result = self.model.predict(image, device=self.device, imgsz=self.config["court_imgsz"],
                                    verbose=False)[0]
        candidates = []
        if result.keypoints is not None:
            for points in result.keypoints.data.cpu().numpy():
                try:
                    candidates.append(from_model(points, image.shape, self.config["court_confidence"]))
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
        return min(candidates, key=lambda c: (-c.inliers, c.error_px), default=None)


class Shuttle:
    SIZE = (512, 288)

    def __init__(self, path: Path, device: str, threshold: float):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.count = int(checkpoint["param_dict"]["seq_len"])
        self.mode = checkpoint["param_dict"]["bg_mode"]
        channels = {"": self.count*3, "concat": (self.count+1)*3}
        if self.mode not in channels:
            raise ValueError(f"Unsupported TrackNet checkpoint mode {self.mode!r}")
        self.device = device
        self.threshold = threshold
        self.model = TrackNet(channels[self.mode], self.count)
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(device).eval()
        self.background = None

    @classmethod
    def prepare(cls, image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.resize(image, cls.SIZE), cv2.COLOR_BGR2RGB)

    def set_background(self, frames: list[np.ndarray]) -> None:
        self.background = np.median(frames, axis=0).astype(np.uint8)

    @torch.inference_mode()
    def predict(self, frames: list[np.ndarray]) -> list[tuple | None]:
        prepared = [self.prepare(frame) for frame in frames]
        prepared += [prepared[-1]] * (self.count - len(prepared))
        if self.mode == "concat":
            prepared.insert(0, self.background)
        array = np.concatenate(prepared, axis=2).transpose(2, 0, 1).copy()
        tensor = torch.from_numpy(array).to(self.device, dtype=torch.float32)[None] / 255
        masks = self.model(tensor)[0].cpu().numpy()
        positions = []
        for image, mask in zip(frames, masks):
            peak = float(mask.max())
            if peak < self.threshold:
                positions.append(None)
                continue
            _, labels, stats, centers = cv2.connectedComponentsWithStats(
                (mask >= self.threshold).astype(np.uint8))
            y, x = np.unravel_index(mask.argmax(), mask.shape)
            component = labels[y, x]
            if stats[component, cv2.CC_STAT_AREA] > 225:
                positions.append(None)
                continue
            cx, cy = centers[component]
            height, width = image.shape[:2]
            positions.append((float(cx*width/self.SIZE[0]), float(cy*height/self.SIZE[1]), peak))
        return positions
