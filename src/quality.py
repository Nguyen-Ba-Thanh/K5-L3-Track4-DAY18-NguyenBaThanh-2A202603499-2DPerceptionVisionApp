"""Learned, advisory check for court projection quality."""
import json
from pathlib import Path

import cv2
import numpy as np

from src.geometry import WIDTH, LENGTH, POINTS

MODEL = Path(__file__).resolve().parents[1] / "models/court_quality.json"


def features(calibration, shape) -> np.ndarray:
    inliers = [POINTS[name] for name, point in calibration.observations.items() if point["inlier"]]
    area = cv2.contourArea(cv2.convexHull(np.asarray(inliers, np.float32)))
    return np.array([calibration.error_px / np.hypot(*shape[:2]) * 1000,
                     len(inliers)/30, area/(WIDTH*LENGTH),
                     len(inliers)/len(calibration.observations)])


def load_quality():
    return json.loads(MODEL.read_text()) if MODEL.exists() else None


def score(model: dict, vector: np.ndarray) -> float:
    normalized = (vector-np.array(model["mean"]))/np.array(model["scale"])
    logit = np.dot(normalized, model["weights"]) + model["bias"]
    return float(1/(1+np.exp(-np.clip(logit, -50, 50))))
