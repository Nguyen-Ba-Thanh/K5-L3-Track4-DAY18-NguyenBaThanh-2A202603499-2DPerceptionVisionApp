"""Badminton court template, measurement validation and planar mapping."""
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH, LENGTH, NET = 6.10, 13.40, 6.70
XS = (0., .46, 3.05, 5.64, WIDTH)
YS = (0., .76, 4.72, 8.68, 12.64, LENGTH)
X_NAMES = ("doubles_left", "singles_left", "center", "singles_right", "doubles_right")
Y_NAMES = ("far_baseline", "far_long_service", "far_short_service",
           "near_short_service", "near_long_service", "near_baseline")
POINTS = {f"{y}_{x}": (px, py) for y, py in zip(Y_NAMES, YS) for x, px in zip(X_NAMES, XS)}
WORLD = np.array(list(POINTS.values()), dtype=np.float32)
CORNERS = np.array([(0, 0), (WIDTH, 0), (WIDTH, LENGTH), (0, LENGTH)], dtype=np.float32)
LINES = (
    [((x, 0), (x, LENGTH)) for x in (0, .46, 5.64, WIDTH)]
    + [((0, y), (WIDTH, y)) for y in (*YS, NET)]
    + [((3.05, 0), (3.05, 4.72)), ((3.05, 8.68), (3.05, LENGTH))]
)
# The publisher describes five intersections per transverse line, alternating direction.
SNAKE = np.array([row * 5 + col for row in range(6)
                  for col in (range(5) if row % 2 == 0 else range(4, -1, -1))])


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
                                    matrix).reshape(-1, 2)


@dataclass
class Calibration:
    to_image: np.ndarray
    to_world: np.ndarray
    error_px: float
    inliers: int
    source: str
    observations: dict

    def keypoints(self) -> list[dict]:
        return [
            dict(id=i, name=name, world=world, image_estimate=image.tolist(),
                 observation=self.observations.get(name))
            for i, ((name, world), image) in enumerate(
                zip(POINTS.items(), project(self.to_image, WORLD)))
        ]


def calibrate(world: np.ndarray, image: np.ndarray, shape: tuple,
              source: str, confidence: np.ndarray | None = None) -> Calibration:
    """Fit world-to-image with RANSAC so the error threshold is in pixels."""
    world = np.asarray(world, np.float32)
    image = np.asarray(image, np.float32)
    h, w = shape[:2]
    if len(world) < 4 or world.shape != image.shape or not np.isfinite(image).all():
        raise ValueError("Calibration needs four valid correspondences.")
    if cv2.contourArea(cv2.convexHull(world)) < 12:
        raise ValueError("Choose points spread across both halves of the court.")
    error_limit = max(3.0, (w*w + h*h)**.5 * .005)
    matrix, mask = cv2.findHomography(world, image, cv2.RANSAC, error_limit)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8:
        raise ValueError("Degenerate court projection.")
    keep = mask.ravel().astype(bool)
    if keep.sum() < max(4, len(world) * .60):
        raise ValueError("Insufficient consistent court points.")
    if cv2.contourArea(cv2.convexHull(world[keep])) < 12:
        raise ValueError("Court inliers are too tightly clustered.")
    corners = project(matrix, CORNERS)
    scale = np.array([w, h])
    if (not cv2.isContourConvex(corners) or cv2.contourArea(corners) < w*h*.025
            or (corners < -scale*.25).any() or (corners > scale*1.25).any()):
        raise ValueError("Projected court is outside the expected frame geometry.")
    errors = np.linalg.norm(project(matrix, world[keep]) - image[keep], axis=1)
    observations = {}
    for i, (point, pixel) in enumerate(zip(world, image)):
        index = int(np.linalg.norm(WORLD-point, axis=1).argmin())
        observations[list(POINTS)[index]] = {
            "image": pixel.tolist(), "visible": True, "inlier": bool(keep[i]),
            "confidence": float(confidence[i]) if confidence is not None else None,
        }
    return Calibration(matrix, np.linalg.inv(matrix), float(np.sqrt(np.mean(errors**2))),
                       int(keep.sum()), source, observations)


def from_model(keypoints: np.ndarray, shape: tuple, threshold: float) -> Calibration:
    """Adapt the published snake order and orient the court for the viewer."""
    if keypoints.shape != (30, 3):
        raise ValueError("Expected 30 court keypoints with confidence.")
    reliable = keypoints[:, 2] >= threshold
    if reliable.sum() < 8:
        raise ValueError("Court model needs at least eight confident points.")
    world = WORLD[SNAKE].copy()
    xy = keypoints[:, :2]
    estimate = calibrate(world[reliable], xy[reliable], shape, "model", keypoints[reliable, 2])
    corners = project(estimate.to_image, CORNERS)
    if corners[:2, 1].mean() > corners[2:, 1].mean():
        world[:, 1] = LENGTH - world[:, 1]
    if corners[[0, 3], 0].mean() > corners[[1, 2], 0].mean():
        world[:, 0] = WIDTH - world[:, 0]
    return calibrate(world[reliable], xy[reliable], shape, "model", keypoints[reliable, 2])
