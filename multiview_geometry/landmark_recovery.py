"""Verify mapped building corners in a frame after a reference-based pose fit."""

import json
from functools import lru_cache

import cv2
import numpy as np

from auto_match import PROJECT, refine_point, resize_gray
from calibrate_camera import prepare_landmarks, project_world


@lru_cache(maxsize=1)
def mapped_reference():
    document = json.loads((PROJECT / "chicago_correspondences_expanded.json").read_text(encoding="utf-8"))
    frame = document["frames"][0]
    _, world, pixels = prepare_landmarks(frame)
    return frame["pairs"], world, pixels


def camera_matrix(model, scale):
    x, y = model["principal_point_px"]
    focal = model["focal_length_px"]
    return np.diag([*scale, 1]) @ np.array([[focal, 0, x], [0, focal, y], [0, 0, 1]])


def snap_to_corner(image, center):
    x, y = np.rint(center).astype(int)
    radius = 12
    origin = np.array([x - radius, y - radius])
    patch = image[y-radius:y+radius+1, x-radius:x+radius+1]
    corners = cv2.goodFeaturesToTrack(patch, 20, 0.025, 3, blockSize=5, useHarrisDetector=False)
    if corners is None:
        return None
    corners = corners[:, 0] + origin
    distance = np.linalg.norm(corners - center, axis=1)
    closest = int(distance.argmin())
    return corners[closest] if distance[closest] <= 5 else None


def recover_map_landmarks(frame, guide, reference, reference_fit):
    """Intersect the pose prior, a matching reference patch and a local image corner."""
    metadata, world, pixels = mapped_reference()
    target, scale = resize_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    height, width = target.shape
    projected = project_world(world, guide)
    visible = {index: np.array(pixel) * scale for index, pixel in enumerate(projected)
               if pixel is not None and 27 <= pixel[0] * scale[0] < width - 27
               and 27 <= pixel[1] * scale[1] < height - 27}
    if not visible:
        return []
    rotation = np.array(guide["rotation_world_to_camera"]) @ np.array(reference_fit["rotation_world_to_camera"]).T
    transform = camera_matrix(guide, scale) @ rotation @ np.linalg.inv(camera_matrix(reference_fit, reference.scale))
    warped = cv2.warpPerspective(reference.gray, transform, (width, height))
    mask = cv2.warpPerspective(np.ones_like(reference.gray), transform, (width, height), flags=cv2.INTER_NEAREST)
    starts = cv2.perspectiveTransform((pixels * reference.scale).astype(np.float32)[:, None], transform)[:, 0]
    points = []
    for index, prediction in visible.items():
        start = starts[index]
        if not np.isfinite(start).all() or np.linalg.norm(start - prediction) > 15:
            continue
        candidate = refine_point(target, warped, mask, start)
        if candidate is None or candidate[1] < 0.72:
            continue
        corner = snap_to_corner(target, candidate[0])
        if corner is not None and np.linalg.norm(corner - prediction) <= 15:
            points.append({
                "id": metadata[index]["id"], "label": metadata[index]["world"]["label"],
                "image": (corner / scale).tolist(), "world": world[index].tolist(),
            })
    return points
