"""Register the last lab photo against measured Cook County rooftop returns."""

from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import differential_evolution

from semantic_pose import rotation
from global_geometry import coordinates


PHOTO_NAME = "20261218_140948.jpg"
CONTROL_FILE = Path(__file__).with_name("lidar-roof-controls.json")
# Photo-specific search regions bound the automatic silhouette extraction.
# They do not identify corresponding pixels or physical corners.
MADISON_REGION = (3014, 541, 3547, 700)
ARKADIA_REGION = (1120, 904, 1415, 1004)
BAND_NAMES = ("madison_roof", "madison_raised", "arkadia_roof")


def controls():
    return json.loads(CONTROL_FILE.read_text())


def skyline(gray, region, drop, limits):
    x0, y0, x1, y1 = region
    crop = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1.2)
    sky = np.percentile(crop[:12], 75, axis=0)
    dark = crop < np.clip(sky - drop, *limits)
    sustained = cv2.boxFilter(dark.astype(np.float32), -1, (1, 11)) > 0.85
    sustained[:12] = False
    sustained[-6:] = False
    columns = np.flatnonzero(sustained.any(axis=0))
    rows = np.argmax(sustained[:, columns], axis=0)
    return np.column_stack((columns + x0, rows + y0)).astype(float)


def projected_envelope(uv, x):
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    a = hull
    b = np.roll(hull, -1, axis=0)
    left = np.minimum(a[:, 0], b[:, 0])
    right = np.maximum(a[:, 0], b[:, 0])
    horizontal = b[:, 0] - a[:, 0]
    delta = x[None, :] - a[:, 0, None]
    valid = (np.abs(horizontal[:, None]) > 1e-3) & (x >= left[:, None]) & (x <= right[:, None])
    slope = (b[:, 1] - a[:, 1]) / np.where(np.abs(horizontal) > 1e-3, horizontal, 1)
    y = np.where(valid, a[:, 1, None] + slope[:, None] * delta, np.inf)
    return np.min(y, axis=0)


def error_summary(predicted, observed):
    present = np.isfinite(predicted)
    diff = predicted[present] - observed[present]
    return {
        "sampled_columns": len(observed),
        "matched_columns": int(np.count_nonzero(present)),
        "coverage": float(present.mean()),
        "rms_px": float(np.sqrt(np.mean(diff**2))) if len(diff) else None,
    }


def solve(photo_path, K, D, reference_center, origin):
    data = controls()
    gray = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None or gray.shape != (1816, 4032):
        raise ValueError("This LiDAR registration requires the original 4032 × 1816 lab photo.")
    if any(abs(data["origin"][key] - origin[key]) > 1e-8 for key in ("lat", "lon", "radius_m")):
        raise ValueError("LiDAR and the camera reference use different local map origins.")

    madison = skyline(gray, MADISON_REGION, 32, (130, 211))[::4]
    arkadia = skyline(gray, ARKADIA_REGION, 18, (140, 240))[::3]
    bands = [np.asarray(data["bands"][key]["points_enu_m"]) for key in BAND_NAMES]
    points = np.concatenate(bands)
    offsets = np.cumsum([len(band) for band in bands])[:-1]
    x, y = madison.T
    ax, ay = arkadia.T
    result = {"photo": PHOTO_NAME, "method": "measured_lidar_silhouettes", "accepted": False,
              "manual_correspondences": 0, "source": data["campaign"]}
    if len(x) < 60 or len(ax) < 30:
        return {**result, "status": "insufficient_lidar_silhouettes",
                "reason": "The photo did not provide both automatic roof silhouettes."}

    def project(params):
        R = rotation(*params[3:])
        center = params[:3]
        t = -R @ center
        depth = np.sum(points * R[2], axis=1) + t[2]
        if np.any(depth < 1.0):
            return None
        uv, _ = cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, K, D)
        return np.split(uv.reshape(-1, 2), offsets)

    def score(params):
        uv = project(params)
        if uv is None:
            return 1e8
        model = np.minimum(projected_envelope(uv[0], x), projected_envelope(uv[1], x))
        errors = np.where(np.isfinite(model), np.minimum(np.abs(model - y), 100), 65)
        return float(np.mean(errors**2))

    center = np.asarray(reference_center)
    bounds = [(c - d, c + d) for c, d in zip(center, (75, 75, 28))]
    bounds += [(232, 280), (-17, 17), (-10, 10)]
    trials = [differential_evolution(score, bounds, seed=seed, popsize=9, maxiter=85,
                                     tol=0.001, polish=False) for seed in (8, 23, 42)]
    best = min(trials, key=lambda trial: trial.fun)
    uv = project(best.x)
    madison_model = np.minimum(projected_envelope(uv[0], x), projected_envelope(uv[1], x))
    arkadia_model = projected_envelope(uv[2], ax)
    fitted = error_summary(madison_model, y)
    held_out = error_summary(arkadia_model, ay)
    spread = max(float(np.linalg.norm(trial.x[:3] - best.x[:3])) for trial in trials)
    near_bound = any(min(v - lo, hi - v) / (hi - lo) < 0.025
                     for v, (lo, hi) in zip(best.x, bounds))
    passes_madison = fitted["coverage"] >= 0.72 and fitted["rms_px"] is not None and fitted["rms_px"] <= 16
    passes_arkadia = held_out["coverage"] >= 0.65 and held_out["rms_px"] is not None and held_out["rms_px"] <= 16
    # Low skyline error alone cannot certify a camera position with repetitive,
    # incomplete roof coverage. Require an independent silhouette and repeatability.
    accepted = passes_madison and passes_arkadia and spread <= 3 and not near_bound
    failures = []
    if not passes_madison:
        failures.append("Madison fit coverage or error missed its threshold")
    if not passes_arkadia:
        failures.append("the independent Arkadia roof did not validate the fit")
    if spread > 3:
        failures.append("repeated fits disagreed on the camera center")
    if near_bound:
        failures.append("the solution reached the edge of the search region")
    result.update(
        accepted=accepted,
        status="lidar_pose_candidate" if accepted else "unverified_lidar_pose",
        reason=". ".join(reason[0].upper() + reason[1:] for reason in failures) + "." if failures else None,
        madison_fit=fitted, arkadia_holdout=held_out, repeated_fit_spread_m=spread,
        bounds_reached=near_bound, trial_fit_score_px=[round(float(np.sqrt(t.fun)), 3) for t in trials],
        observed_px={"madison": madison, "arkadia": arkadia},
        lidar_projections_px={key: q[::4] for key, q in zip(BAND_NAMES, uv)},
    )
    if accepted:
        R = rotation(*best.x[3:])
        result.update(
            gps=coordinates(best.x[:3], origin),
            camera_center_enu_m=best.x[:3],
            rotation_world_to_camera=R,
            translation_world_to_camera_m=-R @ best.x[:3],
            heading_deg=float(best.x[3]),
            pitch_deg=float(best.x[4]),
            roll_deg=float(best.x[5]),
            distance_from_reference_m=float(np.linalg.norm(best.x[:3] - center)),
        )
    return result
