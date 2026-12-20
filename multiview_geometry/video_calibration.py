"""Calibrate an uploaded clip and summarize comparable, held-out measurements."""

import argparse
import base64
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from analyze_video import FRAME_COUNTS, analyze, average_fits, comparable_view
from auto_match import PROJECT, chicago_scene
from calibrate_camera import camera_location, prepare_landmarks, project_world
from landmark_recovery import recover_map_landmarks
from register_video_views import View, registration


VIDEO_REFERENCES = PROJECT / "video_references"


@lru_cache(maxsize=1)
def reference_camera():
    image = cv2.imread(str(PROJECT / "chicago_frame.png"))
    if image is None:
        raise OSError("The Chicago reference image is missing.")
    view = View("Chicago reference", "Reference", image, 0.5)
    for normalization in ("raw", "clahe"):
        view.detect(normalization)
    fit = json.loads((PROJECT / "chicago_expanded_camera_fit.json").read_text(encoding="utf-8"))
    return view, fit


@lru_cache(maxsize=1)
def supplemental_references():
    references = []
    for path in sorted(VIDEO_REFERENCES.glob("*.json")):
        image = cv2.imread(str(path.with_suffix(".jpg")))
        if image is None:
            raise OSError("A supplemental calibration reference is missing its image.")
        view = View(path.stem, "Video", image, 0.5)
        for normalization in ("raw", "clahe"):
            view.detect(normalization)
        references.append((view, json.loads(path.read_text(encoding="utf-8"))["fit"]))
    return references


def read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    return frame if ok else None


def directions(pixels, focal, principal):
    return np.column_stack(((pixels - principal) / focal, np.ones(len(pixels))))


def project_rays(local, focal, principal):
    return local[:, :2] / np.maximum(local[:, 2, None], 1e-5) * focal + principal


def fit_relative_sample(target, sample, reference, known):
    match = registration((reference, target), 0, 1, "raw") or registration((reference, target), 0, 1, "clahe")
    if match is None:
        return None
    height, width = target.image.shape[:2]
    principal = np.array([width / 2, height / 2])
    ref_focal = known["focal_length_px"]
    ref_principal = np.array(known["principal_point_px"])
    ref_rotation = np.array(known["rotation_world_to_camera"])
    fit_rays = directions(match.fit_source / reference.scale, ref_focal, ref_principal)
    fit_pixels = match.fit_target / target.scale
    check_rays = directions(match.check_source / reference.scale, ref_focal, ref_principal)
    check_pixels = match.check_target / target.scale
    initial_focal = width * 0.8
    target_rays = directions(fit_pixels, initial_focal, principal)
    slope = target_rays / np.linalg.norm(target_rays, axis=1)[:, None]
    source = fit_rays / np.linalg.norm(fit_rays, axis=1)[:, None]
    initial, _ = Rotation.align_vectors(slope, source)

    def residual(parameters):
        local = Rotation.from_rotvec(parameters[:3]).apply(fit_rays)
        return (project_rays(local, np.exp(parameters[3]), principal) - fit_pixels).ravel()

    fit = least_squares(
        residual, [*initial.as_rotvec(), math.log(initial_focal)],
        bounds=([-np.inf] * 3 + [math.log(width / 4)], [np.inf] * 3 + [math.log(width * 10)]),
        loss="soft_l1", f_scale=3, max_nfev=120,
    )
    focal = float(np.exp(fit.x[3]))
    relative = Rotation.from_rotvec(fit.x[:3])
    check_local = relative.apply(check_rays)
    errors = project_rays(check_local, focal, principal) - check_pixels
    if (not fit.success or fit.active_mask[3] or np.any(check_local[:, 2] <= 0)
            or np.sqrt(np.mean(np.sum(errors ** 2, axis=1))) > 0.005 * math.hypot(width, height)):
        return None
    rotation = relative.as_matrix() @ ref_rotation
    model = {
        "rotation_world_to_camera": rotation.tolist(),
        "translation_world_to_camera_m": relative.apply(known["translation_world_to_camera_m"]).tolist(),
        "focal_length_px": focal, "principal_point_px": principal.tolist(), "world_origin": known["world_origin"],
    }
    model["camera"] = camera_location(model, model["world_origin"], width)
    return {
        "frame_index": sample["frame_index"], "width_px": width, "height_px": height,
        "time_from_clip_start_s": sample["time_from_clip_start_s"], "fit": model,
        "measured": check_pixels, "rays": Rotation.from_matrix(ref_rotation).inv().apply(check_rays),
    }


def relative_sample(frame, sample):
    target = View("Video frame", "Video", frame, 0.5, sample["frame_index"])
    fit = fit_relative_sample(target, sample, *reference_camera())
    if fit is not None:
        return fit
    for reference, known in supplemental_references():
        fit = fit_relative_sample(target, sample, reference, known)
        if fit is not None:
            return fit
    return None


def relative_models(capture, result):
    samples, checks = [], []
    for selected, output in ((result["samples"], samples), (result["checks"], checks)):
        for original in selected:
            image = read_frame(capture, original["frame_index"])
            output.append(relative_sample(image, original) if image is not None else None)
    anchor = next((sample for sample in samples if sample is not None), None)
    if anchor is None:
        return {}, [], 0
    initial = anchor["fit"]
    threshold = 0.006 * math.hypot(anchor["width_px"], anchor["height_px"])

    def similar(sample):
        if sample is None or (sample["width_px"], sample["height_px"]) != (anchor["width_px"], anchor["height_px"]):
            return False
        projected = relative_projection(sample, initial)
        return projected is not None and np.median(np.linalg.norm(projected - sample["measured"], axis=1)) <= threshold

    modes = {}
    for count in FRAME_COUNTS:
        chosen = [sample for sample in samples[:count] if similar(sample)]
        model = average_fits(chosen) if len(chosen) >= (1 if count == 1 else 2) else None
        modes[str(count)] = {"used_frames": len(chosen), "fit": model}
    return modes, [sample for sample in checks if similar(sample)], sum(sample is not None for sample in samples)


def relative_projection(sample, model):
    local = Rotation.from_matrix(model["rotation_world_to_camera"]).apply(sample["rays"])
    if np.any(local[:, 2] <= 0):
        return None
    return project_rays(local, model["focal_length_px"], model["principal_point_px"])


def evaluate_modes(modes, checks, method, pixel_transform=None):
    """Every fitted mode is measured on the same subset of frames and image points."""
    verified = []
    for sample in checks:
        if method == "map_landmarks":
            try:
                _, world, measured = prepare_landmarks(sample)
            except ValueError:
                continue
        else:
            measured = sample["measured"]
        projections = {}
        for count, mode in modes.items():
            if mode["fit"] is None:
                continue
            if method == "map_landmarks":
                predicted = project_world(world, mode["fit"])
                predicted = None if any(point is None for point in predicted) else np.array(predicted)
            else:
                predicted = relative_projection(sample, mode["fit"])
            if predicted is not None:
                projections[count] = predicted
        if projections and len(projections) == sum(mode["fit"] is not None for mode in modes.values()):
            if pixel_transform is not None:
                size = (sample["width_px"], sample["height_px"])
                measured = pixel_transform(measured, size)
                projections = {key: pixel_transform(points, size) for key, points in projections.items()}
            verified.append((sample, measured, projections))

    rows = []
    for count in FRAME_COUNTS:
        key = str(count)
        mode = modes.get(key, {})
        model = mode.get("fit")
        errors = (
            np.concatenate([np.linalg.norm(measured - projections[key], axis=1)
                            for _, measured, projections in verified])
            if model is not None and verified else np.array([])
        )
        rows.append({
            "requested_frames": count, "used_frames": mode.get("used_frames", 0),
            "camera": model["camera"] if model else None,
            # Expose the fitted model for visualization only. These are the
            # same parameters already used to calculate the validation RMS.
            "pose": ({
                "camera": model["camera"],
                "world_origin": model["world_origin"],
                "rotation_world_to_camera": model["rotation_world_to_camera"],
                "translation_world_to_camera_m": model["translation_world_to_camera_m"],
                "focal_length_px": model["focal_length_px"],
                "principal_point_px": model["principal_point_px"],
                "image_size_px": model.get("image_size_px") or
                    [2 * float(v) for v in model["principal_point_px"]],
            } if model else None),
            "evaluation_frames": len(verified) if errors.size else 0,
            "evaluation_points": int(errors.size),
            "rms_px": float(np.sqrt(np.mean(errors ** 2))) if errors.size else None,
        })
    return rows, verified


def evaluate_map_checks(capture, modes, verified, rows):
    reference, fit = reference_camera()
    overlays = {}
    for sample, _, _ in verified:
        index = sample["frame_index"]
        image = read_frame(capture, index)
        if image is None:
            continue
        points = recover_map_landmarks(image, sample["fit"], reference, fit)
        if not points:
            continue
        world = np.array([point["world"] for point in points])
        predictions = {key: project_world(world, mode["fit"])
                       for key, mode in modes.items() if mode["fit"] is not None}
        if any(point is None for projected in predictions.values() for point in projected):
            continue
        overlays[index] = {
            "labels": [point["label"] for point in points],
            "measured": [point["image"] for point in points],
            "predicted": predictions,
        }
    for row in rows:
        key = str(row["requested_frames"])
        errors = [np.linalg.norm(np.array(overlay["measured"]) - overlay["predicted"][key], axis=1)
                  for overlay in overlays.values() if key in overlay["predicted"]]
        if errors:
            distances = np.concatenate(errors)
            row["map_check_points"] = int(distances.size)
            row["map_rms_px"] = float(np.sqrt(np.mean(distances ** 2)))
    return overlays


def clip_preview(capture, result, verified, method, map_overlays):
    sample = verified[0][0] if verified else result["samples"][0]
    image = read_frame(capture, sample["frame_index"])
    if image is None:
        return None
    height, width = image.shape[:2]
    ratio = min(1, 1280 / width)
    image = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                       interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        return None
    preview = {
        "jpeg": base64.b64encode(encoded).decode("ascii"),
        "time_s": sample["time_from_clip_start_s"], "width": width, "height": height,
        "measured": verified[0][1].tolist() if verified else [],
        "predicted": {key: points.tolist() for key, points in verified[0][2].items()} if verified else {},
    }
    if method == "map_landmarks" and verified:
        preview["map_landmarks"] = {
            "labels": [pair["world"]["label"] for pair in sample["pairs"]],
            "measured": preview["measured"], "predicted": preview["predicted"],
            "world": [pair["world"] for pair in sample["pairs"]],
        }
    elif method == "reference_center":
        preview["map_landmarks"] = map_overlays.get(sample["frame_index"])
    return preview


def calibrate_clip(path):
    try:
        result = analyze(path)
        if result.get("error"):
            raise ValueError(result["error"])
        capture = cv2.VideoCapture(str(path))
        try:
            modes = result["modes"]
            good_samples = [sample for sample in result["samples"] if sample["status"] == "fit"]
            if good_samples:
                method = "map_landmarks"
                checks = [sample for sample in result["checks"] if comparable_view(good_samples[0], sample)]
                valid_count = len(good_samples)
            else:
                method = "reference_center"
                modes, checks, valid_count = relative_models(capture, result)
            rows, verified = evaluate_modes(modes, checks, method)
            map_overlays = (
                evaluate_map_checks(capture, modes, verified, rows)
                if method == "reference_center" and verified else {}
            )
            fitted_method = method if any(row["camera"] for row in rows) else None
            return {
                "method": fitted_method,
                "map_scene": chicago_scene() if fitted_method else None,
                "sampled_frames": len(result["samples"]), "calibrated_frames": valid_count,
                "duration_s": result["frame_count"] / result["fps"], "modes": rows,
                "diagnostics": dict(Counter(sample["reason"] for sample in result["samples"] if "reason" in sample)),
                "preview": clip_preview(capture, result, verified, method, map_overlays),
            }
        finally:
            capture.release()
    except cv2.error as error:
        raise ValueError("Could not process the video. Check that the MP4 has a readable video track.") from error


def main():
    parser = argparse.ArgumentParser(description="Build a supplemental reference from a clip using automatic matches.")
    parser.add_argument("mp4", type=Path)
    parser.add_argument("--output-stem", type=Path, required=True, help="Path prefix for the JPEG and calibration JSON.")
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.mp4))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        index = count // 2
        frame = read_frame(capture, index)
    finally:
        capture.release()
    if frame is None or not math.isfinite(fps) or fps <= 0:
        parser.error("Could not read the middle frame of the supplied video.")
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        parser.error("Could not encode the supplemental frame.")
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    target = View(args.mp4.name, "Video", image, 0.5, index)
    fit = fit_relative_sample(target, {"frame_index": index, "time_from_clip_start_s": index / fps},
                              *reference_camera())
    if fit is None:
        parser.error("The middle frame did not have enough overlap with the primary reference.")
    prefix = args.output_stem
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".jpg").write_bytes(encoded.tobytes())
    prefix.with_suffix(".json").write_text(
        json.dumps({"source_clip": args.mp4.name, "source_frame": index, "fit": fit["fit"]},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
