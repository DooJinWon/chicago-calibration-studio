"""Test Chicago camera estimation on video and compare one frame with an average."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from auto_match import match_chicago_frame
from calibrate_camera import calibration_pairs, camera_location, draw_overlay, estimate_frame, prepare_landmarks, project_world


# The first five fit times are a subset of the ten. Validation times are always separate.
FIT_TIMES = (0.50, 0.12, 0.88, 0.28, 0.72, 0.03, 0.20, 0.40, 0.60, 0.96)
CHECK_TIMES = (0.08, 0.55, 0.92)
FRAME_COUNTS = (1, 5, 10)


def frame_indices(fractions, count):
    return list(dict.fromkeys(round(fraction * (count - 1)) for fraction in fractions))


def video_group(filename):
    if "_android" in filename:
        return "Android"
    if "_video" in filename:
        return "LifeCam"
    return "Unknown"


def sample_frame(capture, index, fps):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image = capture.read()
    sample = {"frame_index": index, "time_from_clip_start_s": round(index / fps, 4), "pairs": []}
    if not ok:
        return {**sample, "status": "decode_failed", "reason": "Could not decode the frame."}
    height, width = image.shape[:2]
    sample.update(width_px=width, height_px=height)
    try:
        match = match_chicago_frame(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    except ValueError as error:
        return {**sample, "status": "match_failed", "reason": str(error)}
    sample.update(
        pairs=[{**pair, "id": pair["automatic_match"]["reference_pair_id"]} for pair in match["pairs"]],
        alignment_inliers=match["inliers"],
        median_alignment_error_px=match["median_alignment_error_px"],
    )
    return {**sample, "status": "matched"}


def fit_sample(sample):
    if sample["status"] != "matched":
        return
    pairs = calibration_pairs(sample)
    buildings = {pair["world"]["osm_way_id"] for pair in pairs}
    if len(pairs) < 4 or len(buildings) < 2:
        sample.update(status="insufficient_landmarks", reason="Need four points from two or more buildings.")
        return
    try:
        fit = estimate_frame(sample)
    except (ValueError, RuntimeError) as error:
        sample.update(status="fit_failed", reason=str(error))
        return
    sample["fit_rms_px"] = fit["rms_px"]
    if fit["rms_px"] > 0.01 * math.hypot(sample["width_px"], sample["height_px"]):
        sample.update(status="fit_rejected", reason="Fit RMS exceeded 1% of the image diagonal.")
        return
    sample["fit"] = fit
    sample["status"] = "fit"


def comparable_view(reference, sample):
    if not sample["pairs"] or (sample["width_px"], sample["height_px"]) != (
        reference["width_px"], reference["height_px"]
    ):
        return False
    first = {pair["id"]: pair["image"] for pair in calibration_pairs(reference)}
    drift = [math.hypot(pair["image"]["x"] - first[pair["id"]]["x"],
                        pair["image"]["y"] - first[pair["id"]]["y"])
             for pair in sample["pairs"] if pair["id"] in first]
    diagonal = math.hypot(reference["width_px"], reference["height_px"])
    return len(drift) >= 4 and np.quantile(drift, 0.75) <= 0.006 * diagonal


def average_fits(samples):
    fits = [sample["fit"] for sample in samples]
    rotations = np.array([fit["rotation_world_to_camera"] for fit in fits])
    position = np.array([[fit["camera"]["local_position_m"][axis] for axis in ("east", "north", "up")]
                         for fit in fits])
    rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    center = position.mean(axis=0)
    fit = {
        "rotation_world_to_camera": rotation.tolist(),
        "translation_world_to_camera_m": (-rotation @ center).tolist(),
        "focal_length_px": float(np.mean([fit["focal_length_px"] for fit in fits])),
        "principal_point_px": fits[0]["principal_point_px"],
        "world_origin": fits[0]["world_origin"],
    }
    fit["camera"] = camera_location(fit, fit["world_origin"], samples[0]["width_px"])
    fit["horizontal_scatter_rms_m"] = float(np.sqrt(np.mean(np.sum((position[:, :2] - center[:2]) ** 2, axis=1))))
    return fit


def check_projection(fit, frames):
    errors = []
    used_frames = 0
    for frame in frames:
        _, world, measured = prepare_landmarks(frame)
        predicted = project_world(world, fit)
        if any(point is None for point in predicted):
            continue
        errors.extend(np.linalg.norm(measured - predicted, axis=1))
        used_frames += 1
    return {
        "evaluation_frames": used_frames,
        "evaluation_points": len(errors),
        "evaluation_rms_px": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
    }


def compare_counts(samples, checks):
    usable = [sample for sample in samples if sample["status"] == "fit"]
    anchor = next(iter(usable), None)
    verification = [frame for frame in checks if anchor and comparable_view(anchor, frame)]
    modes = {}
    for count in FRAME_COUNTS:
        chosen = [sample for sample in samples[:count]
                  if sample["status"] == "fit" and comparable_view(anchor, sample)]
        if len(chosen) < (1 if count == 1 else 2):
            modes[str(count)] = {"used_frames": len(chosen), "fit": None}
            continue
        model = average_fits(chosen)
        modes[str(count)] = {
            "used_frames": len(chosen), "frame_indices": [sample["frame_index"] for sample in chosen],
            "fit": model, **check_projection(model, verification),
        }
    return modes


def analyze(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        base = {"video": path.name, "group": video_group(path.name)}
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 1:
            return {**base, "error": "Could not read the video frame rate or count.", "samples": [], "modes": {}}
        fit_indices = frame_indices(FIT_TIMES, count)
        check_indices = [i for i in frame_indices(CHECK_TIMES, count) if i not in fit_indices]
        samples = [sample_frame(capture, i, fps) for i in fit_indices]
        for sample in samples:
            fit_sample(sample)
        checks = [sample_frame(capture, i, fps) for i in check_indices]
        return {**base, "fps": fps, "frame_count": count, "samples": samples, "checks": checks,
                "modes": compare_counts(samples, checks)}
    finally:
        capture.release()


def write_summary(path, results):
    columns = ["video", "group", "fit_frames", "sampled_frames", "midframe_landmarks"]
    for n in FRAME_COUNTS:
        columns.extend([f"n{n}_frames_used", f"n{n}_check_frames", f"n{n}_check_rms_px"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for result in results:
            samples = result["samples"]
            row = {
                "video": result["video"], "group": result["group"],
                "fit_frames": sum(sample["status"] == "fit" for sample in samples),
                "sampled_frames": len(samples), "midframe_landmarks": len(samples[0]["pairs"]) if samples else 0,
            }
            for n in FRAME_COUNTS:
                mode = result["modes"].get(str(n), {})
                row.update({f"n{n}_frames_used": mode.get("used_frames", 0),
                            f"n{n}_check_frames": mode.get("evaluation_frames"),
                            f"n{n}_check_rms_px": mode.get("evaluation_rms_px")})
            writer.writerow(row)


def write_preview(path, result, output):
    mode = result["modes"].get("10", {})
    if not mode.get("fit"):
        return False
    sample = result["samples"][0]
    if len(sample["pairs"]) < 4:
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, sample["frame_index"])
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        return False
    _, world, pixels = prepare_landmarks(sample)
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw_overlay(rgb, sample, pixels, project_world(world, mode["fit"]), output)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="An MP4 file or a folder of MP4 clips.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.source.glob("*.mp4")) if args.source.is_dir() else [args.source]
    if not paths or any(not path.is_file() or path.suffix.lower() != ".mp4" for path in paths):
        parser.error("Choose an MP4 file or a folder containing MP4 clips.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    preview_created = False
    preview = args.output_dir / "example_reprojection.png"
    for path in paths:
        result = analyze(path)
        results.append(result)
        usable = sum(sample["status"] == "fit" for sample in result["samples"])
        print(f"{path.name}  {usable}/{len(result['samples'])} frames with a fit", flush=True)
        if not preview_created:
            preview_created = write_preview(path, result, preview)
    document = {
        "fit_fractions": FIT_TIMES, "evaluation_fractions": CHECK_TIMES,
        "evaluation_basis": "Measured image pixels were automatically matched in separate frames; none are surveyed camera locations.",
        "clips": results,
    }
    (args.output_dir / "video_fits.json").write_text(
        json.dumps(document, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    write_summary(args.output_dir / "summary.csv", results)


if __name__ == "__main__":
    main()
