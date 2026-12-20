"""Fit a pinhole camera to saved image and map landmarks and draw a reprojection."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from map_data import metres_per_degree
from lens_distortion import K1_MIN, K1_MAX, distort_pixels, undistort_pixels


def calibration_pairs(frame):
    return [pair for pair in frame["pairs"] if not pair.get("validation_only")]


def load_landmarks(args):
    data = json.loads(args.correspondences.read_text(encoding="utf-8"))
    frames = data["frames"]
    if args.frame_id:
        frames = [frame for frame in frames if str(frame["id"]) == args.frame_id]
    if len(frames) != 1:
        raise ValueError("Select one frame with --frame-id. The IDs are in the correspondence JSON.")
    frame = frames[0]
    origin, world, pixels = prepare_landmarks(frame, args.ground_altitude, args.vertical_datum)
    return frame, origin, world, pixels


def prepare_landmarks(frame, ground_altitude=None, vertical_datum=None):
    pairs = frame["pairs"]
    if len(pairs) < 4:
        raise ValueError("Choose at least four image and world point pairs.")
    origin = next((pair["world"].get("local_origin") for pair in pairs
                   if pair["world"].get("local_origin")), None)
    if origin is None:
        raise ValueError("Include a map point to establish the local scene origin.")
    if (ground_altitude is None) != (vertical_datum is None):
        raise ValueError("Supply both a reference altitude and its datum.")
    if vertical_datum is not None and vertical_datum not in ("WGS84_ellipsoid", "mean_sea_level"):
        raise ValueError("Select a vertical datum for the ground altitude.")
    if ground_altitude is not None and not np.isfinite(ground_altitude):
        raise ValueError("Ground altitude must be finite.")

    east_scale, north_scale = metres_per_degree(origin["lat"])
    world_points = []
    image_points = []
    for pair in pairs:
        world = pair["world"]
        if world.get("local_m") is not None:
            reference = world["local_origin"]
            if (reference["lat"], reference["lon"]) != (origin["lat"], origin["lon"]):
                raise ValueError("Use map points exported from the same map scene.")
            point = world["local_m"]
            up = point["up"]
        else:
            if ground_altitude is None or world.get("altitude_datum") != vertical_datum:
                raise ValueError("Manual landmarks need a ground altitude in the same vertical datum.")
            up = world["altitude_m"] - ground_altitude
        delta_lon = (world["lon"] - origin["lon"] + 180) % 360 - 180
        east = delta_lon * east_scale
        north = (world["lat"] - origin["lat"]) * north_scale
        world_points.append([east, north, up])
        image_points.append([pair["image"]["x"], pair["image"]["y"]])
    world = np.array(world_points, dtype=float)
    pixels = np.array(image_points, dtype=float)
    if not np.isfinite(world).all() or not np.isfinite(pixels).all():
        raise ValueError("Landmark coordinates must be finite.")
    if np.linalg.matrix_rank(world - world.mean(axis=0)) < 2:
        raise ValueError("Choose world landmarks spread across more than one line.")
    width, height = frame["width_px"], frame["height_px"]
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) < 1:
        raise ValueError("Supply positive integer image dimensions.")
    if ((pixels < 0) | (pixels >= [width, height])).any():
        raise ValueError("An image coordinate is outside the frame.")
    return origin, world, pixels


def view_rotation(viewpoint):
    forward = -viewpoint / np.linalg.norm(viewpoint)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    return np.vstack((right, np.cross(forward, right), forward))


def line_distances(projected, edge):
    (first, last), samples = edge
    vector = projected[last] - projected[first]
    normal = np.array([-vector[1], vector[0]]) / max(np.linalg.norm(vector), 1e-6)
    return (samples - projected[first]) @ normal


def fit_camera(world, pixels, size, known_focal, edges=(), *, fit_radial=False):
    # Centre and scale the control points to keep the optimizer well conditioned.
    center = world.mean(axis=0)
    scale = np.linalg.norm(np.ptp(world, axis=0))
    points = (world - center) / scale
    principal = np.asarray(size) / 2
    pixel_span = max(np.ptp(pixels, axis=0))
    if pixel_span == 0:
        raise ValueError("Choose landmarks in distinct parts of the image.")

    def project(params):
        rotation = Rotation.from_rotvec(params[:3]).as_matrix()
        coords = points @ rotation.T + params[3:6]
        depth = coords[:, 2]
        focal = known_focal if known_focal is not None else np.exp(params[6])
        predicted = coords[:, :2] / np.maximum(depth[:, None], 1e-6) * focal + principal
        if fit_radial:
            predicted = distort_pixels(predicted, size, params[-1])
        return predicted, depth, rotation, focal

    def residual(params):
        predicted, depth, _, _ = project(params)
        # Give each observed edge the total weight of one point, independent of sample count.
        lines = [line_distances(predicted, edge) / np.sqrt(len(edge[1])) for edge in edges]
        return np.concatenate([(predicted - pixels).ravel(),
                               np.minimum(depth - 1e-4, 0) * max(size), *lines])

    width = size[0]
    lower, upper = np.full(6, -np.inf), np.full(6, np.inf)
    if known_focal is None:
        lower = np.r_[lower, np.log(0.13 * width)]
        upper = np.r_[upper, np.log(3.5 * width)]
    if fit_radial:
        if edges:
            raise ValueError("Fit radial distortion from mapped points.")
        lower, upper = np.r_[lower, K1_MIN], np.r_[upper, K1_MAX]
    focal_guesses = [known_focal] if known_focal is not None else [0.35 * width, 0.8 * width]
    best = None
    best_cost = np.inf
    for azimuth in np.deg2rad(np.arange(0, 360, 45)):
        for elevation in np.deg2rad((-25, 10, 40)):
            direction = np.array([np.cos(elevation) * np.cos(azimuth),
                                  np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            for focal in focal_guesses:
                viewpoint = direction * max(focal / pixel_span, 1)
                rotation = view_rotation(viewpoint)
                initial = np.r_[Rotation.from_matrix(rotation).as_rotvec(), -rotation @ viewpoint]
                if known_focal is None:
                    initial = np.r_[initial, np.log(focal)]
                if fit_radial:
                    initial = np.r_[initial, 0.]
                fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=300)
                prediction, depth, rotation, fitted_focal = project(fit.x)
                if not fit.success or (depth <= 0).any() or (fit_radial and fit.active_mask[-1]):
                    continue
                errors = np.linalg.norm(prediction - pixels, axis=1)
                rms = float(np.sqrt(np.mean(errors ** 2)))
                if fit.cost < best_cost:
                    best_cost = fit.cost
                    best = {
                        "rms_px": rms,
                        "focal_length_px": float(fitted_focal),
                        "principal_point_px": principal.tolist(),
                        "rotation_world_to_camera": rotation.tolist(),
                        "translation_world_to_camera_m": (fit.x[3:6] * scale - rotation @ center).tolist(),
                        "projected_px": prediction.tolist(),
                        "errors_px": errors.tolist(),
                    }
                    if fit_radial:
                        best["radial_k1"] = float(fit.x[-1])
                        best["image_size_px"] = list(size)
    if best is None:
        raise ValueError("No fit converged with all landmarks in front of the camera.")
    return best


def build_edges(frame, training_ids, size):
    index = {pair_id: i for i, pair_id in enumerate(training_ids)}
    pair_ids = {str(pair["id"]) for pair in frame["pairs"]}
    for edge in frame.get("edges", []):
        first, last = (str(value) for value in edge["landmark_ids"])
        if first == last or first not in pair_ids or last not in pair_ids:
            raise ValueError("An edge needs two different existing landmark IDs.")
        if first not in index or last not in index:
            continue
        points = np.array(edge["image_samples_px"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("Each edge needs at least two image samples.")
        if not np.isfinite(points).all() or ((points < 0) | (points >= size)).any():
            raise ValueError("An edge sample lies outside the image.")
        yield edge["label"], ((index[first], index[last]), points)


def project_world(world, fit):
    rotation = np.array(fit["rotation_world_to_camera"])
    coords = world @ rotation.T + fit["translation_world_to_camera_m"]
    depth = coords[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = coords[:, :2] / depth[:, None] * fit["focal_length_px"] + fit["principal_point_px"]
    k1 = fit.get("radial_k1", 0.)
    if k1:
        projected = distort_pixels(projected, fit["image_size_px"], k1)
    return [point.tolist() if z > 1e-6 and np.isfinite(point).all() else None
            for point, z in zip(projected, depth)]


def camera_location(fit, origin, width, ground_altitude=None, vertical_datum=None):
    rotation = np.array(fit["rotation_world_to_camera"])
    translation = np.array(fit["translation_world_to_camera_m"])
    # The world-space camera centre is the point that maps to camera coordinates (0, 0, 0).
    east, north, up = -rotation.T @ translation
    east_scale, north_scale = metres_per_degree(origin["lat"])
    lon = (origin["lon"] + east / east_scale + 180) % 360 - 180
    view_east, view_north, view_up = rotation[2]
    half_width = width / 2
    k1 = fit.get("radial_k1", 0.)
    if k1:
        size = fit["image_size_px"]
        edge = undistort_pixels([[width, size[1] / 2]], size, k1)[0]
        half_width = edge[0] - size[0] / 2
    return {
        "lat": float(origin["lat"] + north / north_scale),
        "lon": float(lon),
        "local_position_m": {"east": float(east), "north": float(north), "up": float(up)},
        "height_above_reference_m": float(up),
        "altitude_m": None if ground_altitude is None else float(ground_altitude + up),
        "altitude_datum": vertical_datum,
        "heading_deg": float(np.degrees(np.arctan2(view_east, view_north)) % 360),
        "pitch_deg": float(np.degrees(np.arctan2(view_up, np.hypot(view_east, view_north)))),
        "horizontal_fov_deg": float(np.degrees(2 * np.arctan(half_width / fit["focal_length_px"]))),
    }


def estimate_frame(frame, ground_altitude=None, vertical_datum=None):
    frame = {**frame, "pairs": calibration_pairs(frame)}
    origin, world, pixels = prepare_landmarks(frame, ground_altitude, vertical_datum)
    size = (frame["width_px"], frame["height_px"])
    if len(np.unique(world, axis=0)) < 4 or len(np.unique(pixels, axis=0)) < 4:
        raise ValueError("Choose at least four distinct landmarks.")
    fit = fit_camera(world, pixels, size, None)
    mapped_buildings = {pair["world"]["osm_way_id"] for pair in frame["pairs"]
                        if pair["world"].get("osm_way_id")}
    return {
        **fit,
        "camera": camera_location(fit, origin, size[0], ground_altitude, vertical_datum),
        "world_origin": origin,
        "image_size_px": list(size),
        "landmark_ids": [pair["id"] for pair in frame["pairs"]],
        "landmark_count": len(pixels),
        "building_count": len(mapped_buildings),
        "fit_scope": "Reprojection error on the landmarks used in the fit",
    }


def draw_overlay(image, frame, pixels, projected, path, validation_ids=(), edges=()):
    draw = ImageDraw.Draw(image)
    marker_radius = max(5, round(image.width / 260))
    font = ImageFont.load_default(size=max(12, round(image.width / 130)))
    width = max(2, marker_radius // 4)
    for edge in edges:
        for x, y in edge["image_samples_px"]:
            draw.ellipse((x-width, y-width, x+width, y+width), fill="#ffbd48")
    for pair, observed, calculated in zip(frame["pairs"], pixels, projected):
        x, y = observed
        color = "#d79cff" if str(pair["id"]) in validation_ids else "#ffbd48"
        draw.ellipse((x-marker_radius, y-marker_radius, x+marker_radius, y+marker_radius),
                     outline=color, width=width)
        if calculated is not None:
            u, v = calculated
            arm = marker_radius * 0.6
            draw.line((x, y, u, v), fill=color, width=width)
            draw.line((u-arm, v, u+arm, v), fill="#34e8df", width=width)
            draw.line((u, v-arm, u, v+arm), fill="#34e8df", width=width)
        draw.text((x+marker_radius+5, y-marker_radius), str(pair["id"]), fill="white",
                  font=font, stroke_width=2, stroke_fill="#162323")
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("correspondences", type=Path)
    parser.add_argument("--frame-id")
    parser.add_argument("--image", type=Path, help="Frame path if it is outside the JSON directory.")
    parser.add_argument("--focal-px", type=float, help="Known focal length in original image pixels.")
    parser.add_argument("--ground-altitude", type=float, help="Scene ground altitude in metres.")
    parser.add_argument("--vertical-datum", choices=("WGS84_ellipsoid", "mean_sea_level"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hold-out", nargs="+", default=[], metavar="PAIR_ID",
                        help="Validate these landmarks without fitting them.")
    parser.add_argument("--points-only", action="store_true", help="Ignore observed edges.")
    parser.add_argument("--output-stem", help="File name prefix for the analysis outputs.")
    args = parser.parse_args()
    try:
        if args.focal_px is not None and (not np.isfinite(args.focal_px) or args.focal_px <= 0):
            raise ValueError("--focal-px must be finite and positive.")
        frame, origin, world, pixels = load_landmarks(args)
        size = (frame["width_px"], frame["height_px"])
        image_path = args.image or args.correspondences.parent / frame["filename"]
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        if image.size != size:
            raise ValueError(f"Image dimensions {image.size} differ from the annotation dimensions {size}.")
        pair_ids = [str(pair["id"]) for pair in frame["pairs"]]
        holdout_ids = set(args.hold_out) | {str(pair["id"]) for pair in frame["pairs"]
                                          if pair.get("validation_only")}
        if len(set(pair_ids)) != len(pair_ids) or holdout_ids - set(pair_ids):
            raise ValueError("Landmark IDs must be unique and hold-out IDs must be present.")
        training = np.array([pair_id not in holdout_ids for pair_id in pair_ids])
        if training.sum() < 4 or np.linalg.matrix_rank(world[training] - world[training].mean(axis=0)) < 2:
            raise ValueError("Keep at least four noncollinear landmarks in the fit.")
        training_ids = [pair_id for pair_id in pair_ids if pair_id not in holdout_ids]
        named_edges = [] if args.points_only else list(build_edges(frame, training_ids, size))
        fit = fit_camera(world[training], pixels[training], size, args.focal_px,
                         [edge for _, edge in named_edges])
        predicted = project_world(world, fit)
        validation = [{"landmark_id": pair_id, "observed_px": observed.tolist(), "projected_px": estimate,
                       "error_px": None if estimate is None else float(np.linalg.norm(observed - estimate))}
                      for pair_id, observed, estimate in zip(pair_ids, pixels, predicted)
                      if pair_id in holdout_ids]
        validation_errors = [point["error_px"] for point in validation if point["error_px"] is not None]
        validation_rms = float(np.sqrt(np.mean(np.square(validation_errors)))) if validation_errors else None
        used_edges = {label for label, _ in named_edges}
        output = args.output_dir or args.correspondences.parent
        stem = args.output_stem or image_path.stem
        if not stem or Path(stem).name != stem or stem in (".", ".."):
            raise ValueError("--output-stem must be a file name prefix.")
        output.mkdir(parents=True, exist_ok=True)
        overlay_path = output / f"{stem}_reprojection.png"
        pose_path = output / f"{stem}_camera_fit.json"
        draw_overlay(image, frame, pixels, predicted, overlay_path, holdout_ids,
                     [edge for edge in frame.get("edges", []) if edge["label"] in used_edges])
        report = {
            "frame": frame["filename"],
            "image_size_px": list(size),
            "world_axes": ["east", "north", "up"],
            "camera_axes": ["right", "down", "forward"],
            "world_origin": origin,
            "origin_altitude_m": args.ground_altitude,
            "vertical_datum": args.vertical_datum,
            "camera_model": "Pinhole with centred principal point, square pixels and zero distortion",
            "camera": camera_location(fit, origin, size[0], args.ground_altitude, args.vertical_datum),
            "focal_length_source": "provided" if args.focal_px is not None else "fit",
            "fit_scope": "Reprojection error on the landmarks used in the fit",
            "landmark_ids": [pair["id"] for pair, use in zip(frame["pairs"], training) if use],
            "observed_px": pixels[training].tolist(),
            **fit,
            "edge_reprojection": [{"label": label, "sample_count": len(edge[1]),
                                   "rms_px": float(np.sqrt(np.mean(np.square(line_distances(
                                       np.array(fit["projected_px"]), edge)))))}
                                  for label, edge in named_edges],
            "held_out_landmarks": validation,
            "held_out_rms_px": validation_rms,
        }
        pose_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Fit {training.sum()} points and {len(named_edges)} edges with {fit['rms_px']:.2f} px RMS on the points.")
        if validation_rms is not None:
            print(f"Held-out landmark RMS: {validation_rms:.2f} px ({len(validation_errors)}/{len(validation)} projected).")
        print(f"Overlay: {overlay_path}")
        print(f"Camera fit: {pose_path}")
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
