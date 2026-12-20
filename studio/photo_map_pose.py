"""Estimate an independent camera pose from measured 2D/3D map corners."""

import numpy as np

from calibrate_camera import camera_location, fit_camera, prepare_landmarks, project_world
from lens_distortion import undistort_pixels, validate_k1


def building_id(pair):
    world = pair["world"]
    return world.get("osm_way_id") or world.get("building_id")


def solve_photo_pose(frame, focal_px=None, radial_k1=0., ground_altitude=None,
                     vertical_datum=None):
    pairs = frame["pairs"]
    training = np.array([not p.get("validation_only", False) for p in pairs], dtype=bool)
    building_ids = {building_id(pair) for pair, use in zip(pairs, training)
                    if use and building_id(pair) is not None}
    report = {
        "status": "insufficient_landmarks",
        "camera": None,
        "landmark_count": int(training.sum()),
        "building_count": len(building_ids),
        "holdout_count": int((~training).sum()),
    }
    if training.sum() < 6 or len(building_ids) < 2:
        report["message"] = "Match at least six distinct corners across two mapped buildings."
        return report
    origin, world, pixels = prepare_landmarks(frame, ground_altitude, vertical_datum)
    size = (frame["width_px"], frame["height_px"])
    unique_world = np.unique(world, axis=0)
    if (len({str(p["id"]) for p in pairs}) != len(pairs) or len(unique_world) != len(pairs)
            or len(np.unique(pixels, axis=0)) != len(pairs)):
        raise ValueError("Use each mapped corner and image location only once.")
    centered = world[training] - world[training].mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] <= 0 or singular[-1] / singular[0] < .01:
        report["message"] = "Add corners at different depths and heights to constrain the camera position."
        return report
    span = np.ptp(pixels[training], axis=0) / size
    report["training_span"] = span.tolist()
    if span[0] < .15 or span[1] < .08:
        report["message"] = "Mapped corners cover too little of the photo to constrain the camera."
        return report
    k1 = validate_k1(radial_k1)
    focal = float(focal_px) if focal_px is not None else None
    if focal is not None and (not np.isfinite(focal) or focal <= 0):
        raise ValueError("Known focal length must be positive.")
    fit = fit_camera(world[training], undistort_pixels(pixels[training], size, k1), size, focal)
    fit.update(world_origin=origin, image_size_px=list(size), radial_k1=k1)
    predicted = project_world(world, fit)
    if any(observed is None for observed, use in zip(predicted, training) if use):
        report["message"] = "The fit did not project all calibration points in front of the camera."
        return report
    residuals = [None if obs is None else float(np.linalg.norm(obs - pixel))
                 for obs, pixel in zip(predicted, pixels)]
    fit_rms = float(np.sqrt(np.mean([residual ** 2 for residual, use in zip(residuals, training) if use])))
    check_errors = [residual for residual, use in zip(residuals, training) if not use]
    checks_from_other_buildings = sum(
        not use and building_id(pair) is not None and building_id(pair) not in building_ids
        for pair, use in zip(pairs, training)
    )
    limit = .008 * float(np.hypot(*size))
    check_rms = (float(np.sqrt(np.mean(np.square(check_errors))))
                 if check_errors and all(x is not None for x in check_errors) else None)
    report.update({
        "rms_px": fit_rms, "holdout_rms_px": check_rms, "holdout_limit_px": limit,
        "independent_holdout_count": checks_from_other_buildings,
        "focal_length_source": "provided" if focal is not None else "fitted",
        "observations": [{"id": pair["id"], "label": pair["world"]["label"],
                          "check": not bool(use), "observed_px": pixel.tolist(),
                          "projected_px": estimate, "error_px": residual}
                         for pair, use, pixel, estimate, residual
                         in zip(pairs, training, pixels, predicted, residuals)],
    })
    if (fit_rms > limit or (check_errors and (check_rms is None or check_rms > limit))):
        report.update(status="rejected", message="Map-corner reprojection is too inaccurate for a camera result.")
        return report
    checked = checks_from_other_buildings >= 2
    report.update(
        status="validated" if checked else "provisional",
        message=("Passed the independent map-corner checks." if checked else
                 "Provisional position. Withhold two corners from a separate building to check it."),
        camera=camera_location(fit, origin, size[0], ground_altitude, vertical_datum),
    )
    report.update({key: fit[key] for key in ("rotation_world_to_camera", "translation_world_to_camera_m",
                  "focal_length_px", "principal_point_px", "image_size_px", "radial_k1", "world_origin")})
    return report


def parse_exterior_boxes(value):
    boxes = []
    if not isinstance(value, list) or len(value) > 8:
        raise ValueError("Provide up to eight exterior rectangles.")
    for box in value:
        if (not isinstance(box, list) or len(box) != 4
                or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in box)):
            raise ValueError("Normalize each exterior rectangle to the image width and height.")
        left, top, right, bottom = box
        if right - left < .01 or bottom - top < .01:
            raise ValueError("Each exterior rectangle needs positive area.")
        boxes.append((left, top, right, bottom))
    return boxes
