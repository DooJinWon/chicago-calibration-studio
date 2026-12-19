"""Map-corner camera pose and metric checkerboard-to-ENU registration."""
import json
import math
import re
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from map_data import metres_per_degree

MADISON_NAMES = {"727 west madison", "727 west madison street", "1 south halsted",
                 "1 south halsted street", "one south halsted"}


def normal_name(name):
    words = re.findall(r"[a-z0-9]+", str(name).lower())
    aliases = {"s": "south", "n": "north", "w": "west", "e": "east", "st": "street"}
    return " ".join(aliases.get(word, word) for word in words)


def resolve_reference(reference, buildings, origin):
    name = reference["name_hypothesis"]
    names = {normal_name(label) for label in [name, *reference.get("aliases", [])]}
    is_madison = bool(names & MADISON_NAMES)
    if is_madison:
        names.update(MADISON_NAMES)
    lat, lon = reference.get("building_latitude"), reference.get("building_longitude")
    point = None
    if lat is not None and lon is not None:
        east, north = metres_per_degree(origin["lat"])
        point = np.array([(lon-origin["lon"])*east, (lat-origin["lat"])*north])
    candidates = []
    for index, building in enumerate(buildings):
        roof = np.asarray(building["roof"])
        distance = None if point is None else float(np.linalg.norm(roof[:, :2].mean(axis=0) - point))
        same_name = normal_name(building["name"]) in names
        if not (same_name or (distance is not None and distance <= 70)):
            continue
        height = building["height_m"]
        short_madison_record = is_madison and height < 110
        relation = ("rejected_low_rise" if short_madison_record else
                    "name_match_requires_review" if same_name else "nearby_only")
        candidates.append({"building": index, "id": building["id"], "name": building["name"],
                           "distance_m": distance, "height_m": height, "source": building["source"],
                           "relation": relation})
    candidates.sort(key=lambda c: (c["relation"] == "nearby_only",
                                   c["distance_m"] if c["distance_m"] is not None else math.inf))
    named = [c for c in candidates if c["relation"] == "name_match_requires_review"]
    status = "geometry_missing" if not named else "geometry_ambiguous" if len(named) > 1 else "geometry_needs_review"
    diagnostic = (
        "The roughly 150 m elliptical tower and its podium need separate, mapped geometry."
        if is_madison else "Check the named volume against the actual photographed structure."
    )
    result = {"status": status, "candidates": candidates[:12], "notes": diagnostic,
              "evidence_url": "https://baseengr.com/project/727-west-madison/" if is_madison else None}
    if is_madison:
        if Path(__file__).with_name("lidar-roof-controls.json").is_file():
            result["measured_lidar_roof"] = ("Cook County LiDAR measures part of the tower roof and a raised rooftop band. "
                                            "The podium and unsampled roof edges require additional geometry.")
        feature = json.loads(Path(__file__).with_name("madison-footprint.geojson").read_text())
        properties = feature["properties"]
        east, north = metres_per_degree(origin["lat"])
        ring = [[(lon-origin["lon"])*east, (lat-origin["lat"])*north, 0.]
                for lon, lat in feature["geometry"]["coordinates"][0]]
        result["reference_footprint"] = {
            "id": feature["id"], "outline_enu_m": ring,
            "highest_point_above_ground_m": properties["height_us_survey_ft"] * (1200 / 3937),
            "source": properties["source"], "source_url": properties["source_url"],
        }
    return result


def coordinates(enu, origin):
    """Convert local tangent-plane metres to WGS84 latitude/longitude."""
    a, e2 = 6378137., 0.0066943799901413165
    lat, lon = map(math.radians, (origin["lat"], origin["lon"]))
    slat, clat, slon, clon = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    height = origin.get("ellipsoid_height_m")
    h0 = 0. if height is None else height
    n = a / math.sqrt(1 - e2 * slat**2)
    ecef0 = np.array([(n+h0)*clat*clon, (n+h0)*clat*slon, (n*(1-e2)+h0)*slat])
    tangent = np.array([[-slon, -slat*clon, clat*clon],
                        [clon, -slat*slon, clat*slon], [0, clat, slat]])
    x, y, z = ecef0 + tangent @ enu
    radius = math.hypot(x, y)
    phi = math.atan2(z, radius*(1-e2))
    for _ in range(6):
        n = a / math.sqrt(1-e2*math.sin(phi)**2)
        phi = math.atan2(z + n*e2*math.sin(phi), radius)
    n = a / math.sqrt(1-e2*math.sin(phi)**2)
    return {"latitude_deg": math.degrees(phi), "longitude_deg": math.degrees(math.atan2(y, x)),
            "map_up_m": float(enu[2]), "altitude_m": None if height is None else radius/math.cos(phi)-n,
            "altitude_datum": None if height is None else "WGS84 ellipsoid"}


def fit_map_pose(pairs, buildings, photo, K, D, origin):
    if not isinstance(pairs, list) or not 10 <= len(pairs) <= 120:
        raise ValueError("Add 10 to 120 distinct map correspondences.")
    labels, image, world, vertices = [], [], [], set()
    for pair in pairs:
        bi, vi = pair["building"], pair["vertex"]
        if type(bi) is not int or not 0 <= bi < len(buildings):
            raise ValueError("Select a valid map building.")
        polygon = buildings[bi]["roof"]
        if type(vi) is not int or not 0 <= vi < len(polygon) or (bi, vi) in vertices:
            raise ValueError("Select each valid map corner only once.")
        vertices.add((bi, vi))
        labels.append(bi)
        image.append(pair["pixel"])
        world.append(polygon[vi])
    image, world, labels = np.asarray(image, float), np.asarray(world, float), np.asarray(labels)
    size = np.array([photo["width"], photo["height"]])
    if image.shape != (len(labels), 2) or not np.isfinite(image).all() or np.any(image < 0) or np.any(image >= size):
        raise ValueError("Image points must be original photo pixels.")
    if len(np.unique(image, axis=0)) != len(image) or len(np.unique(world, axis=0)) != len(world):
        raise ValueError("Each correspondence must have a different pixel and 3D location.")

    def viable(train):
        if train.sum() < 8 or len(set(labels[train])) < 2:
            return False
        singular = np.linalg.svd(world[train]-world[train].mean(axis=0), compute_uv=False)
        return (singular[0] > 0 and singular[-1] / singular[0] >= .005
                and np.all(np.ptp(image[train], axis=0)/size >= [.12, .06]))

    held_labels = {label for label, pair in zip(labels, pairs) if pair.get("check_only") is True}
    if not held_labels:
        for label in dict.fromkeys(labels):
            check = labels == label
            if check.sum() >= 2 and viable(~check):
                held_labels = {label}
                break
    held = np.isin(labels, list(held_labels))
    if held.sum() < 2 or not viable(~held):
        raise ValueError("Use a whole check building with at least two corners. Fit eight or more spread, noncoplanar corners from at least two other buildings.")

    threshold = float(np.clip(np.hypot(*size)*.0025, 4, 12))
    ok, r, t, inliers = cv2.solvePnPRansac(world[~held], image[~held], K, D,
                                          iterationsCount=1500, reprojectionError=threshold,
                                          confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:
        raise ValueError("Map corners do not support a common camera pose.")
    used = np.flatnonzero(~held)[inliers.ravel()]
    used_mask = np.isin(np.arange(len(world)), used)
    if not viable(used_mask):
        raise ValueError("The inliers need more independent 3D structure and image coverage.")
    r, t = cv2.solvePnPRefineLM(world[used], image[used], K, D, r, t)
    R = cv2.Rodrigues(r)[0]
    t = t.reshape(3)
    center = -R.T @ t
    projected = cv2.projectPoints(world, r, t, K, D)[0].reshape(-1, 2)
    if not np.isfinite(projected).all() or not np.isfinite(center).all():
        raise ValueError("The camera projection was numerically unstable.")
    residuals = np.linalg.norm(projected-image, axis=1)
    train_rms = float(np.sqrt(np.mean(np.square(residuals[used]))))
    check_rms = float(np.sqrt(np.mean(np.square(residuals[held]))))
    accepted = bool(np.all((world @ R.T+t)[:, 2] > 0) and train_rms <= threshold and check_rms <= threshold
                    and residuals[held].max() <= 1.5*threshold)
    result = {"status": "geometric_candidate" if accepted else "rejected_candidate",
              "accepted": accepted, "mapped_points": len(world), "inlier_count": len(used),
              "inlier_building_count": len(set(labels[used])), "holdout_count": int(held.sum()),
              "holdout_buildings": sorted(buildings[int(i)]["name"] for i in held_labels),
              "training_rms_px": train_rms, "holdout_rms_px": check_rms, "limit_px": threshold,
              "absolute_accuracy_verified": False,
              "observations": [{"pixel": px, "projected": q, "error_px": float(err),
                                "role": "holdout" if check else "inlier" if fit else "outlier"}
                               for px, q, err, check, fit in zip(image, projected, residuals, held, used_mask)]}
    if accepted:
        forward = R[2]
        result.update(camera_center_enu_m=center, gps=coordinates(center, origin),
                      heading_deg=math.degrees(math.atan2(forward[0], forward[1])) % 360,
                      pitch_deg=math.degrees(math.atan2(forward[2], math.hypot(*forward[:2]))),
                      rotation_world_to_camera=R, translation_world_to_camera_m=t)
    return result


def board_georeference(point, metric_scale, map_poses, board_poses, registered, origin):
    anchors = []
    point_m = np.asarray(point)*metric_scale
    for name, (world_R, world_t) in map_poses.items():
        if name not in registered or name not in board_poses:
            continue
        board_R, board_t = board_poses[name]
        rotation = world_R.T @ board_R
        translation = world_R.T @ (metric_scale*board_t-world_t)
        anchors.append((name, rotation, rotation @ point_m + translation))
    if not anchors:
        return {"georeference_status": "confirmed_map_and_board_pose_required", "global_candidates": []}

    # Independently estimated anchors must agree in position and orientation.
    for first, second in combinations(anchors, 2):
        angle = math.degrees(math.acos(np.clip((np.trace(first[1].T @ second[1])-1)/2, -1, 1)))
        if np.linalg.norm(first[2]-second[2]) > 5 or angle > 3:
            return {"georeference_status": "anchor_disagreement", "global_candidates": []}
    return {"georeference_status": "candidate",
            "global_candidates": [{"anchor_photo": name, "enu_m": enu,
                                   "gps_candidate": coordinates(enu, origin),
                                   "absolute_accuracy_verified": False}
                                  for name, _, enu in anchors]}
