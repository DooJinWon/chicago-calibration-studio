"""Transfer surveyed map labels through a calibrated reference photograph."""
from collections import Counter
import json
import math
from threading import Lock

import cv2
import numpy as np

from auto_alignment import features
from building_search import crop_bounds, exterior_jpeg, suggested_crop
from local_vision import ask
from calibrate_camera import prepare_landmarks
from global_geometry import fit_map_pose

FEATURE_LOCK = Lock()


def reference_controls(source, project):
    session = source / "studio/reference-session.json"
    if session.is_file():
        frame = json.loads(session.read_text())["frame"]
    else:
        frame = json.loads((project / "projects/chicago_arkadia/chicago_correspondences_expanded.json").read_text())["frames"][0]
    origin, world, pixels = prepare_landmarks(frame)
    buildings, numbered, by_building = [], [], {}
    for point, pixel, pair in zip(world, pixels, frame["pairs"]):
        metadata = pair["world"]
        building_id = metadata.get("osm_way_id")
        if building_id is None:
            continue
        label = metadata["label"]
        if building_id not in by_building:
            by_building[building_id] = len(buildings)
            buildings.append({"name": label.split(" · ")[0], "roof": []})
        building = by_building[building_id]
        vertex = len(buildings[building]["roof"])
        buildings[building]["roof"].append(point.tolist())
        numbered.append({"id": f"P{len(numbered)+1:02}", "label": label,
                         "pixel": pixel, "building": building, "vertex": vertex,
                         "check_only": pair.get("validation_only") is True})
    picture = project / "projects/chicago_arkadia/chicago_frame.png"
    reference = cv2.imread(str(picture))
    if reference is None:
        raise ValueError("The calibrated Chicago reference image is missing.")
    size = (frame["width_px"], frame["height_px"])
    if reference.shape[1::-1] != size:
        raise ValueError("The reference image and controls have different dimensions.")
    return origin, reference, buildings, numbered


def crop_rectangles(source, name, photo, raw_crop):
    if raw_crop is not None:
        return [crop_bounds(photo, raw_crop)]
    path = source / "studio/lab-window-hints-v4.json"
    entries = json.loads(path.read_text()).get(name, []) if path.exists() else []
    if entries and (photo["width"], photo["height"]) == (4032, 1816):
        size = (photo["width"], photo["height"]) * 2
        return [crop_bounds(photo, [round(coord*span) for coord, span in zip(box, size)]) for box in entries]
    box = suggested_crop(name, photo)
    if box is None:
        raise ValueError("Select an exterior window crop for this photo.")
    return [crop_bounds(photo, box)]


def reciprocal_positions(reference, target, mask):
    with FEATURE_LOCK:
        rp, rd = features(reference)
        tp, td = features(target, mask)
    if rd is None or td is None or min(len(rd), len(td)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {a.queryIdx: a.trainIdx for a in bf.match(td, rd)}
    pairs = [pair[0] for pair in bf.knnMatch(rd, td, k=2)
             if len(pair) == 2 and pair[0].distance < .78*pair[1].distance
             and reverse.get(pair[0].trainIdx) == pair[0].queryIdx]
    return rp[[p.queryIdx for p in pairs]], tp[[p.trainIdx for p in pairs]]


def local_transfer(point, source, target):
    distance = np.linalg.norm(source-point, axis=1)
    nearby = (distance <= 165)
    if nearby.sum() < 5:
        return None
    a, b = source[nearby], target[nearby]
    transform, good = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                  ransacReprojThreshold=4., maxIters=1500)
    if transform is None or good is None:
        return None
    inlier = good.ravel().astype(bool)
    if inlier.sum() < 5 or inlier.mean() < .65:
        return None
    tracked = a[inlier]
    if np.min(np.linalg.norm(tracked-point, axis=1)) > 65:
        return None
    hull = cv2.convexHull(tracked.astype(np.float32))
    if cv2.contourArea(hull) < 180 or cv2.pointPolygonTest(hull, tuple(point), True) < -15:
        return None
    predicted = transform[:, :2] @ point + transform[:, 2]
    residual = tracked @ transform[:, :2].T + transform[:, 2] - b[inlier]
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    return predicted, int(inlier.sum()), rms


def snap_corner(gray, mask, predicted):
    x, y = map(round, predicted)
    h, w = gray.shape
    if not 12 <= x < w-12 or not 12 <= y < h-12 or mask[y, x] == 0:
        return None
    region = gray[y-10:y+11, x-10:x+11]
    corners = cv2.goodFeaturesToTrack(region, maxCorners=6, qualityLevel=.08, minDistance=3,
                                      mask=mask[y-10:y+11, x-10:x+11], blockSize=5)
    if corners is None:
        return None
    points = corners.reshape(-1, 2) + [x-10, y-10]
    best = min(points, key=lambda p: np.linalg.norm(p-predicted))
    if np.linalg.norm(best-predicted) > 7:
        return None
    return best


def reference_sheet(reference, numbered):
    width, height = 280, 175
    rows = math.ceil(len(numbered)/3)
    page = np.full((height*rows, width*3, 3), 28, dtype=np.uint8)
    for i, row in enumerate(numbered):
        px, py = map(round, row["pixel"])
        top, left = (i//3)*height, (i%3)*width
        x1, y1 = max(0, px-170), max(0, py-100)
        x2, y2 = min(reference.shape[1], px+171), min(reference.shape[0], py+101)
        area = reference[y1:y2, x1:x2]
        tile_w, tile_h = width-8, height-44
        tile = cv2.resize(area, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        pos = (round((px-x1)*tile_w/(x2-x1)), round((py-y1)*tile_h/(y2-y1)))
        cv2.drawMarker(tile, pos, (0, 235, 255), cv2.MARKER_CROSS, 15, 1, cv2.LINE_AA)
        page[top+4:top+4+tile_h, left+4:left+4+tile_w] = tile
        cv2.putText(page, row["id"], (left+7, top+height-20), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(page, row["label"].split(" · ")[0][:28], (left+7, top+height-5),
                    cv2.FONT_HERSHEY_SIMPLEX, .39, (230, 235, 242), 1, cv2.LINE_AA)
    ok, output = cv2.imencode(".jpg", page)
    if not ok:
        raise ValueError("Could not encode the reference sheet.")
    return output.tobytes()


def vision_proposals(photo, box, reference, numbered):
    prompt = (
        "Image 1 is a Chicago window crop. Image 2 is a sheet of reference details. "
        "Each yellow cross in image 2 labels a real, specific, mapped physical corner Pnn. "
        "Find that exact same physical corner in image 1 if visible. Building names and bounding box "
        "corners alone are insufficient. Omit corners blocked by glass reflections, interior objects, "
        "or outside the image. Return a JSON object with a matches list of "
        "objects with id and xy_1000, with x and y integers from 0 to 1000 relative to image 1. "
        "Return an empty matches list if you cannot locate the crosses."
    )
    response = ask(prompt, [exterior_jpeg(photo, box), reference_sheet(reference, numbered)])
    if not isinstance(response, dict) or not isinstance(response.get("matches"), list):
        raise ValueError("The vision model did not return a corner list.")
    names = {row["id"] for row in numbered}
    left, top, right, bottom = box
    proposals = {}
    for match in response["matches"][:60]:
        if not isinstance(match, dict):
            continue
        name, xy = match.get("id"), match.get("xy_1000")
        if (isinstance(name, str) and name in names and name not in proposals
                and isinstance(xy, list) and len(xy) == 2
                and all(type(v) is int and 0 <= v < 1000 for v in xy)):
            proposals[name] = np.array([left+xy[0]*(right-left)/1000, top+xy[1]*(bottom-top)/1000])
    return proposals


def solve(source, project, name, photo, data, K, D):
    use_vision = data.get("vision") is True

    effective_crop = data.get("crop")
    if use_vision and effective_crop is None:
        effective_crop = suggested_crop(name, photo)
        if effective_crop is None:
            raise ValueError("Select an exterior window crop for the local vision model.")
    boxes = crop_rectangles(source, name, photo, effective_crop)
    target = cv2.imread(str(photo["path"]))
    if target is None or target.shape[:2] != (photo["height"], photo["width"]):
        raise ValueError("Cannot read the photo at its recorded resolution.")

    origin, reference, buildings, numbered = reference_controls(source, project)
    if not numbered:
        raise ValueError("The reference has no identified map controls.")
    mask = np.zeros(target.shape[:2], dtype=np.uint8)
    for left, top, right, bottom in boxes:
        mask[top:bottom, left:right] = 255
    src, dst = reciprocal_positions(reference, target, mask)
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    suggestions = vision_proposals(photo, boxes[0], reference, numbered) if use_vision else {}
    observations = []
    for item in numbered:
        transfer = local_transfer(item["pixel"], src, dst)
        if transfer is None:
            continue
        guess, count, rms = transfer
        if use_vision:
            proposal = suggestions.get(item["id"])
            if proposal is None or np.linalg.norm(proposal-guess) > 28:
                continue
        snapped = snap_corner(gray, mask, guess)
        if snapped is not None:
            observations.append({"id": item["id"], "label": item["label"],
                                 "pixel": snapped.tolist(), "feature_support": count, "local_rms_px": rms,
                                 **{k:item[k] for k in ("building","vertex","check_only")}})
    pixel_counts = Counter(tuple(item["pixel"]) for item in observations)
    observations = [item for item in observations if pixel_counts[tuple(item["pixel"])] == 1]
    result = {"photo":name, "status":"insufficient_map_evidence", "automatic":True,
              "matched_corners":observations, "mapped_points":len(observations),
              "reference_feature_matches":len(src), "used_vision":use_vision,
              "vision_proposal_count":len(suggestions)}
    try:
        result.update(fit_map_pose(observations, buildings, photo, K, D, origin))
    except (ValueError, cv2.error) as error:
        result.update(accepted=False, message=str(error))
    return result
