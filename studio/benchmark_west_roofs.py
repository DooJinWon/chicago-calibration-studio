"""Test west/northwest aerial roof support against the same fixed Chicago camera."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def read_json(path):
    return json.loads(path.read_text())


def reserve(building_id):
    digest = hashlib.sha256(str(building_id).encode()).digest()
    return digest[0] % 4 == 0


def fit_rotation(heading, pitch):
    heading, pitch = np.deg2rad([heading, pitch])
    forward = np.array([np.sin(heading) * np.cos(pitch),
                        np.cos(heading) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.cos(heading), -np.sin(heading), 0])
    return np.stack((right, np.cross(forward, right), forward))


def projection(world, pose, center, principal):
    rotation, focal = pose
    local = (world - center) @ rotation.T
    return local[..., :2] * focal / np.maximum(local[..., 2, None], 1) + principal


def heading(pose):
    x, y, _ = pose[0][2]
    return round(float(np.rad2deg(np.arctan2(x, y)) % 360), 2)


def coarse(photo, roofs, center, *, count=None):
    # This search uses only training buildings and returns an initial hypothesis.
    w = 480
    h = round(w * photo.shape[0] / photo.shape[1])
    gray = cv.resize(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), (w, h))
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return [] if count is not None else None
    lines = lines.reshape(-1, 2, 2)
    delta = lines[:, 1] - lines[:, 0]
    fields = np.zeros((8, h, w), np.uint8)
    for segment, length, vector in zip(lines, np.linalg.norm(delta, axis=1), delta):
        if length < 10:
            continue
        bucket = int(np.rint(np.arctan2(vector[1], vector[0]) * 8 / np.pi)) % 8
        cv.line(fields[bucket], *np.rint(segment).astype(int), 1, 1)
    if not fields.any():
        return [] if count is not None else None
    distances = np.stack([cv.distanceTransform(1 - np.maximum.reduce(
        [fields[(bucket + shift) % 8] for shift in (-1, 0, 1)]), cv.DIST_L2, 3)
        for bucket in range(8)])
    principal = np.array([w/2, h/2])
    fractions = np.linspace(.1, .9, 5)
    points = roofs[:, :1] + fractions[None, :, None] * (roofs[:, 1:] - roofs[:, :1])
    points -= center

    def score(yaw, pitch, fov):
        rot = fit_rotation(yaw, pitch)
        f = w / (2 * np.tan(np.deg2rad(fov / 2)))
        cam = points @ rot.T
        uv = f * cam[..., :2] / np.maximum(cam[..., 2, None], 1) + principal
        delta = uv[:, -1] - uv[:, 0]
        valid = (cam[..., 2] > 10) & (uv[..., 0] > 0) & (uv[..., 0] < w-1)
        valid &= (uv[..., 1] > 0) & (uv[..., 1] < h-1)
        valid &= np.linalg.norm(delta, axis=1)[:, None] > 9
        edge, point = np.where(valid)
        if len(edge) < 45:
            return float("inf")
        xy = np.rint(uv[edge, point]).astype(int)
        x, y = xy.T
        angle = np.arctan2(delta[edge, 1], delta[edge, 0])
        bins = np.rint(angle * 8 / np.pi).astype(int) % 8
        error = np.minimum(distances[bins, y, x], 16)
        third = np.minimum(2, 3*x//w)
        # Equal weight per horizontal third, with a penalty for missing support.
        return np.mean([error[third == i].mean() if np.sum(third == i) >= 12 else 16
                        for i in range(3)])

    grid = [(score(a,b,c), a,b,c) for a in range(0,360,10)
            for b in (-12,-5,2,9) for c in (58,72,85)]
    candidates = []
    coarse_centers = sorted(grid)[:6]
    if count is not None:
        coarse_centers = []
        for candidate in sorted(grid):
            yaw = candidate[1]
            if all(abs((yaw - item[1] + 180) % 360 - 180) >= 16 for item in coarse_centers):
                coarse_centers.append(candidate)
            if len(coarse_centers) >= 2 * count:
                break
    for _, a,b,c in coarse_centers:
        candidates.extend((score(a+da,b+db,c+dc), a+da,b+db,c+dc)
                          for da in (-4,0,4) for db in (-2,0,2) for dc in (-4,0,4))
    if count is not None:
        selected = []
        bearings = []
        for error, a,b,c in sorted(candidates):
            if not np.isfinite(error):
                break
            if any(abs((a - old + 180) % 360 - 180) < 14 for old in bearings):
                continue
            bearings.append(a)
            selected.append((fit_rotation(a,b), photo.shape[1] / (2*np.tan(np.deg2rad(c/2)))))
            if len(selected) == count:
                break
        return selected
    result, a,b,c = min(candidates)
    if not np.isfinite(result):
        return None
    return fit_rotation(a,b), photo.shape[1] / (2*np.tan(np.deg2rad(c/2)))


def step16_source(path, *, audit_roofs=False):
    source = path.read_text()
    start, end = "fit = load(base/'chicago_expanded_camera_fit.json')", "# 1. Load existing global 3D city model"
    first, last = source.index(start), source.index(end)
    setup = '''fit = INPUT_FIT
R = INPUT_ROTATION
C = INPUT_CENTER
f = INPUT_FOCAL
im = INPUT_IMAGE.copy()
h, w = im.shape[:2]
c = np.array([w / 2, h / 2])

'''
    source = source[:first] + setup + source[last:]
    start, end = source.index("def valid_region(P):"), source.index("# 2. Build depth buffer")
    source = source[:start] + '''def valid_region(P):
    x, y = P[..., 0], P[..., 1]
    return (x >= 0) & (x < w) & (y >= 0) & (y < h)

''' + source[end:]
    old = "        source.split(marker,1)[0],"
    replacement = "        source.split(marker,1)[0].replace('edges = json.loads(files[0].read_text())', 'edges = json.loads(Path(' + repr(str(AERIAL_PATH)) + ').read_text())'),"
    if source.count(old) != 1:
        raise ValueError("Step 16 renderer hook has changed.")
    source = source.replace(old, replacement, 1)
    # Filter only the matching stage; all buildings still contribute to depth.
    old = "for a in visible_edges:\n\n    proposals = match(a['projected']) or []"
    if source.count(old) != 1:
        raise ValueError("Step 16 visible-edge matching hook has changed.")
    source = source.replace(old, """for a in visible_edges:

    if not INPUT_ALLOWED(a['building_id']):
        continue
    proposals = match(a['projected']) or []""", 1)
    if audit_roofs:
        hook = "save('corner_links.json',clean)"
        if source.count(hook) != 1:
            raise ValueError("Step 16 export hook has changed.")
        source = source.replace(hook, hook + "\nINPUT_ROOF_AUDIT(globals())", 1)
    return compile(source, str(path), "exec")


def run_match(code, project, directory, photo, pose, model, center, aerial, allowed, *, audit=None):
    directory.mkdir()
    context = dict(INPUT_FIT=model, INPUT_ROTATION=pose[0], INPUT_FOCAL=pose[1],
                   INPUT_CENTER=center, INPUT_IMAGE=photo, INPUT_ALLOWED=allowed,
                   AERIAL_PATH=aerial, INPUT_ROOF_AUDIT=audit, __name__="step16_photo_benchmark")
    argv = sys.argv
    try:
        sys.argv = ["step16", str(project), str(directory)]
        exec(code, context)
    finally:
        sys.argv = argv
    return (read_json(directory/"corner_links.json"), read_json(directory/"automatic_edges.json"),
            read_json(directory/"standalone_line_candidates.json"))


def is_backed(edge, aerial):
    if edge["kind"] != "roof":
        return False
    p = np.asarray(edge["full_world_enu_m"])
    for q in aerial.get(str(edge["building_id"]), ()):
        forward = np.linalg.norm(p - q, axis=1).max()
        reverse = np.linalg.norm(p - q[::-1], axis=1).max()
        if min(forward, reverse) <= 1.0:
            return True
    return False


def observed_rows(corners, edges, aerial=None):
    rows = []
    for corner in corners:
        rows.append((str(corner["building_id"]), np.asarray(corner["world_enu_m"]),
                     np.asarray(corner["observed_px"]), None, 1.))
    for edge in edges:
        observed = np.asarray(edge["observed_px"])
        dx, dy = observed[1] - observed[0]
        magnitude = np.hypot(dx, dy)
        if magnitude <= 1:
            continue
        weight = 1.5 if aerial is not None and is_backed(edge, aerial) else 1.
        rows.append((str(edge["building_id"]), np.asarray(edge["world_enu_m"]),
                     observed[0], np.array([-dy, dx]) / magnitude, weight))
    return rows


def covered_thirds(corners, edges, width):
    x = [corner["observed_px"][0] for corner in corners]
    x.extend(np.mean(np.asarray(edge["observed_px"])[:,0]) for edge in edges)
    return len({min(2, max(0, int(3 * col / width))) for col in x})


def residuals(rows, pose, center, principal, weighted=False):
    errors = []
    for _, world, observed, normal, weight in rows:
        difference = projection(world, pose, center, principal) - observed
        error = difference if normal is None else difference @ normal
        errors.extend(np.ravel(error) * (weight if weighted else 1.))
    return np.asarray(errors)


def fit_pose(rows, initial, center, principal):
    if len({row[0] for row in rows}) < 3 or len(rows) < 6:
        return initial, False
    rot, focal = initial
    limit = np.array([np.deg2rad(3)] * 3 + [.12])

    def unpack(x):
        return Rotation.from_rotvec(x[:3]).as_matrix() @ rot, focal * np.exp(x[3])

    def objective(x):
        return residuals(rows, unpack(x), center, principal, weighted=True)

    fit = least_squares(objective, np.zeros(4), bounds=(-limit, limit),
                        loss="soft_l1", f_scale=4, max_nfev=50)
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 4 or np.any(fit.active_mask):
        return initial, False
    return unpack(fit.x), True


def summarize_pose(row, label, pose, reference_heading):
    forward = pose[0][2]
    bearing = heading(pose)
    row[label+"_heading"] = bearing
    row[label+"_delta_from_original_deg"] = round((bearing-reference_heading+180) % 360-180, 2)
    row[label+"_pitch_deg"] = round(float(np.rad2deg(np.arcsin(np.clip(forward[2], -1, 1)))), 2)
    row[label+"_hfov_deg"] = round(float(np.rad2deg(2*np.arctan(row["working_width_px"]/(2*pose[1])))), 2)


def draw_checks(path, photo, checks, models, center, principal):
    tiles = []
    for name, pose in models:
        canvas = photo.copy()
        for _, world, observed, normal, _ in checks:
            pixels = projection(world, pose, center, principal)
            if not np.all(np.isfinite(pixels)) or np.abs(pixels).max() > 100000:
                continue
            if normal is None:
                cv.circle(canvas, tuple(np.rint(observed).astype(int)), 6, (30,210,255), 2)
                cv.drawMarker(canvas, tuple(np.rint(pixels).astype(int)), (255,220,20))
            else:
                cv.line(canvas, *np.rint(pixels).astype(int), (255,220,20), 2)
        cv.putText(canvas, name, (20,48), cv.FONT_HERSHEY_SIMPLEX, 1.05, (0,0,0), 5, cv.LINE_AA)
        cv.putText(canvas, name, (20,48), cv.FONT_HERSHEY_SIMPLEX, 1.05, (255,255,255), 2, cv.LINE_AA)
        tiles.append(cv.resize(canvas,(960,round(canvas.shape[0]*960/canvas.shape[1]))))
    cv.imwrite(str(path), np.vstack(tiles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("photo_dir", type=Path)
    parser.add_argument("step16", type=Path)
    parser.add_argument("aerial_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from video_calibration import View, fit_relative_sample, reference_camera

    cv.setNumThreads(2)
    reference, model = reference_camera()
    center = -np.asarray(model["rotation_world_to_camera"]).T @ np.asarray(model["translation_world_to_camera_m"])
    rows = read_json(args.aerial_reference)
    train = [r for r in rows if not reserve(r["building_id"]) and r["length_m"] >= 8]
    coarse_edges = np.array([[r["start_enu_m"],r["end_enu_m"]] for r in train])
    backed = defaultdict(list)
    auxiliary = [row for row in rows if row["sector"] in {"W", "NW"}
                 and row["aerial_status"] == "corner_supported_candidate"]
    for row in auxiliary:
        backed[str(row["building_id"])].append(np.array([row["start_enu_m"], row["end_enu_m"]]))
    (args.output/"west_northwest_candidates.json").write_text(json.dumps(auxiliary, indent=2))
    code = step16_source(args.step16)
    reference_heading = heading((np.asarray(model["rotation_world_to_camera"]), model["focal_length_px"]))
    paths = [args.photo_dir/f"20261215_{stamp}.jpg" for stamp in ("090753","090757","090806","090822","090828")]
    report = []
    for path in paths:
        photo = cv.imread(str(path))
        if photo is None:
            raise OSError(f"Could not read {path}")
        h,w = photo.shape[:2]
        photo = cv.resize(photo,(1920,round(h*1920/w)),interpolation=cv.INTER_AREA)
        principal = np.array(photo.shape[1::-1])/2
        direct = None
        for fraction, seed in ((.5,13),(.35,7),(.4,42),(.25,13)):
            cv.setRNGSeed(seed)
            direct = fit_relative_sample(View(path.name,"Video",photo,fraction,0),
                                         {"frame_index":0,"time_from_clip_start_s":0.},
                                         reference, model)
            if direct is not None:
                break
        if direct is not None:
            pose = (np.array(direct["fit"]["rotation_world_to_camera"]), direct["fit"]["focal_length_px"])
        else:
            pose = coarse(photo, coarse_edges, center)
        row = dict(photo=path.name, seed_source="direct_original" if direct else "3d_coarse",
                   status="insufficient_seed", working_width_px=photo.shape[1],
                   map_valid_fit=False, aerial_valid_fit=False,
                   aided_training_roofs=0, train_buildings=0, train_thirds=0, check_buildings=0, check_thirds=0,
                   initial_check_rms_px=None, map_check_rms_px=None, aerial_check_rms_px=None)
        for label in ("initial","map","aerial"):
            for measurement in ("heading","delta_from_original_deg","pitch_deg","hfov_deg"):
                row[label+"_"+measurement] = None
        report.append(row)
        if pose is None:
            continue
        summarize_pose(row,"initial",pose,reference_heading)
        row["status"] = "insufficient_structural_support"
        folder = args.output/path.stem
        folder.mkdir()
        try:
            corners, edges, standalone = run_match(code,args.project,folder/"training",photo,pose,
                                          model,center,args.aerial_reference,lambda b:not reserve(b))
            check_corners, check_edges, _ = run_match(code,args.project,folder/"heldout",photo,pose,
                                                      model,center,args.aerial_reference,reserve)
        except RuntimeError as exc:
            row["status"] = f"matching_unavailable: {exc}"
            continue
        base = observed_rows(corners, edges)
        supported_standalone = [edge for edge in standalone if is_backed(edge, backed)]
        aided_edges = edges + supported_standalone
        aided = observed_rows(corners, aided_edges, backed)
        aerial_count = sum(is_backed(edge, backed) for edge in aided_edges)
        row["aided_training_roofs"] = aerial_count
        row["train_buildings"] = len({r[0] for r in base})
        row["train_thirds"] = covered_thirds(corners,aided_edges,photo.shape[1])
        before, plain_valid = fit_pose(base,pose,center,principal)
        after, aerial_valid = fit_pose(aided,pose,center,principal) if aerial_count else (before,False)
        checks = observed_rows(check_corners, check_edges)
        for label, initial_fit, valid_fit in (("map",before,plain_valid),("aerial",after,aerial_valid)):
            if not valid_fit:
                continue
            # Recompute visible edges after the first update and keep held-out data fixed.
            training_rows = base if label == "map" else aided
            try:
                fresh_corners, fresh_edges, fresh_standalone = run_match(
                    code,args.project,folder/(label+"_rematch"),photo,initial_fit,
                    model,center,args.aerial_reference,lambda b:not reserve(b))
            except RuntimeError:
                summarize_pose(row,label,initial_fit,reference_heading)
                continue
            if label == "aerial":
                fresh_edges += [edge for edge in fresh_standalone if is_backed(edge, backed)]
            fresh = observed_rows(fresh_corners,fresh_edges,backed if label == "aerial" else None)
            refined, valid_update = fit_pose(fresh,initial_fit,center,principal)
            origin_err = residuals(training_rows,initial_fit,center,principal)
            update_err = residuals(training_rows,refined,center,principal)
            if valid_update and np.median(np.abs(update_err)) <= np.median(np.abs(origin_err)):
                initial_fit = refined
            if label == "map":
                before = initial_fit
            else:
                after = initial_fit
            summarize_pose(row,label,initial_fit,reference_heading)
        row["map_valid_fit"], row["aerial_valid_fit"] = plain_valid, aerial_valid
        row["check_buildings"] = len({r[0] for r in checks})
        row["check_thirds"] = covered_thirds(check_corners,check_edges,photo.shape[1])
        models = [("Initial",pose),("3D map",before),("3D map + aerial support",after)]
        if checks:
            for col, (_, candidate) in zip(("initial","map","aerial"),models):
                err = residuals(checks,candidate,center,principal)
                row[col+"_check_rms_px"] = round(float(np.sqrt(np.mean(err**2))),3)
        if aerial_count == 0:
            row["status"] = "no_aerial_roof_correspondence"
        elif (plain_valid and aerial_valid and row["train_thirds"] == 3
              and row["check_buildings"] >= 2 and row["check_thirds"] >= 2):
            row["status"] = ("automatic_check_improved" if row["aerial_check_rms_px"]
                             < row["map_check_rms_px"] else "automatic_check_not_improved")
        draw_checks(folder/"comparison.jpg",photo,checks,models,center,principal)
        print(path.name, row["status"], flush=True)
    with (args.output/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f"Output: {args.output}",flush=True)


if __name__ == "__main__":
    main()
