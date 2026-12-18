"""Find and refine camera orientations using the Desktop Studio's 3D roofs."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from html import escape
from itertools import product
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
import shapely as geo

WIDTH = 1280
SEARCH_WIDTH = 400
FRACTIONS = np.linspace(0, 1, 41)


@dataclass
class Roofs:
    segments: np.ndarray
    building: np.ndarray
    names: list
    reserved: np.ndarray


@dataclass
class Matches:
    roof: np.ndarray
    observed: np.ndarray
    world: np.ndarray
    projected: np.ndarray

    def __len__(self):
        return len(self.roof)


def read_json(path):
    return json.loads(path.read_text())


def angle_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def projection(points, pose, width, height, rotation):
    heading, pitch, roll, fov = pose
    c, s = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
    axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ rotation(heading, pitch)
    xyz = np.einsum("...i,ji->...j", points, axes)
    focal = width / (2 * np.tan(np.deg2rad(fov / 2)))
    return xyz[..., :2] * (focal / np.maximum(xyz[..., 2:3], 1.0)) + [width / 2, height / 2], xyz[..., 2]


def runs(mask):
    breaks = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(breaks == 1), np.flatnonzero(breaks == -1))


def load_roofs(path, center, reserve):
    polygons, bounds, names, identifiers, buildings, segments = [], [], [], [], [], []
    records = read_json(path)
    for record in records:
        vertices = np.array(record["points"], dtype=float)
        count = len(vertices) // 2
        if count < 3 or len(vertices) != 2 * count:
            continue
        footprint, roof = vertices[:count], vertices[count:]
        if not np.isfinite(vertices).all() or not np.allclose(roof[:, :2], footprint[:, :2]):
            continue
        polygon = geo.Polygon(footprint[:, :2]).buffer(0)
        if polygon.is_empty or polygon.covers(geo.Point(center[:2])):
            continue
        top, bottom = np.median(roof[:, 2]), np.min(footprint[:, 2])
        if top <= bottom or not np.allclose(roof[:, 2], top, atol=0.05):
            continue
        polygons.append(polygon)
        bounds.append((bottom, top))
        names.append(record["name"] or str(record["id"]))
        identifiers.append(str(record["id"]))
        shape = polygon.simplify(0.75, preserve_topology=True)
        for part in geo.get_parts(shape):
            ring = np.asarray(part.exterior.coords)
            for a, b in zip(ring[:-1], ring[1:]):
                if np.linalg.norm(b - a) >= 4:
                    buildings.append(len(names) - 1)
                    segments.append([[*a, top], [*b, top]])
    segments = np.asarray(segments)
    if not len(segments):
        raise ValueError("The map has no usable roof geometry.")
    buildings = np.asarray(buildings)
    samples = segments[:, :1] + FRACTIONS[None, :, None] * (segments[:, 1:] - segments[:, :1])
    targets = samples.reshape(-1, 3)
    directions = targets - center
    # The camera center is fixed. Occlusion along these world rays stays the
    # same as orientation changes. Image clipping is updated for every pose.
    rays = geo.linestrings(np.stack((np.broadcast_to(center[:2], (len(targets), 2)),
                                   center[:2] + directions[:, :2] * 0.999), axis=1))
    ray_index, building_index = geo.STRtree(polygons).query(rays, predicate="intersects")
    overlaps = geo.intersection(rays[ray_index], np.asarray(polygons)[building_index])
    parts, indices = geo.get_parts(overlaps, return_index=True)
    coords, owners = geo.get_coordinates(parts, return_index=True)
    queries = ray_index[indices[owners]]
    vectors = directions[queries, :2]
    parameter = ((coords - center[:2]) * vectors).sum(axis=1) / np.maximum((vectors ** 2).sum(axis=1), 1e-9)
    distance_along_ray = center[2] + parameter * directions[queries, 2]
    low = np.full(len(parts), np.inf)
    high = np.full(len(parts), -np.inf)
    np.minimum.at(low, owners, distance_along_ray)
    np.maximum.at(high, owners, distance_along_ray)
    floors, tops = np.asarray(bounds)[building_index[indices]].T
    blocked = (low < tops - 0.45) & (high > floors + 0.1)
    visible = np.ones(len(targets), dtype=bool)
    visible[ray_index[indices[blocked]]] = False
    pieces, source = [], []
    for edge_id, mask in enumerate(visible.reshape(-1, len(FRACTIONS))):
        for start, end in runs(mask):
            if end - start >= 4:
                pieces.append(samples[edge_id, [start, end - 1]] - center)
                source.append(edge_id)
    source = np.asarray(source, dtype=int)
    held = np.asarray([reserve(key) for key in identifiers])
    return len(records), Roofs(np.asarray(pieces), buildings[source], names, held[buildings[source]])


def skyline_profile(segments):
    angles = np.arange(4096) * (2 * np.pi / 4096)
    samples = segments[:, :1] + np.linspace(0, 1, 75)[None, :, None] * (segments[:, 1:] - segments[:, :1])
    x, y, z = samples.reshape(-1, 3).T
    azimuth = np.arctan2(x, y) % (2 * np.pi)
    elev = np.arctan2(z, np.hypot(x, y))
    ceiling = np.zeros_like(angles)
    np.maximum.at(ceiling, np.rint(azimuth * 4096 / (2 * np.pi)).astype(int) % 4096, elev)
    ceiling = np.maximum.reduce([np.roll(ceiling, shift) for shift in (-2, -1, 0, 1, 2)])
    return np.column_stack((np.sin(angles) * np.cos(ceiling),
                            np.cos(angles) * np.cos(ceiling), np.sin(ceiling))) * 1000


def image_lines(image, minimum):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    found = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    if found is None:
        return np.empty((0, 2, 2))
    found = found.reshape(-1, 2, 2).astype(float)
    d = found[:, 1] - found[:, 0]
    length = np.linalg.norm(d, axis=1)
    keep = (length >= minimum) & (np.abs(d[:, 0]) >= 0.45 * length)
    found = found[keep]
    return found[np.argsort(length[keep])[-650:]]


def merge_detections(lines):
    # LSD at different scales can return the same physical line twice.
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    order = np.argsort(-length)
    lines, length, delta = lines[order], length[order], delta[order]
    midpoints = lines.mean(axis=1)
    directions = delta / length[:, None]
    suppressed = np.zeros(len(lines), dtype=bool)
    selected = []
    for i in range(len(lines)):
        if suppressed[i]:
            continue
        selected.append(i)
        diff = midpoints[i + 1:] - midpoints[i]
        axis = directions[i]
        separation = np.abs(diff[:, 0] * axis[1] - diff[:, 1] * axis[0])
        angle = np.abs((directions[i + 1:] * axis).sum(axis=1))
        along = (diff * axis).sum(axis=1)
        half = length[i + 1:] * .5
        shared = np.minimum(along + half, length[i] * .5) - np.maximum(along - half, -length[i] * .5)
        suppressed[i + 1:] |= (separation < 2.4) & (angle > .998) & (shared >= .82 * length[i + 1:])
    return lines[selected]


def sky_observation(image, observed_skyline):
    height = round(image.shape[0] * SEARCH_WIDTH / image.shape[1])
    thumb = cv.resize(image, (SEARCH_WIDTH, height), interpolation=cv.INTER_AREA)
    try:
        y, valid = observed_skyline(thumb)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"  Skyline unavailable, using oriented lines ({type(exc).__name__}).", flush=True)
        return None
    return y, valid


def projected_skyline(skyline, pose, width, height, rotation):
    projected, front = projection(skyline, pose, width, height, rotation)
    projected = projected[front > 20]
    x = np.rint(projected[:, 0]).astype(int)
    visible = (x >= 0) & (x < width)
    profile = np.full(width, np.inf)
    np.minimum.at(profile, x[visible], projected[visible, 1])
    finite = np.isfinite(profile)
    if finite.sum() < width / 5:
        return None
    cols = np.arange(width)
    return np.interp(cols, cols[finite], profile[finite])


def skyline_error(predicted, sky, height):
    if predicted is None or sky is None:
        return None
    observed, valid = sky
    actual = observed[valid]
    expected = predicted[valid]
    # Compare both whole outlines and prominent parts that rise above each
    # outline's horizon. A flat match far below a tower cannot score well.
    actual_rise = np.maximum(0, np.percentile(actual, 75) - actual)
    expected_rise = np.maximum(0, np.percentile(expected, 75) - expected)
    peak = np.maximum(actual_rise, expected_rise)
    weights = 1 + 3 * np.minimum(1, peak / max(1., .13 * height))
    error = np.abs(expected - actual)
    return float(np.average(np.minimum(error, .35 * height), weights=weights))


def plot_skyline(image, path, sky, skyline, pose, rotation):
    w = SEARCH_WIDTH
    h = round(image.shape[0] * w / image.shape[1])
    preview = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    expected = projected_skyline(skyline, pose, w, h, rotation)
    if expected is None or sky is None:
        return
    observed, valid = sky
    for profile, color in ((observed, (40, 208, 255)), (expected, (255, 195, 30))):
        for col in np.flatnonzero(valid & (profile >= 0) & (profile < h)):
            cv.circle(preview, (int(col), int(round(profile[col]))), 1, color, -1)
    cv.imwrite(str(path), preview)


def search_poses(image, lines, training, skyline, sky, rotation):
    width = SEARCH_WIDTH
    scale = width / image.shape[1]
    height = round(image.shape[0] * scale)
    fields = np.zeros((12, height, width), dtype=np.uint8)
    for line in lines * scale:
        a, b = np.rint(line).astype(int)
        angle = np.arctan2(*(b - a)[::-1])
        bucket = int(np.round(angle * 12 / np.pi)) % 12
        cv.line(fields[bucket], a, b, 1, 1)
    distances = np.stack([cv.distanceTransform(1 - np.maximum.reduce(
        [fields[(bucket + shift) % 12] for shift in (-1, 0, 1)]), cv.DIST_L2, 3)
        for bucket in range(12)])
    fractions = np.linspace(0, 1, 6)
    samples = training[:, :1] + fractions[None, :, None] * (training[:, 1:] - training[:, :1])

    def score(pose):
        pixels, depth = projection(samples, pose, width, height, rotation)
        d = pixels[:, -1] - pixels[:, 0]
        lengths = np.linalg.norm(d, axis=1)
        inside = (depth > 3) & (pixels[..., 0] >= 2) & (pixels[..., 0] < width - 2)
        inside &= (pixels[..., 1] >= 2) & (pixels[..., 1] < height - 2)
        inside &= (lengths[:, None] >= 9) & (np.abs(d[:, :1]) >= .45 * lengths[:, None])
        edge, sample = np.where(inside)
        if len(edge) < 15:
            return 40.
        x, y = np.rint(pixels[edge, sample]).astype(int).T
        bucket = np.rint(np.arctan2(d[edge, 1], d[edge, 0]) * (12 / np.pi)).astype(int) % 12
        errors = np.minimum(distances[bucket, y, x], 14)
        thirds = 3 * x // width
        # Penalize empty areas and reward support at different image columns.
        line_cost = np.mean([np.mean(np.sort(errors[thirds == i])[:max(8, int((thirds == i).sum() * .65))])
                             if (thirds == i).sum() >= 6 else 14. for i in range(3)])
        if sky is None:
            return float(line_cost)
        estimate = projected_skyline(skyline, pose, width, height, rotation)
        error = skyline_error(estimate, sky, height)
        return float(line_cost + 0.58 * error) if error is not None else 40.

    grid = product(range(0, 360, 8), (-16, -10, -4, 2, 8, 14), (-6, 0, 6), (48, 63, 78, 94))
    scored = sorted((score(pose), pose) for pose in grid)
    centers = []
    for cost, pose in scored:
        if cost >= 40:
            break
        if all(angle_gap(pose[0], existing[0]) >= 15 for existing in centers):
            centers.append(pose)
        if len(centers) == 10:
            break
    local = set()
    for center in centers:
        for delta in product((-4, 0, 4), (-2, 0, 2), (-3, 0, 3), (-6, 0, 6)):
            local.add(tuple(np.asarray(center) + delta))
    ranked = sorted((score(pose), pose) for pose in local)
    selected = []
    for cost, pose in ranked:
        if all(angle_gap(pose[0], old[1][0]) >= 10 or
               (abs(pose[3] - old[1][3]) >= 14 and abs(pose[1] - old[1][1]) >= 4)
               for old in selected):
            selected.append((cost, pose))
        if len(selected) == 10:
            break
    return selected, score


def project_visible(segments, pose, width, height, rotation):
    samples = segments[:, :1] + FRACTIONS[None, :, None] * (segments[:, 1:] - segments[:, :1])
    pixels, depth = projection(samples, pose, width, height, rotation)
    inside = (depth > 2) & (pixels[..., 0] >= 6) & (pixels[..., 0] < width - 6)
    inside &= (pixels[..., 1] >= 6) & (pixels[..., 1] < height - 6)
    ids = np.flatnonzero(inside.sum(axis=1) >= 2)
    start = np.argmax(inside[ids], axis=1)
    stop = inside.shape[1] - 1 - np.argmax(inside[ids, ::-1], axis=1)
    image = pixels[ids[:, None], np.column_stack((start, stop))]
    world = samples[ids[:, None], np.column_stack((start, stop))]
    delta = image[:, 1] - image[:, 0]
    length = np.linalg.norm(delta, axis=1)
    usable = (length >= 22) & (np.abs(delta[:, 0]) >= .45 * length)
    return ids[usable], image[usable], world[usable]


def match_lines(roofs, lines, pose, shape, rotation, band, reserved=False, forbidden=()):
    height, width = shape
    ids, image, world = project_visible(roofs.segments, pose, width, height, rotation)
    include = roofs.reserved[ids] == reserved
    ids, image, world = ids[include], image[include], world[include]
    available = np.flatnonzero(~np.isin(np.arange(len(lines)), list(forbidden)))
    if not len(ids) or not len(available):
        return Matches(ids[:0], available[:0], world[:0], image[:0])
    observed = lines[available]
    tangent = observed[:, 1] - observed[:, 0]
    lengths = np.linalg.norm(tangent, axis=1)
    tangent /= lengths[:, None]
    normals = tangent[:, ::-1] * [-1, 1]
    d = image[:, 1] - image[:, 0]
    projected_lengths = np.linalg.norm(d, axis=1)
    tangential = np.einsum("ik,jk->ij", d / projected_lengths[:, None], tangent)
    angle = np.rad2deg(np.arccos(np.abs(tangential).clip(0, 1)))
    # Check angle, perpendicular offset and overlap on finite segments.
    displacement = image[:, None, :, :] - observed[None, :, :1, :]
    along = np.einsum("ijkd,jd->ijk", displacement, tangent)
    perpendicular = np.einsum("ijkd,jd->ijk", displacement, normals)
    distance = np.abs(perpendicular).mean(axis=2)
    overlap = (np.minimum(along.max(axis=2), lengths) - np.maximum(along.min(axis=2), 0)).clip(0)
    relative_overlap = overlap / np.minimum(projected_lengths[:, None], lengths)
    excess = np.abs((along.max(axis=2) + along.min(axis=2) - lengths) / 2)
    score = distance + .35 * angle + 7 * (1 - relative_overlap) + .015 * excess
    possible = (angle <= 7) & (distance <= band) & (overlap >= 16) & (relative_overlap >= .63)
    possible &= (overlap >= .29 * np.maximum(projected_lengths[:, None], lengths))
    score[~possible] = np.inf
    best = np.argmin(score, axis=1)
    ordered = np.argsort(score[np.arange(len(ids)), best])
    selected, image_ids, buildings_seen = [], set(), Counter()
    for i in ordered:
        j = best[i]
        if not np.isfinite(score[i, j]):
            break
        if j in image_ids or buildings_seen[roofs.building[ids[i]]] >= 3:
            continue
        # Reject near-equal parallel alternatives on visibly different lines.
        tied = np.flatnonzero(score[i] <= score[i, j] + 1.7)
        separation = np.abs(((observed[tied].mean(axis=1) - observed[j].mean(axis=0)) * normals[j]).sum(axis=1))
        if np.any(separation >= 3.5):
            continue
        selected.append(i)
        image_ids.add(j)
        buildings_seen[roofs.building[ids[i]]] += 1
    selected = np.asarray(selected, dtype=int)
    return Matches(ids[selected], available[best[selected]], world[selected], image[selected])


def match_stats(matches, roofs, width):
    buildings = np.unique(roofs.building[matches.roof])
    x = matches.projected.mean(axis=1)[:, 0]
    thirds = len(set((3 * x / width).astype(int)))
    span = float(np.ptp(x) / width) if len(x) else 0.
    return {"edges": len(matches), "buildings": len(buildings), "thirds": thirds, "x_span": span}


def line_residuals(matches, lines, pose, shape, rotation):
    h, w = shape
    observed = lines[matches.observed]
    tangents = observed[:, 1] - observed[:, 0]
    length = np.linalg.norm(tangents, axis=1)
    tangents /= length[:, None]
    normals = tangents[:, ::-1] * [-1, 1]
    projected, depth = projection(matches.world, pose, w, h, rotation)
    offset = projected - observed[:, :1]
    transverse = np.einsum("ijk,ik->ij", offset, normals)
    along = np.einsum("ijk,ik->ij", offset, tangents)
    longitudinal = np.column_stack((np.maximum(0, -along.max(axis=1)),
                                    np.maximum(0, along.min(axis=1) - length)))
    return transverse, longitudinal, depth


def frozen_rms(matches, lines, pose, shape, rotation):
    if not len(matches):
        return None
    transverse, longitudinal, depth = line_residuals(matches, lines, pose, shape, rotation)
    if np.any(depth <= 2):
        return None
    return float(np.sqrt(np.mean(transverse ** 2 + longitudinal ** 2)))


def refine(roofs, lines, initial, shape, rotation):
    pose = np.array(initial, dtype=float)
    trail = []
    height, width = shape
    for band in (24., 16., 12., 8., 6.):
        matched = match_lines(roofs, lines, pose, shape, rotation, band)
        stats = match_stats(matched, roofs, width)
        entry = {"search_band_px": band, **stats, "updated": False}
        trail.append(entry)
        if stats["buildings"] < 3 or stats["thirds"] < 2:
            continue
        group = roofs.building[matched.roof]
        counts = Counter(group)
        weights = np.array([1 / np.sqrt(counts[key]) for key in group])[:, None]
        observed = lines[matched.observed]
        vectors = observed[:, 1] - observed[:, 0]
        line_length = np.linalg.norm(vectors, axis=1)
        axis = vectors / line_length[:, None]
        measured_length = np.linalg.norm(matched.projected[:, 1] - matched.projected[:, 0], axis=1)
        measured_along = np.einsum("ijk,ik->ij", matched.projected - observed[:, :1], axis)
        close_ends = (np.abs(measured_along.min(axis=1)) <= band)
        close_ends &= (np.abs(measured_along.max(axis=1) - line_length) <= band)
        close_ends &= (measured_length > .74 * line_length) & (measured_length < 1.35 * line_length)

        def residual(candidate):
            transverse, longitudinal, depth = line_residuals(matched, lines, candidate, shape, rotation)
            endpoints, _ = projection(matched.world[close_ends], candidate, width, height, rotation)
            along = np.einsum("ijk,ik->ij", endpoints - observed[close_ends, :1], axis[close_ends])
            ends = np.column_stack((along.min(axis=1), along.max(axis=1) - line_length[close_ends]))
            return np.r_[(transverse * weights).ravel(), (longitudinal * weights).ravel(),
                         (ends * weights[close_ends] * .43).ravel(),
                         np.maximum(2 - depth, 0).ravel() * 20,
                         (candidate - pose) * np.array([1.5, .8, 1., .38])]

        extent = [4, 2.5, 2.5, 6]
        lower = np.maximum(pose - extent, [-30, -35, -22, 32])
        upper = np.minimum(pose + extent, [390, 35, 22, 122])
        fit = least_squares(residual, pose, bounds=(lower, upper), loss="soft_l1",
                            f_scale=3., x_scale=[3, 2, 2, 6], max_nfev=35)
        new_matches = match_lines(roofs, lines, fit.x, shape, rotation, band)
        after = match_stats(new_matches, roofs, width)
        if (fit.cost < np.sum(9 * (np.sqrt(1 + (residual(pose) / 3) ** 2) - 1))
                and after["buildings"] >= max(3, stats["buildings"] - 1)
                and after["thirds"] >= stats["thirds"]):
            pose = fit.x
            entry["updated"] = True
        entry["heading_deg"] = float(pose[0] % 360)
    matches = match_lines(roofs, lines, pose, shape, rotation, 8)
    return pose, matches, trail


def pose_values(pose):
    if pose is None:
        return None
    return dict(zip(("heading_deg", "pitch_deg", "roll_deg", "horizontal_fov_deg"),
                    map(float, [pose[0] % 360, *pose[1:]])))


def check_projection(matches, pose, shape, rotation):
    height, width = shape
    image, _ = projection(matches.world, pose, width, height, rotation)
    return Matches(matches.roof, matches.observed, matches.world, image)


def annotate(image, output, visible, fit, check, lines, heading, status):
    preview = image.copy()
    for segment in visible:
        cv.line(preview, *np.rint(segment).astype(int), (145, 145, 145), 1, cv.LINE_AA)
    for matches, col in ((fit, (255, 195, 30)), (check, (245, 52, 226))):
        for predicted, observed in zip(matches.projected, lines[matches.observed]):
            cv.line(preview, *np.rint(predicted).astype(int), col, 2, cv.LINE_AA)
            cv.line(preview, *np.rint(observed).astype(int), (40, 208, 255), 1, cv.LINE_AA)
    cv.rectangle(preview, (0, 0), (preview.shape[1], 34), (28, 28, 28), -1)
    cv.putText(preview, f"{status} | {heading % 360:.1f} deg", (10, 23),
               cv.FONT_HERSHEY_SIMPLEX, .59, (255, 255, 255), 1, cv.LINE_AA)
    if not cv.imwrite(str(output), preview):
        raise OSError(f"Could not save {output}")


def process(path, directory, roofs, skyline, sky_function, rotation):
    original = cv.imread(str(path))
    if original is None:
        raise ValueError(f"Could not decode {path}")
    width = min(original.shape[1], WIDTH)
    image = cv.resize(original, (width, round(original.shape[0] * width / original.shape[1])),
                      interpolation=cv.INTER_AREA)
    shape = image.shape[:2]
    del original
    # Run LSD at working resolution and at search resolution so a building's
    # main roof has a chance to survive fragmented fine-texture detections.
    fine = image_lines(image, 17)
    coarse_width = min(640, width)
    coarse_height = round(shape[0] * coarse_width / width)
    small = cv.resize(image, (coarse_width, coarse_height), interpolation=cv.INTER_AREA)
    large_segments = image_lines(small, 14) * [width / coarse_width, shape[0] / coarse_height]
    lines = merge_detections(np.concatenate((fine, large_segments)))
    sky = sky_observation(image, sky_function)
    seeds, coarse_score = search_poses(image, lines, roofs.segments[~roofs.reserved], skyline, sky, rotation)
    report = {"photo": path.name, "working_width_px": width, "sky_used": sky is not None,
              "detected_lines": len(lines), "hypotheses": [], "status": "NO_DIRECTION_CANDIDATE"}
    options = []
    for cost, initial in seeds:
        pose, fit, trace = refine(roofs, lines, initial, shape, rotation)
        stats = match_stats(fit, roofs, width)
        rms = frozen_rms(fit, lines, pose, shape, rotation)
        after = coarse_score(pose)
        rank = (after + .30 * (rms if rms is not None else 9.)
                + 2.6 * (3 - stats["thirds"]) + 5.0 * max(0, .5 - stats["x_span"])
                - .28 * min(stats["buildings"], 13))
        hypothesis = {"initial": pose_values(initial), "refined": pose_values(pose),
                      "initial_cost": cost, "refined_cost": after, "training_rank": rank,
                      "train_rms_px": rms, "train": stats, "iterations": trace}
        report["hypotheses"].append(hypothesis)
        options.append((rank, initial, pose, fit, hypothesis))
    if not options:
        cv.imwrite(str(directory / "input.jpg"), image)
        return report
    options.sort(key=lambda row: row[0])
    rank, initial, pose, fit, chosen = options[0]
    alternate = next((v for v in options[1:] if angle_gap(pose[0], v[2][0]) > 12), None)
    margin = float(alternate[0] - rank) if alternate is not None else None
    # Freeze held-out line identities at the initial pose for a paired before/
    # after metric. The final support check also looks for fresh visible roofs.
    before_fit = match_lines(roofs, lines, initial, shape, rotation, 24)
    frozen = match_lines(roofs, lines, initial, shape, rotation, 20, reserved=True,
                         forbidden=set(before_fit.observed) | set(fit.observed))
    check = match_lines(roofs, lines, pose, shape, rotation, 8, reserved=True, forbidden=fit.observed)
    check_stats = match_stats(check, roofs, width)
    prior_rms = frozen_rms(frozen, lines, initial, shape, rotation)
    post_rms = frozen_rms(frozen, lines, pose, shape, rotation)
    stats = chosen["train"]
    search_height = round(shape[0] * SEARCH_WIDTH / width)
    estimated_sky = projected_skyline(skyline, pose, SEARCH_WIDTH, search_height, rotation)
    sky_loss = skyline_error(estimated_sky, sky, search_height)
    status = "LOW_SUPPORT"
    if (stats["buildings"] >= 4 and stats["thirds"] == 3 and stats["x_span"] >= .50
            and check_stats["buildings"] >= 2 and check_stats["thirds"] >= 2
            and chosen["train_rms_px"] <= 6):
        status = "AMBIGUOUS_HEADING"
        if margin is not None and margin >= 1.0:
            status = "MAP_SUPPORTED"
            if sky_loss is not None and sky_loss > .065 * search_height:
                status = "SKYLINE_MISMATCH"
            elif prior_rms is not None and post_rms is not None and post_rms > prior_rms + 1.0:
                status = "HOLDOUT_WORSENED"
            elif len(set(roofs.building[frozen.roof])) < 2:
                status = "LOW_HOLDOUT_SUPPORT"
    report.update(status=status, candidate=chosen["refined"], initial=chosen["initial"],
                  train=stats, check=check_stats, competing_score_gap=margin, skyline_error_px_at_400=sky_loss,
                  final_check_rms_px=frozen_rms(check, lines, pose, shape, rotation),
                  paired_check=match_stats(frozen, roofs, width),
                  before_paired_check_rms_px=prior_rms, after_paired_check_rms_px=post_rms,
                  applied_iterations=sum(item["updated"] for item in chosen["iterations"]),
                  checked_buildings=[roofs.names[i] for i in sorted(set(roofs.building[check.roof]))])
    for label, model, training, checks in (("initial", initial, before_fit, frozen),
                                             ("refined", pose, fit, check)):
        _, visible, _ = project_visible(roofs.segments, model, width, shape[0], rotation)
        annotate(image, directory / f"{label}.jpg", visible, training, checks, lines, model[0], status)
    plot_skyline(image, directory / "skyline.jpg", sky, skyline, pose, rotation)
    return report


def fmt(value, suffix=""):
    return "—" if value is None else f"{value:.2f}{suffix}"


def save_results(output, reports, metadata):
    (output / "report.json").write_text(json.dumps({"map": metadata, "photos": reports}, indent=2,
                                                     allow_nan=False) + "\n")
    columns = ("photo", "status", "initial_heading_deg", "candidate_heading_deg",
               "candidate_pitch_deg", "candidate_hfov_deg", "training_buildings", "training_thirds",
               "heldout_buildings", "heldout_thirds", "paired_heldout_buildings",
               "before_paired_rms_px", "after_paired_rms_px", "final_check_rms_px", "updates")
    cards, csv_rows = [], []
    for report in reports:
        path = Path(report["photo"])
        initial, final = report.get("initial") or {}, report.get("candidate") or {}
        train, check, paired = (report.get(key, {}) for key in ("train", "check", "paired_check"))
        before = report.get("before_paired_check_rms_px")
        after = report.get("after_paired_check_rms_px")
        final_rms = report.get("final_check_rms_px")
        status = report["status"]
        csv_rows.append([path.name, status, initial.get("heading_deg"), final.get("heading_deg"),
                         final.get("pitch_deg"), final.get("horizontal_fov_deg"), train.get("buildings"),
                         train.get("thirds"), check.get("buildings"), check.get("thirds"), paired.get("buildings"),
                         before, after, final_rms, report.get("applied_iterations")])
        images = []
        for label, filename in (("Initial candidate", "initial.jpg"), ("After refinement", "refined.jpg"),
                                ("Input", "input.jpg")):
            relative = Path(path.stem) / filename
            if (output / relative).is_file():
                images.append(f'<figure><a href="{escape(relative.as_posix())}"><img loading="lazy" '
                              f'src="{escape(relative.as_posix())}" alt="{label}"></a><figcaption>{label}</figcaption></figure>')
        details = []
        for candidate in sorted(report["hypotheses"], key=lambda item: item["training_rank"]):
            value = candidate["refined"]
            details.append(f'<li>{fmt(value["heading_deg"], "°")} heading · {fmt(value["pitch_deg"], "°")} pitch'
                           f' · {fmt(value["horizontal_fov_deg"], "°")} FOV · {fmt(candidate["training_rank"])} score</li>')
        skyline_link = Path(path.stem) / "skyline.jpg"
        outline = (f'<a href="{escape(skyline_link.as_posix())}">Skyline comparison</a> · '
                   if (output / skyline_link).is_file() else "")
        cards.append(f'''<section><h2>{escape(path.name)} <small>{escape(status.replace("_", " ").title())}</small></h2>
<p>Candidate heading {fmt(initial.get("heading_deg"), "°")} → {fmt(final.get("heading_deg"), "°")}
 · Pitch {fmt(final.get("pitch_deg"), "°")} · Horizontal FOV {fmt(final.get("horizontal_fov_deg"), "°")}</p>
<p>Training buildings {train.get("buildings", 0)} · Image thirds {train.get("thirds", 0)}/3
 · Held-out buildings {check.get("buildings", 0)} · Updates {report.get("applied_iterations", 0)}</p>
<p>Paired held-out line RMS {fmt(before, " px")} → {fmt(after, " px")}
 · {paired.get("buildings", 0)} buildings · Heading score gap {fmt(report.get("competing_score_gap"))}</p>
<div>{''.join(images)}</div>
<p>{outline}Skyline error {fmt(report.get("skyline_error_px_at_400"), " px")} at 400 px width</p>
<details><summary>Direction candidates</summary><ol>{''.join(details)}</ol></details></section>''')
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(csv_rows)
    accepted = sum(r["status"] == "MAP_SUPPORTED" for r in reports)
    (output / "index.html").write_text(f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chicago 3D Map Calibration</title><style>
*{{box-sizing:border-box}}body{{background:#edf0ee;color:#172523;font:16px system-ui;margin:0}}
main{{max-width:1480px;margin:auto;padding:2rem}}h1{{font-size:clamp(2.2rem,5vw,4rem);margin:0}}
h2{{font-size:1.1rem;display:flex;align-items:center;justify-content:space-between;gap:1em;margin:0}}
small{{font-size:.8rem;background:#e4eeeb;padding:.35rem .55rem;border-radius:.3rem;text-align:center}}
section{{border:1px solid #ccd9d4;background:white;border-radius:.65rem;padding:1.15rem;margin:1rem 0}}
section div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:1rem}}
p{{color:#405450}}figure{{margin:0}}img{{display:block;width:100%;border-radius:.35rem}}figcaption{{padding:.4rem 0}}
a{{color:#136359}}@media(max-width:650px){{main{{padding:1rem}}}}
</style></head><body><main>
<h1>Chicago 3D Map Calibration</h1>
<p>{metadata["input_buildings"]} building records · Full compass search · {accepted}/{len(reports)} passed map consistency checks</p>
<p>Gray: visible mapped roofs. Cyan: fitted roofs. Magenta: held-out roofs. Amber: detected lines.</p>
<p>Line RMS uses resized image pixels. Heading accuracy requires independent ground truth.</p>
<p><a href="summary.csv">Summary CSV</a> · <a href="report.json">Full diagnostics</a></p>
{''.join(cards)}
</main></body></html>''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    nonexistent = [str(path) for path in args.photos if not path.is_file()]
    if nonexistent:
        parser.error("Photo files not found: " + ", ".join(nonexistent))
    if len({path.stem for path in args.photos}) != len(args.photos):
        parser.error("Use distinct photo filenames.")
    base = args.studio.resolve()
    project = base / "multiview_geometry"
    sys.path[:0] = [str(base / "studio"), str(project)]
    from benchmark_west_roofs import fit_rotation, reserve
    from benchmark_west_roofs_v3 import observed_skyline

    cv.setNumThreads(2)
    state = base / "studio" / "reference-session.json"
    if state.exists():
        model = read_json(state)["model"]
    else:
        model = read_json(project / "projects/chicago_arkadia/chicago_expanded_camera_fit.json")
    center = -np.asarray(model["rotation_world_to_camera"]).T @ np.asarray(
        model["translation_world_to_camera_m"]).reshape(3)
    map_path = project / "projects/hybrid_map/hybrid_volumes.json"
    count, roofs = load_roofs(map_path, center, reserve)
    if not len(roofs.segments) or not (~roofs.reserved).any():
        parser.error("No visible training roofs at the saved camera center.")
    skyline = skyline_profile(roofs.segments[~roofs.reserved])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"input_buildings": count, "visible_roof_pieces": len(roofs.segments),
                "heldout_roof_pieces": int(roofs.reserved.sum()), "center_enu_m": center.tolist(),
                "world_origin": model["world_origin"], "fixed_center": True}
    print(f"{count} map buildings · {len(roofs.segments)} visible roof pieces from the saved center", flush=True)
    reports = []
    for path in args.photos:
        directory = output / path.stem
        directory.mkdir()
        print(f"Searching {path.name} ...", flush=True)
        report = process(path, directory, roofs, skyline, observed_skyline, fit_rotation)
        reports.append(report)
        save_results(output, reports, metadata)
        heading = (report.get("candidate") or {}).get("heading_deg")
        print(f"  {report['status']}  |  candidate {fmt(heading, '°')}"
              f"  |  {len(report['hypotheses'])} headings tested", flush=True)
    print(output / "index.html", flush=True)


if __name__ == "__main__":
    main()
