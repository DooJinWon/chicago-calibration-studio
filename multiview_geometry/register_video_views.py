"""Find corresponding scene features across video clips and recover supported map points."""

import argparse
import csv
import json
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from analyze_video import fit_sample, video_group
from auto_match import PROJECT, features, ratio_matches, resize_gray, transfer_landmarks


MIN_FIT_POINTS = 14
MIN_CHECK_POINTS = 6
MAX_ERROR_PX = 4.0
MIN_AREA_FRACTION = 0.004
MIN_CHECK_AREA_FRACTION = 0.001


@dataclass
class View:
    name: str
    group: str
    image: np.ndarray
    sky_fraction: float
    frame_index: int = None
    keypoints: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.gray, self.scale = resize_gray(cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY))
        height, width = self.gray.shape
        if self.group == "Reference":
            bounds = np.rint([0.09 * width, 0.31 * height, 0.92 * width, 0.80 * height]).astype(int)
        else:
            bounds = [0, round(self.sky_fraction * height), width, height]
        left, top, right, bottom = bounds
        self.mask = np.zeros_like(self.gray)
        self.mask[top:bottom, left:right] = 255

    def detect(self, normalization):
        if normalization not in self.keypoints:
            image = self.gray
            if normalization == "clahe":
                image = cv2.createCLAHE(clipLimit=3, tileGridSize=(12, 8)).apply(image)
            points, descriptors = features(image, self.mask, max_features=12000, contrast_threshold=0.008)
            self.keypoints[normalization] = (np.float32([point.pt for point in points]), descriptors)
        return self.keypoints[normalization]

    def describe(self):
        height, width = self.image.shape[:2]
        return {"file": self.name, "group": self.group, "frame_index": self.frame_index,
                "width_px": width, "height_px": height}


@dataclass
class Registration:
    source: int
    target: int
    transform: np.ndarray
    fit_source: np.ndarray
    fit_target: np.ndarray
    check_source: np.ndarray
    check_target: np.ndarray
    fit_rms: float
    check_rms: float
    normalization: str
    check_candidates: int

    def describe(self, views):
        first, second = views[self.source], views[self.target]
        native_transform = (
            np.diag([*np.reciprocal(second.scale), 1]) @ self.transform @ np.diag([*first.scale, 1])
        )
        return {
            "source": first.name, "target": second.name,
            "normalization": self.normalization,
            "source_to_target_homography": (native_transform / np.linalg.norm(native_transform)).tolist(),
            "fit_count": len(self.fit_source), "check_count": len(self.check_source),
            "check_candidates": self.check_candidates,
            "fit_rms_px_at_working_resolution": self.fit_rms,
            "check_rms_px_at_working_resolution": self.check_rms,
            "fit_pairs": np.column_stack((self.fit_source / first.scale, self.fit_target / second.scale)).tolist(),
            "check_pairs": np.column_stack(
                (self.check_source / first.scale, self.check_target / second.scale)
            ).tolist(),
        }

    def propagate(self, source, views, pairs):
        if source == self.source:
            target, transform, inliers = self.target, self.transform, self.fit_source
        else:
            target, transform, inliers = self.source, np.linalg.inv(self.transform), self.fit_target
        first, second = views[source], views[target]
        matched = transfer_landmarks(
            pairs, first.gray, first.scale, second.gray, second.scale,
            transform, inliers, cv2.convexHull(inliers),
        )
        return [{**pair, "id": pair["automatic_match"]["reference_pair_id"]} for pair in matched]


def sample_view(path, sky_fraction):
    capture = cv2.VideoCapture(str(path))
    try:
        index = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 2
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError("Could not decode the middle frame.")
    return View(path.name, video_group(path.name), image, sky_fraction, index)


def projection_errors(points, targets, transform):
    projected = cv2.perspectiveTransform(points[:, None, :], transform)[:, 0, :]
    return np.linalg.norm(projected - targets, axis=1)


def spatial_support(points, image):
    return cv2.contourArea(cv2.convexHull(points)) / image.size


def unique_locations(mutual, before, after):
    used_before, used_after = set(), set()
    for i, j in mutual:
        first = tuple(np.rint(before[i]).astype(int))
        second = tuple(np.rint(after[j]).astype(int))
        if first in used_before or second in used_after:
            continue
        used_before.add(first)
        used_after.add(second)
        yield i, j


def registration(views, first, second, normalization):
    source, target = views[first], views[second]
    before, source_desc = source.detect(normalization)
    after, target_desc = target.detect(normalization)
    if min(len(before), len(after)) < MIN_FIT_POINTS + MIN_CHECK_POINTS:
        return None
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=96))
    forward = ratio_matches(matcher, source_desc, target_desc, 0.86)
    reverse = ratio_matches(matcher, target_desc, source_desc, 0.86)
    mutual = list(unique_locations(((i, j) for i, j in forward.items() if reverse.get(j) == i), before, after))
    if len(mutual) < MIN_FIT_POINTS + MIN_CHECK_POINTS:
        return None
    a, b = np.array(mutual)[np.random.default_rng(7).permutation(len(mutual))].T
    before, after = before[a], after[b]
    split = max(MIN_CHECK_POINTS, len(mutual) // 4)
    transform, mask = cv2.findHomography(before[split:], after[split:], cv2.USAC_MAGSAC, MAX_ERROR_PX,
                                         maxIters=12000, confidence=0.999)
    if transform is None or not np.isfinite(transform).all() or np.linalg.matrix_rank(transform) != 3:
        return None
    fit = mask.ravel().astype(bool)
    if fit.sum() < MIN_FIT_POINTS or fit.mean() < 0.20:
        return None
    fit_a, fit_b = before[split:][fit], after[split:][fit]
    if min(spatial_support(fit_a, source.gray), spatial_support(fit_b, target.gray)) < MIN_AREA_FRACTION:
        return None
    check = projection_errors(before[:split], after[:split], transform)
    inverse = projection_errors(after[:split], before[:split], np.linalg.inv(transform))
    verified = (check <= MAX_ERROR_PX) & (inverse <= MAX_ERROR_PX)
    if verified.sum() < MIN_CHECK_POINTS or verified.mean() < 0.20:
        return None
    check_a, check_b = before[:split][verified], after[:split][verified]
    if min(spatial_support(check_a, source.gray), spatial_support(check_b, target.gray)) < MIN_CHECK_AREA_FRACTION:
        return None
    return Registration(
        first, second, transform, fit_a, fit_b, check_a, check_b,
        float(np.sqrt(np.mean(np.square(projection_errors(fit_a, fit_b, transform))))),
        float(np.sqrt(np.mean(np.square(check[verified])))), normalization, split,
    )


def map_routes(views, links, seed_pairs):
    graph = [[] for _ in views]
    for link in sorted(links, key=lambda link: len(link.check_source), reverse=True):
        graph[link.source].append(link)
        graph[link.target].append(link)
    routes = {0: ([views[0].name], seed_pairs)}
    visits = deque([0])
    while visits:
        index = visits.popleft()
        path, pairs = routes[index]
        for link in graph[index]:
            neighbor = link.target if index == link.source else link.source
            if neighbor in routes:
                continue
            mapped = link.propagate(index, views, pairs)
            routes[neighbor] = (path + [views[neighbor].name], mapped)
            visits.append(neighbor)
    return graph, routes


def write_preview(views, link, output):
    first, second = views[link.source], views[link.target]
    height = max(first.gray.shape[0], second.gray.shape[0])
    offset = first.gray.shape[1]
    canvas = np.zeros((height, offset + second.gray.shape[1], 3), dtype=np.uint8)
    for view, left in [(first, 0), (second, offset)]:
        h, w = view.gray.shape
        canvas[:h, left:left + w] = cv2.resize(view.image, (w, h))
    for a, b in zip(link.check_source, link.check_target):
        x, y = np.rint(a).astype(int)
        u, v = np.rint(b).astype(int)
        cv2.line(canvas, (x, y), (u + offset, v), (65, 192, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 4, (65, 235, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (u + offset, v), 4, (65, 235, 255), 2, cv2.LINE_AA)
    return cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 91])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="An MP4 file or folder of MP4 clips.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sky-fraction", type=float, default=0.5,
                        help="Fraction of each video frame to ignore from the top (default: 0.5).")
    args = parser.parse_args()
    if not 0 <= args.sky_fraction < 1:
        parser.error("--sky-fraction must be at least 0 and smaller than 1.")
    paths = sorted(args.source.glob("*.mp4")) if args.source.is_dir() else [args.source]
    if not paths or any(not path.is_file() or path.suffix.lower() != ".mp4" for path in paths):
        parser.error("Choose an MP4 file or a folder of MP4 clips.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference_file = PROJECT / "chicago_frame.png"
    reference = cv2.imread(str(reference_file))
    if reference is None:
        parser.error("The bundled Chicago reference image is missing.")
    pairs = json.loads((PROJECT / "chicago_correspondences_expanded.json").read_text())["frames"][0]["pairs"]
    views = [View(reference_file.name, "Reference", reference, args.sky_fraction)]
    failures = []
    for path in paths:
        try:
            views.append(sample_view(path, args.sky_fraction))
        except ValueError as error:
            failures.append({"file": path.name, "group": video_group(path.name),
                             "status": "decode_failed", "reason": str(error)})
    links = []
    for first, second in combinations(range(len(views)), 2):
        link = registration(views, first, second, "raw") or registration(views, first, second, "clahe")
        if link:
            links.append(link)
            print(f"{views[first].name} → {views[second].name}: {len(link.check_source)} held-out points", flush=True)
    graph, routes = map_routes(views, links, pairs)
    clips = list(failures)
    for index, view in enumerate(views[1:], 1):
        path, mapped = routes.get(index, ([], []))
        sample = {**view.describe(), "status": "matched", "pairs": mapped}
        fit_sample(sample)
        clips.append({
            **view.describe(), "verified_links": len(graph[index]), "reference_path": path,
            "mapped_points": mapped,
            "status": sample["status"] if path else ("relative_matches_only" if graph[index] else "unmatched"),
            "camera_fit": sample.get("fit"), "reason": sample.get("reason") if path else None,
        })
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        keys = ["file", "group", "status", "verified_links", "reference_hops", "mapped_points"]
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        for clip in clips:
            writer.writerow({**{key: clip.get(key) for key in keys[:4]},
                             "reference_hops": len(clip["reference_path"]) - 1 if clip.get("reference_path") else None,
                             "mapped_points": len(clip.get("mapped_points", []))})
    document = {
        "reference": views[0].describe(), "clips": clips,
        "coordinate_order": ["source_x", "source_y", "target_x", "target_y"],
        "links": [link.describe(views) for link in links],
    }
    (args.output_dir / "registrations.json").write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    examples = {
        "reference_lifecam_matches.jpg": [link for link in links
                                         if link.source == 0 and views[link.target].group == "LifeCam"],
        "between_lifecam_matches.jpg": [link for link in links
                                       if views[link.source].group == views[link.target].group == "LifeCam"],
    }
    for name, examples_for_view in examples.items():
        if examples_for_view:
            link = max(examples_for_view, key=lambda match: len(match.check_source))
            if not write_preview(views, link, args.output_dir / name):
                parser.error(f"Could not save the match preview {name}.")


if __name__ == "__main__":
    main()
