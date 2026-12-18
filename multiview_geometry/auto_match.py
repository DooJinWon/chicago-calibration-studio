"""Transfer checked Chicago map landmarks onto a new view of the same scene."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from map_data import build_scene


PROJECT = Path(__file__).resolve().parent / "projects" / "chicago_arkadia"
MAX_SIDE = 1920
MIN_INLIERS = 18


def resize_gray(image):
    height, width = image.shape
    ratio = min(1.0, MAX_SIDE / max(height, width))
    if ratio < 1:
        image = cv2.resize(image, (round(width * ratio), round(height * ratio)),
                           interpolation=cv2.INTER_AREA)
    return image, np.array([image.shape[1] / width, image.shape[0] / height])


def features(image, mask=None, *, max_features=6000, contrast_threshold=0.016):
    detector = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=contrast_threshold)
    return detector.detectAndCompute(image, mask)


@lru_cache(maxsize=1)
def chicago_reference():
    image = cv2.imread(str(PROJECT / "chicago_frame.png"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError("The Chicago reference image is missing.")
    image, scale = resize_gray(image)
    # Keep the skyline and streets. The clock, window frame and foreground equipment
    # can persist in an image taken from the room and give misleading matches.
    mask = np.zeros_like(image)
    left, top, right, bottom = np.rint([0, 630, 3260, 1830] * np.tile(scale, 2)).astype(int)
    mask[top:bottom, left:right] = 255
    keypoints, descriptors = features(image, mask)
    document = json.loads((PROJECT / "chicago_correspondences_expanded.json").read_text(encoding="utf-8"))
    return image, scale, keypoints, descriptors, document["frames"][0]["pairs"]


@lru_cache(maxsize=1)
def chicago_scene():
    data = json.loads((PROJECT / "chicago_landmarks_map.json").read_text(encoding="utf-8"))
    center = data["centre"]
    return build_scene(data, center["lat"], center["lon"], center["radius_m"],
                       "OpenStreetMap · Chicago reference")


def ratio_matches(matcher, first, second, ratio=0.78):
    return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(first, second, k=2)
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}


def align_scene(reference_points, reference_desc, target_points, target_desc, reference, target):
    if target_desc is None or len(target_desc) < MIN_INLIERS:
        raise ValueError("Too few recognizable features. Choose a clearer photo with the Chicago buildings visible.")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    forward = ratio_matches(matcher, reference_desc, target_desc)
    reverse = ratio_matches(matcher, target_desc, reference_desc)
    mutual = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    message = "No reliable overlap with the Chicago reference. Try a frame showing more of the same buildings."
    if len(mutual) < MIN_INLIERS:
        raise ValueError(message)
    before = np.float32([reference_points[i].pt for i, _ in mutual])
    after = np.float32([target_points[j].pt for _, j in mutual])
    transform, mask = cv2.findHomography(before, after, cv2.USAC_MAGSAC, 3.0,
                                        maxIters=3000, confidence=0.997)
    if transform is None or not np.isfinite(transform).all():
        raise ValueError(message)
    inliers = mask.ravel().astype(bool)
    before, after = before[inliers], after[inliers]
    if len(before) < MIN_INLIERS or np.mean(inliers) < 0.30:
        raise ValueError(message)
    hull = cv2.convexHull(before)
    target_hull = cv2.convexHull(after)
    if cv2.contourArea(hull) < 0.004 * reference.size or cv2.contourArea(target_hull) < 0.008 * target.size:
        raise ValueError(message)
    residual = cv2.perspectiveTransform(before[:, None, :], transform)[:, 0, :] - after
    return transform, before, hull, float(np.median(np.linalg.norm(residual, axis=1)))


def refine_point(target, warped, valid, guess):
    support_radius, search_radius = 15, 12
    x, y = (int(round(float(value))) for value in guess)
    margin = support_radius + search_radius
    if not (margin <= x < target.shape[1] - margin and margin <= y < target.shape[0] - margin):
        return None
    rows = slice(y - support_radius, y + support_radius + 1)
    cols = slice(x - support_radius, x + support_radius + 1)
    template = warped[rows, cols]
    if not valid[rows, cols].all() or template.std() < 4:
        return None
    region = target[y-margin:y+margin+1, x-margin:x+margin+1]
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (column, row) = cv2.minMaxLoc(scores)
    dx, dy = column - search_radius, row - search_radius
    if score < 0.62 or abs(dx) >= search_radius or abs(dy) >= search_radius:
        return None
    return (float(guess[0] + dx), float(guess[1] + dy)), float(score)


def match_chicago(payload):
    target = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return match_chicago_frame(target)


def match_chicago_frame(target):
    if target is None or min(target.shape) < 160:
        raise ValueError("Choose a readable image at least 160 pixels high and wide.")
    target_height, target_width = target.shape
    target, target_scale = resize_gray(target)
    reference, reference_scale, ref_points, ref_desc, checked_pairs = chicago_reference()
    keypoints, descriptors = features(target)
    transform, inliers, hull, median_error = align_scene(
        ref_points, ref_desc, keypoints, descriptors, reference, target,
    )
    suggestions = transfer_landmarks(
        checked_pairs, reference, reference_scale, target, target_scale, transform, inliers, hull,
    )
    if not suggestions:
        raise ValueError("The scene overlaps, but no annotated building corner could be checked in this frame.")
    return {
        "width_px": target_width,
        "height_px": target_height,
        "inliers": len(inliers),
        "median_alignment_error_px": round(median_error, 2),
        "pairs": suggestions,
        "scene": chicago_scene(),
    }


def transfer_landmarks(pairs, reference, reference_scale, target, target_scale, transform, inliers, hull):
    if not pairs:
        return []
    size = target.shape[::-1]
    warped = cv2.warpPerspective(reference, transform, size)
    valid = cv2.warpPerspective(np.ones_like(reference), transform, size, flags=cv2.INTER_NEAREST)
    source_pixels = np.float32([[pair["image"]["x"], pair["image"]["y"]] for pair in pairs])
    source_pixels *= reference_scale
    estimates = cv2.perspectiveTransform(source_pixels[:, None, :], transform)[:, 0, :]
    suggestions = []
    for pair, source, guess in zip(pairs, source_pixels, estimates):
        # Each proposal needs nearby inliers and a matching local image patch.
        if not np.isfinite(guess).all() or cv2.pointPolygonTest(hull, tuple(map(float, source)), True) < -34:
            continue
        nearest = np.min(np.linalg.norm(inliers - source, axis=1))
        if nearest > 125:
            continue
        candidate = refine_point(target, warped, valid, guess)
        if candidate is None:
            continue
        pixel, score = candidate
        if nearest > 80 and score < 0.84:
            continue
        x, y = np.array(pixel) / target_scale
        suggestions.append({
            "image": {"x": float(x), "y": float(y)},
            "world": pair["world"],
            **({"validation_only": True} if pair.get("validation_only") else {}),
            "automatic_match": {"reference_pair_id": pair["id"], "patch_correlation": round(score, 3)},
        })
    return suggestions


# MULTISCALE_MATCHING_V2

_original_match_chicago_frame = match_chicago_frame


def enhanced_preprocess(image, mode):

    if mode == "original":
        return image

    if mode == "clahe":
        return cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        ).apply(image)

    if mode == "gamma":
        table = np.array([
            255 * (i / 255.0) ** 0.7
            for i in range(256)
        ], dtype=np.uint8)

        return cv2.LUT(image, table)

    return image


@lru_cache(maxsize=8)
def enhanced_reference(mode, zoom):

    image, scale, _, _, pairs = chicago_reference()

    processed = enhanced_preprocess(image, mode)

    mask = np.zeros_like(image)

    left, top, right, bottom = np.rint(
        [0, 630, 3260, 1830] * np.tile(scale, 2)
    ).astype(int)

    mask[top:bottom, left:right] = 255

    height, width = processed.shape

    scaled = cv2.resize(
        processed,
        (round(width * zoom),
         round(height * zoom))
    )

    scaled_mask = cv2.resize(
        mask,
        scaled.shape[::-1],
        interpolation=cv2.INTER_NEAREST
    )

    keypoints, descriptors = features(
        scaled,
        scaled_mask,
        max_features=12000,
        contrast_threshold=0.008
    )

    sx = scaled.shape[1] / width
    sy = scaled.shape[0] / height

    for point in keypoints:
        point.pt = (
            point.pt[0] / sx,
            point.pt[1] / sy
        )

    return image, scale, keypoints, descriptors, pairs


def enhanced_align(
    ref_points,
    ref_desc,
    target_points,
    target_desc,
    reference,
    target,
    ratio
):

    if ref_desc is None or target_desc is None:
        return None

    if min(len(ref_desc), len(target_desc)) < 2:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    forward = ratio_matches(
        matcher, ref_desc, target_desc, ratio
    )

    reverse = ratio_matches(
        matcher, target_desc, ref_desc, ratio
    )

    mutual = [
        (i, j)
        for i, j in forward.items()
        if reverse.get(j) == i
    ]

    if len(mutual) < 12:
        return None

    before = np.float32([
        ref_points[i].pt for i, _ in mutual
    ])

    after = np.float32([
        target_points[j].pt for _, j in mutual
    ])

    transform, mask = cv2.findHomography(
        before,
        after,
        cv2.USAC_MAGSAC,
        3.0,
        maxIters=5000,
        confidence=0.999
    )

    if transform is None or mask is None:
        return None

    if not np.isfinite(transform).all():
        return None

    valid = mask.ravel().astype(bool)

    count = int(valid.sum())

    if count < 12 or valid.mean() < 0.35:
        return None

    before = before[valid]
    after = after[valid]

    hull = cv2.convexHull(before)
    target_hull = cv2.convexHull(after)

    if cv2.contourArea(hull) < 0.003 * reference.size:
        return None

    if cv2.contourArea(target_hull) < 0.005 * target.size:
        return None

    predicted = cv2.perspectiveTransform(
        before[:, None, :], transform
    )[:, 0, :]

    errors = np.linalg.norm(
        predicted - after,
        axis=1
    )

    if not np.isfinite(errors).all():
        return None

    median = float(np.median(errors))

    if median > 3:
        return None

    return transform, before, hull, median


def enhance_detected_corner(image, guess):

    x, y = map(float, guess)

    radius = 8

    cx, cy = round(x), round(y)

    h, w = image.shape

    if not (
        radius + 5 <= cx < w - radius - 5
        and radius + 5 <= cy < h - radius - 5
    ):
        return guess

    patch = image[
        cy-radius:cy+radius+1,
        cx-radius:cx+radius+1
    ]

    corners = cv2.goodFeaturesToTrack(
        patch,
        maxCorners=12,
        qualityLevel=0.02,
        minDistance=3,
        blockSize=3
    )

    if corners is None:
        return guess

    corners = corners.reshape(-1, 2)

    corners += np.array([
        cx-radius, cy-radius
    ])

    distance = np.linalg.norm(
        corners - [x, y],
        axis=1
    )

    i = int(distance.argmin())

    if distance[i] > 3:
        return guess

    point = corners[i].astype(
        np.float32
    ).reshape(1, 1, 2)

    refined = cv2.cornerSubPix(
        image,
        point.copy(),
        (3, 3),
        (-1, -1),
        (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )
    ).reshape(2)

    if np.linalg.norm(refined - [x, y]) > 4:
        return guess

    return tuple(map(float, refined))


def enhanced_transfer(
    pairs,
    reference,
    reference_scale,
    target,
    target_scale,
    transform,
    inliers,
    hull
):

    size = target.shape[::-1]

    warped = cv2.warpPerspective(
        reference,
        transform,
        size
    )

    valid = cv2.warpPerspective(
        np.ones_like(reference),
        transform,
        size,
        flags=cv2.INTER_NEAREST
    )

    source = np.float32([
        [p["image"]["x"], p["image"]["y"]]
        for p in pairs
    ])

    source *= reference_scale

    estimates = cv2.perspectiveTransform(
        source[:, None, :], transform
    )[:, 0, :]

    suggestions = []

    for pair, src, guess in zip(
        pairs, source, estimates
    ):

        if not np.isfinite(guess).all():
            continue

        if cv2.pointPolygonTest(
            hull, tuple(map(float, src)), True
        ) < -34:
            continue

        nearest = float(np.min(
            np.linalg.norm(inliers - src, axis=1)
        ))

        if nearest > 125:
            continue

        candidate = refine_point(
            target, warped, valid, guess
        )

        if candidate is None:
            continue

        pixel, score = candidate

        if score < 0.70:
            continue

        if nearest > 80 and score < 0.84:
            continue

        refined = enhance_detected_corner(
            target, pixel
        )

        x, y = np.asarray(refined) / target_scale

        suggestions.append({
            "image": {
                "x": float(x),
                "y": float(y)
            },
            "world": pair["world"],
            **(
                {"validation_only": True}
                if pair.get("validation_only")
                else {}
            ),
            "automatic_match": {
                "reference_pair_id": pair["id"],
                "patch_correlation": round(score, 3),
                "method": "multiscale_sift"
            }
        })

    return suggestions


def match_chicago_frame(target):

    if target is None or min(target.shape) < 160:
        raise ValueError("Invalid input frame")

    best = None

    # Preserve existing working behavior.
    try:
        original = _original_match_chicago_frame(target)

        best = original

        usable = sum(
            not p.get("validation_only", False)
            for p in original["pairs"]
        )

        if usable >= 8:
            return original

    except (ValueError, cv2.error):
        pass

    height, width = target.shape

    target, target_scale = resize_gray(target)

    configurations = [
        ("original", 1.0),
        ("clahe", 1.0),
        ("gamma", 1.0),
        ("original", 1.5),
        ("clahe", 1.5),
        ("original", 0.65),
        ("clahe", 0.65)
    ]

    def rank(result):

        if result is None:
            return (-1, -1, -1)

        pairs = result["pairs"]

        usable = sum(
            not p.get("validation_only", False)
            for p in pairs
        )

        return (
            usable,
            len(pairs),
            -result["median_alignment_error_px"]
        )

    target_cache = {}

    for mode, zoom in configurations:

        if mode not in target_cache:

            processed = enhanced_preprocess(
                target, mode
            )

            kp, desc = features(
                processed,
                max_features=12000,
                contrast_threshold=0.008
            )

            target_cache[mode] = (
                processed, kp, desc
            )

        processed, kp, desc = target_cache[mode]

        ref, ref_scale, rkp, rdesc, pairs = (
            enhanced_reference(mode, zoom)
        )

        for ratio in (0.78, 0.85):

            try:

                alignment = enhanced_align(
                    rkp, rdesc,
                    kp, desc,
                    ref, processed,
                    ratio
                )

                if alignment is None:
                    continue

                H, inliers, hull, median = alignment

                suggestions = enhanced_transfer(
                    pairs,
                    enhanced_preprocess(ref, mode),
                    ref_scale,
                    processed,
                    target_scale,
                    H,
                    inliers,
                    hull
                )

                if not suggestions:
                    continue

                result = {
                    "width_px": width,
                    "height_px": height,
                    "inliers": len(inliers),
                    "median_alignment_error_px": round(
                        median, 2
                    ),
                    "pairs": suggestions,
                    "scene": chicago_scene(),
                    "matching_method": (
                        f"{mode}_{zoom}_{ratio}"
                    )
                }

                if rank(result) > rank(best):
                    best = result

            except (ValueError, cv2.error):
                continue

    if best is None:
        raise ValueError(
            "No reliable mapped building corners found."
        )

    return best

