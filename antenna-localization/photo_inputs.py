"""Read explicit local photos and their checkerboard observations."""

import json
from pathlib import Path

import cv2

BOARD = (14, 7)
LAB_BOARD_REGIONS = {
    "20261218_140928.jpg": (.04, .46, .27, .77),
    "20261218_140937.jpg": (.15, .48, .42, .85),
    "20261218_140948.jpg": (0., .54, .22, .94),
}


def detect_corners(image, name):
    height, width = image.shape[:2]
    region = LAB_BOARD_REGIONS.get(name) if (width, height) == (4032, 1816) else None
    if region:
        left, top, right, bottom = (int(value*size) for value, size in zip(region, (width, height)*2))
    else:
        left, top, right, bottom = 0, 0, width, height
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    size = max(gray.shape)
    if size > 1800:
        scale = 1800/size
        framed = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale, framed = 1., gray
    contrast = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 8)).apply(framed)
    patterns = (
        BOARD, (15, 7), (13, 7), (14, 6), (13, 6), (12, 7), (12, 6), (9, 6), (8, 5)
    ) if region else (BOARD,)
    for pattern in patterns:
        for example in (framed, contrast):
            ok, points = cv2.findChessboardCornersSB(example, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
                ok, points = cv2.findChessboardCorners(example, pattern, flags)
                if ok:
                    cv2.cornerSubPix(example, points, (5, 5), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, .001))
            if ok:
                points /= scale
                if scale < 1:
                    cv2.cornerSubPix(gray, points, (5, 5), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, .001))
                points += [left, top]
                return list(pattern), points.reshape(-1, 2).tolist()
    return None, []


def load_photos(paths, report_path=None):
    report = json.loads(report_path.read_text()) if report_path else {}
    paths = paths or [Path(item["source"]) for item in report.values() if item.get("source")]
    photos = {}
    for path in paths:
        path = path.expanduser().resolve()
        name = path.name
        if name in photos:
            raise ValueError(f"Photo filenames must be distinct: {name}")
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Choose a local JPEG or PNG photo: {name}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read photo: {name}")
        height, width = image.shape[:2]
        known = report.get(name)
        if known:
            if (known.get("image_width"), known.get("image_height")) != (width, height):
                raise ValueError(f"Photo dimensions differ from the checkerboard report: {name}")
            pattern, points = known.get("pattern"), known.get("image_points_px", [])
        else:
            pattern, points = detect_corners(image, name)
        photos[name] = {"path": path, "width": width, "height": height,
                        "pattern": pattern, "points": points}
    if not photos:
        raise ValueError("Supply local photos with --photos or --checkerboard-report.")
    return photos
