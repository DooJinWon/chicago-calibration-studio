import argparse
import os
import sys
import json
import math
import threading
import webbrowser
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("CHICAGO_STUDIO_DIR", ROOT.parent)).expanduser().resolve()
PROJECT = SOURCE / "multiview_geometry"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(SOURCE / "studio"))

from global_geometry import board_georeference, fit_map_pose
from building_search import crop_bounds, exterior_jpeg, suggested_crop
from local_vision import MODEL, ask, model_ready
from photo_inputs import load_photos, BOARD
from lidar_roof_pose import PHOTO_NAME as LIDAR_PHOTO, controls as lidar_controls, solve as solve_lidar

cv2.setNumThreads(2)
STATE_LOCK = threading.Lock()

session_path = SOURCE / "studio/reference-session.json"
if not session_path.is_file():
    session_path = SOURCE / "studio/reference-session.seed.json"
REF = json.loads(session_path.read_text())["model"]

REF_R = np.asarray(
    REF["rotation_world_to_camera"], dtype=float
).reshape(3, 3)

REF_T = np.asarray(
    REF["translation_world_to_camera_m"], dtype=float
).reshape(3)

REF_CENTER = -REF_R.T @ REF_T

raw = json.loads(
    (PROJECT / "projects/hybrid_map/hybrid_volumes.json").read_text()
)

if isinstance(raw, dict):
    raw = raw.get("buildings", raw.get("volumes", []))

BUILDINGS = []

for b in raw:
    p = np.asarray(b["points"], dtype=float)

    if len(p) < 6 or len(p) % 2:
        continue

    n = len(p) // 2
    roof = p[n:]

    BUILDINGS.append({
        "id": str(b.get("id", len(BUILDINGS))),
        "name": str(b.get("name") or b.get("id", "")),
        "roof": roof.tolist(),
        "base": p[:n].tolist(),
        "height_m": float(b["height"]),
        "source": str(b.get("source", "")),
    })

PHOTOS = {}

STATE = {
    "K": None,
    "D": None,
    "poses": {},
    "global_poses": {},
    "map_poses": {},
    "board_registered": set(),
}

def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def pixel_rms(a, b):
    a = np.asarray(a).reshape(-1, 2)
    b = np.asarray(b).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))

def board_points(photo):
    cols, rows = photo["pattern"]

    img = np.asarray(
        photo["points"], np.float32
    ).reshape(rows, cols, 2)

    if img[-1, :, 1].mean() < img[0, :, 1].mean():
        img = img[::-1]

    if img[:, -1, 0].mean() < img[:, 0, 0].mean():
        img = img[:, ::-1]

    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    return obj, np.ascontiguousarray(img.reshape(-1, 2))

def calibrate():
    views = []

    for name, photo in PHOTOS.items():
        if not photo["pattern"]:
            continue

        obj, img = board_points(photo)
        views.append((name, obj, img))

    if len(views) < 2:
        raise ValueError("At least two detected checkerboards are required.")

    sizes = {(p["width"], p["height"]) for p in PHOTOS.values()}

    if len(sizes) != 1:
        raise ValueError("Image sizes differ. Shared intrinsics cannot be assumed.")

    w, h = next(iter(sizes))

    train_obj, train_img, checks = [], [], []

    for name, obj, img in views:
        held = np.arange(len(obj)) % 5 == 0

        train_obj.append(obj[~held])
        train_img.append(img[~held])
        checks.append((obj[held], img[held]))

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS |
        cv2.CALIB_FIX_PRINCIPAL_POINT |
        cv2.CALIB_FIX_ASPECT_RATIO |
        cv2.CALIB_ZERO_TANGENT_DIST |
        cv2.CALIB_FIX_K2 |
        cv2.CALIB_FIX_K3
    )

    candidates = []

    for start_fov in (55, 75, 95):
        f = w / (2 * math.tan(math.radians(start_fov / 2)))

        K0 = np.array([
            [f, 0, (w-1)/2],
            [0, f, (h-1)/2],
            [0, 0, 1]
        ], dtype=float)

        try:
            rms, K, D, rv, tv = cv2.calibrateCamera(
                train_obj,
                train_img,
                (w, h),
                K0,
                np.zeros(5),
                flags=flags
            )

            fov = math.degrees(2 * math.atan(w/(2*K[0,0])))

            errors = []

            for (obj, img), r, t in zip(checks, rv, tv):
                projected, _ = cv2.projectPoints(obj, r, t, K, D)
                errors.append(pixel_rms(projected, img))

            if 25 < fov < 125 and np.isfinite(errors).all():
                candidates.append({
                    "K": K,
                    "D": D,
                    "fov": fov,
                    "rms": rms,
                    "holdout": float(np.mean(errors)),
                })

        except cv2.error:
            continue

    if not candidates:
        raise ValueError("No usable constrained calibration candidate.")

    best = min(candidates, key=lambda c: c["holdout"])

    K, D = best["K"], best["D"]

    STATE["K"] = K
    STATE["D"] = D
    STATE["poses"] = {}
    STATE["global_poses"] = {}
    STATE["map_poses"] = {}
    STATE["board_registered"] = set()

    result_views = {}

    for name, obj, img in views:

        ok, r, t = cv2.solvePnP(obj, img, K, D)

        if not ok:
            continue

        R, _ = cv2.Rodrigues(r)
        t = t.reshape(3)
        C = -R.T @ t

        pp, _ = cv2.projectPoints(obj, r, t, K, D)

        # A partial checkerboard has an unknown column offset.
        # PARTIAL_BOARD_ALIGNMENT_V2
        photo = PHOTOS[name]
        cols, rows = photo["pattern"]

        full = (cols, rows) == BOARD
        partial_offset = None
        alignment_method = "full_checkerboard" if full else "unresolved"

        if not full and rows == BOARD[1] and cols < BOARD[0]:

            offset_candidates = []

            for offset in range(BOARD[0]-cols+1):

                missing_left = list(range(-offset, 0))
                missing_right = list(range(cols, BOARD[0]-offset))

                valid = True

                for columns, side in [
                    (missing_left, "left"),
                    (missing_right, "right")
                ]:

                    if not columns:
                        continue

                    missing = np.array([
                        [x,y,0]
                        for x in columns
                        for y in range(rows)
                    ], dtype=np.float64)

                    projected, _ = cv2.projectPoints(
                        missing, r, t, K, D
                    )

                    projected = projected.reshape(-1,2)

                    if side == "left":
                        valid = valid and np.all(
                            projected[:,0] < 0
                        )
                    else:
                        valid = valid and np.all(
                            projected[:,0] >= photo["width"]
                        )

                if valid:
                    offset_candidates.append(offset)

            if len(offset_candidates) == 1:

                partial_offset = offset_candidates[0]

                shift = np.array([
                    partial_offset, 0, 0
                ], dtype=float)

                t = t - R @ shift
                C = -R.T @ t

                full = True
                alignment_method = "partial_board_boundary_candidate"

        if full:
            STATE["poses"][name] = (R, t)
        if alignment_method == "full_checkerboard":
            STATE["board_registered"].add(name)

        result_views[name] = {
            "checkerboard": PHOTOS[name]["pattern"],
            "reprojection_rms_px": pixel_rms(pp, img),
            "camera_center_board_units": C,
            "relative_pose_enabled": full,
            "partial_column_offset": partial_offset,
            "alignment_method": alignment_method,
            "common_board_registered": name in STATE["board_registered"],
        }

    return {
        "status": "experimental_calibration",
        "focal_length_px": float(K[0,0]),
        "horizontal_fov_deg": best["fov"],
        "radial_k1": float(D.flatten()[0]),
        "training_rms_px": best["rms"],
        "holdout_rms_px": best["holdout"],
        "fov_candidates_deg": [c["fov"] for c in candidates],
        "views": result_views,
        "limitations": [
            "Fixed principal point and aspect ratio.",
            "Only first-order radial distortion is estimated.",
            "Absolute scale requires the physical checkerboard square size.",
            "Partial checkerboards require independent indexing confirmation before antenna triangulation.",
            "A low pixel error does not establish metric accuracy."
        ]
    }

def global_pose(data):
    if STATE["K"] is None:
        raise ValueError("Run camera calibration first.")

    name = data["photo"]
    photo = PHOTOS[name]
    STATE["map_poses"].pop(name, None)
    STATE["global_poses"].pop(name, None)
    if data.get("controls_confirmed") is not True:
        raise ValueError("Confirm that the map vertices mark the same physical corners seen in the photo.")
    result = fit_map_pose(data["pairs"], BUILDINGS, photo, STATE["K"], STATE["D"], REF["world_origin"])
    if result["accepted"]:
        R, t = result["rotation_world_to_camera"], result["translation_world_to_camera_m"]
        STATE["map_poses"][name] = (R, t)
        result["distance_from_reference_m"] = float(np.linalg.norm(result["camera_center_enu_m"] - REF_CENTER))
    return {"photo": name, **result}


def automatic_corner_pose(data):
    from automatic_corners import solve

    name = data.get("photo")
    if name not in PHOTOS:
        raise ValueError("Select a known photo.")
    if STATE["K"] is None:
        calibrate()
    result = solve(SOURCE, PROJECT, name, PHOTOS[name], data, STATE["K"], STATE["D"])
    STATE["map_poses"].pop(name, None)
    if result["accepted"]:
        STATE["map_poses"][name] = (result["rotation_world_to_camera"], result["translation_world_to_camera_m"])
        result["distance_from_reference_m"] = float(np.linalg.norm(result["camera_center_enu_m"]-REF_CENTER))
    return result


def lidar_roof_pose(data):
    name = data.get("photo")
    if name != LIDAR_PHOTO or name not in PHOTOS:
        raise ValueError("Select the supported final lab photo to fit the LiDAR roofs.")
    if STATE["K"] is None:
        calibrate()
    result = solve_lidar(PHOTOS[name]["path"], STATE["K"], STATE["D"], REF_CENTER, REF["world_origin"])
    if result["accepted"]:
        STATE["map_poses"][name] = (result["rotation_world_to_camera"],
                                    result["translation_world_to_camera_m"])
    result["common_board_registered"] = name in STATE["board_registered"]
    return result


def invalidate_pose(data):
    name = data["photo"]
    if name not in PHOTOS:
        raise ValueError("Select a known photo.")
    STATE["map_poses"].pop(name, None)
    return {"status": "cleared"}


def triangulate(data):
    if STATE["K"] is None:
        raise ValueError("Run camera calibration first.")

    K, D = STATE["K"], STATE["D"]

    mm = float(data.get("square_mm") or 0)

    if not math.isfinite(mm) or mm < 0:
        raise ValueError("Square size must be finite and positive.")

    scale = mm / 1000 if mm else None

    results = {}

    for label in ("A", "B"):
        observations = []

        for name, marks in data["marks"].items():
            if label not in marks or name not in STATE["board_registered"]:
                continue

            R, t = STATE["poses"][name]

            px = np.asarray(marks[label], dtype=float)
            size = [PHOTOS[name]["width"], PHOTOS[name]["height"]]
            if px.shape != (2,) or not np.isfinite(px).all() or np.any(px < 0) or np.any(px >= size):
                raise ValueError("Antenna marks must be pixels inside their original photo.")
            px = px.reshape(1, 1, 2)

            xy = cv2.undistortPoints(px, K, D).reshape(2)

            d = R.T @ np.array([xy[0], xy[1], 1.0])
            d /= np.linalg.norm(d)

            C = -R.T @ t

            observations.append((name, C, d, px.reshape(2), R, t))

        if len(observations) < 2:
            results[label] = {"status": "Choose this antenna in both full-board photos."}
            continue

        A = np.zeros((3,3))
        b = np.zeros(3)

        for _, C, d, _, _, _ in observations:
            M = np.eye(3) - np.outer(d,d)
            A += M
            b += M @ C

        X = np.linalg.lstsq(A, b, rcond=None)[0]

        angles = []

        for i in range(len(observations)):
            for j in range(i+1, len(observations)):
                u, v = observations[i][2], observations[j][2]
                angles.append(math.degrees(math.acos(np.clip(abs(u@v), 0, 1))))

        residual = []
        errors = []
        positive = True

        for _, C, d, px, R, t in observations:
            residual.append(float(np.linalg.norm(np.cross(X-C, d))))

            r, _ = cv2.Rodrigues(R)
            pp, _ = cv2.projectPoints(X.reshape(1,3), r, t, K, D)
            errors.append(float(np.linalg.norm(pp.reshape(2)-px)))

            positive = positive and (R @ X + t)[2] > 0

        accepted = positive and max(angles) >= 1 and max(errors) <= 15

        result = {
            "status": "local_candidate" if accepted else "weak_geometry",
            "board_coordinates_square_units": X,
            "intersection_angle_deg": max(angles),
            "reprojection_rms_px": float(np.sqrt(np.mean(np.square(errors)))),
            "ray_residual_square_units": float(np.mean(residual)),
        }

        if scale:
            result["board_coordinates_m"] = X * scale

        confirmed = data.get("square_size_verified") is True
        result["square_size_verified"] = confirmed
        result["global_candidates"] = []
        if not accepted:
            result["georeference_status"] = "weak_geometry"
        elif not scale or not confirmed:
            result["georeference_status"] = "measured_square_size_required"
        else:
            result.update(board_georeference(X, scale, STATE["map_poses"], STATE["poses"],
                                            STATE["board_registered"], REF["world_origin"]))
        results[label] = result

    if scale and all(
        results.get(x, {}).get("status") == "local_candidate"
        for x in ("A","B")
    ):
        a = np.asarray(results["A"]["board_coordinates_m"])
        b = np.asarray(results["B"]["board_coordinates_m"])
        results["antenna_separation_m"] = float(np.linalg.norm(a-b))

    return results

def auto_align(data):

    from auto_alignment import align

    if STATE["K"] is None:
        calibrate()

    return align(
        SOURCE,
        PROJECT,
        REF,
        raw,
        PHOTOS,
        STATE,
        data.get("crops", {})
    )

def semantic_localize(data):

    from semantic_pose import semantic_analyze

    return semantic_analyze(data, PHOTOS, raw, REF_CENTER, STATE)


def ai_analyze(data):
    name = data.get("photo")
    if name not in PHOTOS:
        raise ValueError("Select a known photograph.")
    photo = PHOTOS[name]
    box = crop_bounds(photo, data.get("crop") or suggested_crop(name, photo))
    answer = ask(
        "Describe clearly visible exterior buildings and distinctive features in this Chicago window crop. "
        "Give their position in the crop and distinguish visible evidence from uncertainty. "
        "Do not invent building identities, landmarks or coordinates.",
        [exterior_jpeg(photo, box)], structured=False,
    )
    return {"status": "visual_evidence_only", "analysis": answer, "model": MODEL}


class Handler(BaseHTTPRequestHandler):

    def json_reply(self, data, code=200):
        raw = json.dumps(data, default=native, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def file_reply(self, path, content_type):
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        if content_type == "text/html":
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                             "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                             "connect-src 'self'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        try:
            if self.path == "/":
                self.file_reply(ROOT / "index.html", "text/html")

            elif self.path == "/api/init":
                self.json_reply({
                    "photos": {
                        n: {**{k:v for k,v in p.items() if k != "path"},
                            "suggested_exterior_crop_px": suggested_crop(n, p)}
                        for n,p in PHOTOS.items()
                    },
                    "buildings": BUILDINGS,
                    "lidar_controls": {"photo": LIDAR_PHOTO, **lidar_controls()},
                    "reference_center": REF_CENTER,
                    "local_model_ready": model_ready(),
                    "local_model": MODEL,
                    "gps_estimate": self.server.gps_estimate,
                })

            elif self.path.startswith("/photo/"):
                name = self.path.split("/")[-1]
                path = PHOTOS[name]["path"]
                self.file_reply(path, "image/png" if path.suffix.lower() == ".png" else "image/jpeg")

            else:
                self.json_reply({"error": "Not found"}, 404)

        except Exception as e:
            self.json_reply({"error": str(e)}, 400)

    def do_POST(self):
        try:
            if self.headers.get_content_type() != "application/json":
                self.json_reply({"error": "Use application/json."}, 415)
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://127.0.0.1:{self.server.server_port}":
                self.json_reply({"error": "Use the local app URL."}, 403)
                return
            length = int(self.headers.get("Content-Length", 0))

            if not 0 <= length <= 2_000_000:
                raise ValueError("Request too large.")

            data = json.loads(self.rfile.read(length) or b"{}")

            functions = {
                "/api/calibrate": lambda _: calibrate(),
                "/api/pose": global_pose,
                "/api/automatic-corner-pose": automatic_corner_pose,
                "/api/lidar-roof-pose": lidar_roof_pose,
                "/api/invalidate-map-pose": invalidate_pose,
                "/api/triangulate": triangulate,
                "/api/auto-align": auto_align,
                "/api/semantic": semantic_localize,
                "/api/ai": ai_analyze
            }

            if self.path == "/api/recognize-exterior":
                from building_search import search
                output = search(data, PHOTOS, BUILDINGS, REF["world_origin"])
            else:
                if self.path not in functions:
                    self.json_reply({"error": "Not found"}, 404)
                    return
                with STATE_LOCK:
                    output = functions[self.path](data)
            self.json_reply(output)

        except Exception as e:
            self.json_reply({"error": str(e)}, 400)

def main():
    parser = argparse.ArgumentParser(description="Chicago Hybrid Localization")
    parser.add_argument("--port", type=int, default=8031)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--photos", nargs="+", type=Path, help="Local JPEG or PNG photos")
    parser.add_argument("--checkerboard-report", type=Path, help="Existing local checkerboard observations")
    parser.add_argument("--gps-estimate-report", type=Path, help="Experimental GPS estimates for the loaded photos")
    args = parser.parse_args()
    try:
        PHOTOS.update(load_photos(args.photos, args.checkerboard_report))
        estimate = json.loads(args.gps_estimate_report.read_text()) if args.gps_estimate_report else None
        if estimate is not None:
            if (not isinstance(estimate, dict)
                    or estimate.get("status") != "unverified_map_estimate"
                    or not isinstance(estimate.get("source_photos"), list)
                    or not all(isinstance(name, str) for name in estimate["source_photos"])
                    or sorted(estimate["source_photos"]) != sorted(PHOTOS)):
                raise ValueError("Choose an experimental GPS estimate report for the loaded photos.")
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.gps_estimate = estimate
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Chicago Hybrid Localization · {len(PHOTOS)} photos · {len(BUILDINGS)} buildings · {url}", flush=True)
        if not args.no_open:
            threading.Timer(.8, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
