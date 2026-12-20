"""English Chicago reference editor and photo/MP4 comparison."""

import argparse
import base64
import json
from collections import Counter
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--state", type=Path, default=ROOT / "reference-session.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))

    import cv2
    import numpy as np
    from app import ASSETS, Handler, ThreadingHTTPServer
    assets = {**ASSETS, **{f"/{name}": (name, "text/javascript")
                          for name in ("aircraft.js", "aircraft-geometry.js")}}
    from analyze_video import CHECK_TIMES, FIT_TIMES, FRAME_COUNTS, average_fits, frame_indices
    from auto_match import PROJECT, chicago_scene, refine_point
    from landmark_recovery import camera_matrix, snap_to_corner
    from lens_distortion import distort_pixels, rectify, undistort_pixels, validate_k1
    from calibrate_camera import build_edges, camera_location, fit_camera, prepare_landmarks, project_world
    from video_calibration import evaluate_modes, read_frame, reference_camera, relative_projection
    from studio_reference_matching import ReferenceMatcher
    from photo_map_pose import parse_exterior_boxes, solve_photo_pose

    cv2.setNumThreads(2)
    lock = Lock()
    base_frame = json.loads((PROJECT / "chicago_correspondences_expanded.json").read_text())["frames"][0]
    base_view, base_model = reference_camera()
    matcher = ReferenceMatcher(ROOT, args.project.resolve(), base_view)
    size = (base_frame["width_px"], base_frame["height_px"])
    check_pairs = [point for point in base_frame["pairs"] if point.get("validation_only")]
    check_ids = {point["id"] for point in check_pairs}
    _, base_world, base_pixels = prepare_landmarks(base_frame)
    check_idx = [i for i, point in enumerate(base_frame["pairs"]) if point["id"] in check_ids]
    check_world, check_pixels = base_world[check_idx], base_pixels[check_idx]

    def session():
        if args.state.exists():
            return json.loads(args.state.read_text())
        return {"frame": base_frame, "model": base_model, "active": "Original"}

    def validation_rms(model):
        pixels = project_world(check_world, model)
        if any(point is None for point in pixels) or not len(pixels):
            return None
        return float(np.sqrt(np.mean(np.sum((pixels-check_pixels)**2, axis=1))))

    def fit_reference(request):
        pairs, edges = request["pairs"], request["edges"]
        if len(pairs) > 120 or len(edges) > 60 or any(len(e["image_samples_px"]) > 200 for e in edges):
            raise ValueError("Use up to 120 points, 60 edges, and 200 samples per edge.")
        if len({p["id"] for p in pairs}) != len(pairs):
            raise ValueError("Point IDs must be unique.")
        frame = {**base_frame, "pairs": pairs, "edges": edges}
        training = [p for p in pairs if not p.get("validation_only") and p["id"] not in check_ids]
        if len({p["world"].get("osm_way_id") for p in training if p["world"].get("osm_way_id")}) < 2:
            raise ValueError("Use mapped points from at least two buildings.")
        origin, world, pixels = prepare_landmarks({**frame, "pairs": training})
        if np.linalg.matrix_rank(world - world.mean(axis=0)) < 2:
            raise ValueError("Choose points spread across the scene.")
        if any(abs(origin[k] - base_model["world_origin"][k]) > 1e-8 for k in ("lat", "lon")):
            raise ValueError("Use the Chicago reference map for these landmarks.")
        points_by_id = {p["id"]:p["world"] for p in training}
        for edge in edges:
            first, last = edge["landmark_ids"]
            if first not in points_by_id or last not in points_by_id:
                raise ValueError("Edge endpoints must be existing calibration points.")
            a,b = points_by_id[first],points_by_id[last]
            if a.get("osm_way_id") != b.get("osm_way_id"):
                raise ValueError("Choose two points on the same building for an edge.")
            if np.linalg.norm(np.ptp(edge["image_samples_px"], axis=0)) < 4:
                raise ValueError("Spread the image samples along the visible edge.")
        mapped_edges = [edge for _, edge in build_edges(frame, [str(p["id"]) for p in training], size)]
        candidates = {"original": base_model, "points": fit_camera(world, pixels, size, None)}
        if mapped_edges:
            candidates["points_edges"] = fit_camera(world, pixels, size, None, mapped_edges)
        # The extra parameter needs non-coplanar landmarks at different distances
        # from the image center. Compare it on the same withheld landmarks.
        radial_distances = np.linalg.norm((pixels - np.asarray(size) / 2) / (np.hypot(*size) / 2), axis=1)
        if len(world) >= 8 and np.linalg.matrix_rank(world - world.mean(axis=0)) == 3 and np.ptp(radial_distances) >= .25:
            try:
                candidates["points_radial"] = fit_camera(world, pixels, size, None, fit_radial=True)
            except ValueError:
                pass
        for name, model in candidates.items():
            if name != "original":
                model["world_origin"] = origin
                model["image_size_px"] = list(size)
                model["camera"] = camera_location(model, origin, size[0])
        scores = {name: validation_rms(model) for name, model in candidates.items()}
        chosen = min((name for name, score in scores.items() if name != "points_radial" and score is not None),
                     key=scores.get, default="original")
        radial_score = scores.get("points_radial")
        if radial_score is not None and scores[chosen] is not None and radial_score < scores[chosen] - .1:
            chosen = "points_radial"
        record = {"frame": frame, "model": candidates[chosen],
                  "active": {"original": "Original", "points": "Points",
                             "points_edges": "Points + edges",
                             "points_radial": "Points + radial distortion"}[chosen],
                  "trial_radial_k1": candidates.get("points_radial", {}).get("radial_k1"),
                  "scores": scores}
        args.state.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.state.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump(record, stream, indent=2, allow_nan=False)
                stream.close()
                temp.replace(args.state)
            finally:
                temp.unlink(missing_ok=True)
        return record

    def resize(image):
        h,w = image.shape[:2]
        scale = min(1., 1280/max(h,w))
        if scale == 1:
            return image
        return cv2.resize(image, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_AREA)

    def map_overlay(image, guide, fits, saved, exterior_boxes=()):
        frame = saved["frame"]
        reference_model = saved["model"]
        _, world, source_pixels = prepare_landmarks(frame)
        reference_k1 = reference_model.get("radial_k1", 0.)
        source_pixels = undistort_pixels(source_pixels, (frame["width_px"], frame["height_px"]), reference_k1)
        ref_view = matcher.original_view_for_lens(reference_k1)
        target = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = target.shape
        rotation = (np.asarray(guide["rotation_world_to_camera"]) @
                    np.asarray(reference_model["rotation_world_to_camera"]).T)
        transform = (camera_matrix(guide, [1., 1.]) @ rotation @
                     np.linalg.inv(camera_matrix(reference_model, ref_view.scale)))
        warped = cv2.warpPerspective(ref_view.gray, transform, (width, height))
        valid = cv2.warpPerspective(np.ones_like(ref_view.gray), transform, (width, height),
                                    flags=cv2.INTER_NEAREST)
        guesses = cv2.perspectiveTransform(
            np.float32(source_pixels * ref_view.scale)[:, None], transform)[:, 0]
        expected = project_world(world, guide)

        def exterior(pixel):
            if not exterior_boxes:
                return True
            x, y = pixel / [width, height]
            return any(left <= x <= right and top <= y <= bottom
                       for left, top, right, bottom in exterior_boxes)

        found, selected = [], []
        for i, (guess, predicted) in enumerate(zip(guesses, expected)):
            if predicted is None or not np.isfinite(guess).all() or np.linalg.norm(guess - predicted) > 15:
                continue
            if not exterior(guess):
                continue
            match = refine_point(target, warped, valid, guess)
            if match is None or match[1] < .72:
                continue
            corner = snap_to_corner(target, match[0])
            if corner is not None and exterior(corner) and np.linalg.norm(corner-predicted) <= 15:
                found.append(corner.tolist())
                selected.append(i)
        if not selected:
            return None
        projected = {name:project_world(world[selected], fit) for name,fit in fits.items()}
        if any(point is None for points in projected.values() for point in points):
            return None
        source_pairs = [frame["pairs"][i] for i in selected]
        landmarks = [pair["world"] for pair in source_pairs]
        return {"labels":[p["label"] for p in landmarks],"world":landmarks,
                "measured":found,"predicted":projected,
                "validation_only": [pair.get("validation_only", False) for pair in source_pairs]}

    def result(image, index, duration, modes, checks, count, calibrated, saved, refs, k1):
        def to_raw(points, size):
            return distort_pixels(points, size, k1)

        stats, verified = evaluate_modes(modes, checks, "reference_center", to_raw if k1 else None)
        if duration == 0.:
            stats = stats[:1]
        preview = None
        for row in stats:
            mode = modes.get(str(row["requested_frames"]), {})
            samples = mode.get("samples", [])
            row["references"] = dict(Counter(sample["reference"] for sample in samples))
            if k1 and row["pose"]:
                pose = row["pose"]
                pose["radial_k1"] = k1
                pose["camera"] = row["camera"] = camera_location(pose, pose["world_origin"],
                                                                 pose["image_size_px"][0])
            row["map_check_points"] = 0
            row["map_rms_px"] = None
            row["roof_trials"] = sum(sample["roof"] is not None for sample in samples)
            row["roof_updates"] = sum(bool(sample["roof"] and sample["roof"]["status"] == "ACCEPTED")
                                      for sample in samples)
        if image is not None:
            h,w = image.shape[:2]
            scale = min(1.,1280/w)
            thumb = cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", thumb)
            if ok:
                preview = {"jpeg":base64.b64encode(jpeg).decode(),"time_s":index,
                    "width":w,"height":h,"measured":verified[0][1].tolist() if verified else [],
                    "predicted":{key: pts.tolist() for key,pts in verified[0][2].items()} if verified else {}}
        if preview and verified and verified[0][0]["reference"] == "Chicago original":
            guide = verified[0][0]["fit"]
            fits = {name:mode["fit"] for name,mode in modes.items() if mode["fit"]}
            overlay = map_overlay(rectify(image, k1), guide, fits, saved)
            if overlay:
                if k1:
                    overlay["measured"] = to_raw(overlay["measured"], (w, h)).tolist()
                    overlay["predicted"] = {key: to_raw(points, (w, h)).tolist()
                                             for key, points in overlay["predicted"].items()}
                preview["map_landmarks"] = overlay
                for row in stats:
                    predicted = overlay["predicted"].get(str(row["requested_frames"]))
                    if predicted is not None:
                        delta = np.asarray(predicted) - overlay["measured"]
                        row["map_check_points"] = len(predicted)
                        row["map_rms_px"] = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        usable = any(row["camera"] for row in stats)
        return {"duration_s":duration, "sampled_frames":count,"calibrated_frames":calibrated,
                "method":"reference_center" if usable else None,
                "map_scene":matcher.scene(refs[0].model["world_origin"]) if usable else None,
                "reference_views":matcher.describe(refs),
                "modes":stats,"diagnostics":{} if usable else {"Insufficient verified overlap with the reference images": count},
                "preview":preview, "radial_k1":k1}

    def photo(data, saved, k1):
        image = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the image.")
        image = resize(image)
        rectified = rectify(image, k1)
        refs, center = matcher.references(saved["model"])
        fit = matcher.match(rectified, 0, 0., refs, center)
        if fit:
            matcher.refine(fit, rectified, center)
        modes = {"1": {"used_frames": 1, "fit": fit["fit"], "samples": [fit]}} if fit else {}
        return result(image, 0., 0., modes, [fit] if fit else [], 1, int(fit is not None), saved, refs, k1)

    def lab_photo(data, saved, k1, boxes):
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the lab photo.")
        working = resize(image)
        rectified = rectify(working, k1)
        rectified_boxes = []
        h, w = working.shape[:2]
        for left, top, right, bottom in boxes:
            corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
            corrected = undistort_pixels(corners * [w, h], (w, h), k1) / [w, h]
            expanded = np.clip(np.r_[corrected.min(axis=0), corrected.max(axis=0)], 0., 1.)
            rectified_boxes.append(tuple(expanded))
        refs, center = matcher.references(saved["model"])
        guide = matcher.match(rectified, 0, 0., refs, center, exterior_boxes=rectified_boxes)
        anchored = map_overlay(rectified, guide["fit"], {}, saved, rectified_boxes) if guide else None
        pairs = []
        if anchored:
            native_h, native_w = image.shape[:2]
            measured = distort_pixels(anchored["measured"], (w, h), k1) * [native_w / w, native_h / h]
            observations = zip(anchored["world"], measured, anchored["validation_only"])
            for index, (world, pixel, held_out) in enumerate(observations, 1):
                pairs.append({"id": index, "world": world, "validation_only": held_out,
                              "image": {"x": float(pixel[0]), "y": float(pixel[1])}})
        frame = {"width_px": image.shape[1], "height_px": image.shape[0], "pairs": pairs}
        result = solve_photo_pose(frame, radial_k1=k1)
        result["orientation_seed"] = ({
            "reference": guide["reference"],
            "heading_deg": guide["fit"]["camera"]["heading_deg"],
            "pitch_deg": guide["fit"]["camera"]["pitch_deg"],
        } if guide else None)
        if not guide:
            result["message"] = "The exterior regions did not produce a reliable reference direction."
        elif not pairs:
            result["message"] = "A direction candidate exists, but no mapped corner passed the local image check."
        return {**result, "frame": frame}

    def video(path, saved, k1):
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or not np.isfinite(fps) or fps <= 0 or count < 2:
                raise ValueError("Could not read an MP4 video track.")
            samples = frame_indices(FIT_TIMES,count)
            check_ids = [i for i in frame_indices(CHECK_TIMES,count) if i not in samples]
            refs, center = matcher.references(saved["model"])
            clip_anchor = None

            def sample(i, train):
                nonlocal clip_anchor
                frame = read_frame(capture, i)
                if frame is None:
                    return None
                image = rectify(resize(frame), k1)
                fit = matcher.match(image, i, i / fps, refs, center, clip_anchor, temporal=clip_anchor is not None)
                if fit is not None and train:
                    matcher.refine(fit, image, center)
                    if clip_anchor is None:
                        clip_anchor = (image, fit)
                return fit

            fits = [sample(i, True) for i in samples]
            anchor = next((fit for fit in fits if fit is not None), None)
            preview_id = anchor["frame_index"] if anchor else samples[0]
            modes, checks = {}, []
            if anchor:
                threshold = .006*np.hypot(anchor["width_px"],anchor["height_px"])
                def similar(candidate):
                    if candidate is None or (candidate["width_px"],candidate["height_px"]) != (anchor["width_px"],anchor["height_px"]):
                        return False
                    projected = relative_projection(candidate,anchor["fit"])
                    return projected is not None and np.median(np.linalg.norm(projected-candidate["measured"],axis=1)) <= threshold
                for n in FRAME_COUNTS:
                    chosen = [item for item in fits[:n] if similar(item)]
                    model_for_count = average_fits(chosen) if len(chosen) >= (1 if n == 1 else 2) else None
                    modes[str(n)] = {"used_frames":len(chosen),"fit":model_for_count,"samples":chosen}
                checks = [candidate for i in check_ids if similar(candidate := sample(i, False))]
                _, verified = evaluate_modes(modes, checks, "reference_center")
                if verified:
                    preview_id = verified[0][0]["frame_index"]
            preview = read_frame(capture,preview_id)
            return result(resize(preview) if preview is not None else None,preview_id/fps,count/fps,modes,
                          checks,len(samples),sum(fit is not None for fit in fits),saved,refs,k1)
        finally:
            capture.release()

    class Studio(Handler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route in assets:
                name, content_type = assets[route]
                self.send_data((ROOT/name).read_bytes(),f"{content_type}; charset=utf-8")
            elif route == "/reference.png":
                self.send_data((PROJECT/"chicago_frame.png").read_bytes(),"image/png")
            elif route == "/api/studio-reference":
                saved = session()
                refs, _ = matcher.references(saved["model"])
                self.send_json({**saved,"scene":chicago_scene(),"reference_views":matcher.describe(refs)})
            elif route == "/api/reference-camera":
                self.send_json(session()["model"])
            else:
                super().do_GET()

        def do_POST(self):
            route = self.path
            if route not in ("/api/studio-photo", "/api/studio-video", "/api/studio-fit",
                             "/api/studio-lab-photo", "/api/studio-map-pose"):
                super().do_POST()
                return
            try:
                size = int(self.headers.get("Content-Length","0"))
                limit = {"/api/studio-fit":512_000,"/api/studio-photo":40*1024**2,
                         "/api/studio-video":1024**3, "/api/studio-lab-photo":40*1024**2,
                         "/api/studio-map-pose":512_000}[route]
                if not 0 < size <= limit:
                    raise ValueError("The file is empty or exceeds the upload limit.")
                k1 = validate_k1(self.headers.get("X-Radial-K1", "0"))
                if route == "/api/studio-video":
                    with TemporaryDirectory() as tmp:
                        clip = Path(tmp)/"upload.mp4"
                        with clip.open("wb") as stream:
                            remaining = size
                            while remaining:
                                chunk = self.rfile.read(min(remaining,1024**2))
                                if not chunk:
                                    raise ValueError("The upload ended before the full file arrived.")
                                stream.write(chunk)
                                remaining -= len(chunk)
                        with lock:
                            output = video(clip, session(), k1)
                else:
                    data = self.rfile.read(size)
                    if len(data) != size:
                        raise ValueError("The upload ended before the full file arrived.")
                    with lock:
                        if route == "/api/studio-fit":
                            output = fit_reference(json.loads(data))
                        elif route == "/api/studio-map-pose":
                            request = json.loads(data)
                            frame = request["frame"]
                            if len(frame["pairs"]) > 120:
                                raise ValueError("Use up to 120 landmarks per frame.")
                            output = solve_photo_pose(frame, request.get("focal_px"), k1,
                                                      request.get("ground_altitude_m"),
                                                      request.get("vertical_datum"))
                        elif route == "/api/studio-lab-photo":
                            boxes = parse_exterior_boxes(json.loads(self.headers.get("X-Exterior-Boxes", "[]")))
                            if not boxes:
                                raise ValueError("Provide at least one exterior window rectangle.")
                            output = lab_photo(data, session(), k1, boxes)
                        else:
                            output = photo(data, session(), k1)
                self.send_json(output)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, cv2.error) as error:
                self.send_json({"error":str(error)},422)

    with ThreadingHTTPServer(("127.0.0.1",args.port),Studio) as server:
        print(f"Chicago Calibration Studio · http://127.0.0.1:{server.server_port}/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
