"""Benchmark fixed Chicago reference views against five unmarked photographs."""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import chicago_map_stage1 as map_stage

WIDTH = 1280
SOURCES = {
    "West": ("20261209T135705", 150),
    "Northwest": ("20261211T132914", 150),
}
# Approximate roof-center observations on professor-supplied source frames.
# They seed the angular alignment without using any evaluation photograph.
ANCHORS = [
    ("727 West Madison", 41.88141, -87.64687, 151.1, (206, 554)),
    ("Skybridge", 41.88250, -87.64694, 128.0, (805, 756)),
]
CROPS = {
    "Chicago original": [(0.08, .30, .92, .83)],
    "West": [(.52, .64, .99, 1), (.57, .70, .94, 1)],
    "Northwest": [(0, .46, .57, 1), (.37, .59, .92, 1), (.03, .49, .92, 1)],
}
TARGET_CROPS = [(0, .15, 1, 1), (0, .18, .57, 1), (.22, .12, .82, 1), (.43, .10, 1, 1)]


@dataclass
class Reference:
    name: str
    image: np.ndarray
    model: dict


@dataclass
class Solution:
    reference: str
    matcher: str
    pose: np.ndarray
    check_pixels: np.ndarray
    check_rays: np.ndarray
    check_rms: float
    span_x: float
    span_y: float
    thirds: int
    fit_count: int

    @property
    def quality(self):
        return (min(self.thirds, 3), min(self.span_x, .65) * min(self.span_y, .45),
                min(len(self.check_pixels), 100), -self.check_rms)


def model_pose(model, width):
    axes = np.asarray(model["rotation_world_to_camera"])
    forward = axes[2]
    heading = np.rad2deg(np.arctan2(forward[0], forward[1])) % 360
    pitch = np.rad2deg(np.arcsin(forward[2]))
    roll = np.rad2deg(np.arcsin(np.clip(-axes[0, 2] / np.cos(np.deg2rad(pitch)), -1, 1)))
    fov = np.rad2deg(2 * np.arctan(width / (2 * model["focal_length_px"])))
    return np.array([heading, pitch, roll, fov])


def model_from_pose(pose, shape, origin, center, rotation):
    heading, pitch, roll, fov = pose
    c, s = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
    axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ rotation(heading, pitch)
    h, w = shape
    return {"rotation_world_to_camera": axes.tolist(), "translation_world_to_camera_m": (-axes @ center).tolist(),
            "world_origin": origin, "principal_point_px": [w / 2, h / 2],
            "focal_length_px": float(w / (2 * np.tan(np.deg2rad(fov / 2))))}


def rays(points, model):
    xy = (np.asarray(points) - model["principal_point_px"]) / model["focal_length_px"]
    axes = np.asarray(model["rotation_world_to_camera"])
    return np.einsum("ni,ij->nj", np.column_stack((xy, np.ones(len(xy)))), axes)


def project_rays(directions, model):
    local = np.einsum("ni,ji->nj", directions, np.asarray(model["rotation_world_to_camera"]))
    if np.any(local[:, 2] <= 0):
        return None
    return local[:, :2] * (model["focal_length_px"] / local[:, 2:]) + model["principal_point_px"]


def rms(predicted, observed):
    if predicted is None or not len(observed):
        return None
    return float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=1))))


def read_source(directory, label):
    prefix, index = SOURCES[label]
    files = list(directory.glob(prefix + "*.mp4"))
    if len(files) != 1:
        raise ValueError(f"Expected one professor-supplied {prefix} MP4 in {directory}.")
    cap = cv.VideoCapture(str(files[0]))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame.shape[:2] != (1080, 1920):
        raise ValueError(f"Could not read the expected 1920×1080 frame {index} in {files[0].name}.")
    return files[0], frame


def source_models(original, sources, origin, center, rotation):
    from map_data import metres_per_degree
    from register_video_views import View
    from video_calibration import fit_relative_sample

    east, north = metres_per_degree(origin["lat"])
    world = np.array([[(lon - origin["lon"]) * east, (lat - origin["lat"]) * north, height]
                      for _, lat, lon, height, _ in ANCHORS])
    nw_file, nw = read_source(sources, "Northwest")
    w_file, west = read_source(sources, "West")
    measured = np.array([anchor[-1] for anchor in ANCHORS])

    def residual(values):
        pixels, depth = map_stage.projection(world - center, values, 1920, 1080, rotation)
        return np.r_[((pixels - measured) / 24).ravel(), (values[2] + 3.5) / 1.4,
                     (values[3] - 69.) / 12., np.maximum(2 - depth, 0)]

    fit = least_squares(residual, [315., 10., -3.5, 69],
                        bounds=([275, -15, -15, 43], [356, 32, 10, 105]),
                        loss="soft_l1", max_nfev=130)
    nw_model = model_from_pose(fit.x, nw.shape[:2], origin, center, rotation)
    nw_error = rms(project_rays(world - center, nw_model), measured)
    if nw_error is None or nw_error > 48:
        raise ValueError("The Northwest reference did not agree with its approximate tower positions.")
    west_fit = fit_relative_sample(View(w_file.name, "Input", west, .65, 150),
                                   {"frame_index": 150, "time_from_clip_start_s": 5.},
                                   View(nw_file.name, "Input", nw, .48, 150), nw_model)
    if west_fit is None:
        raise ValueError("The West source frame did not match the Northwest source frame.")
    w_model = west_fit["fit"]
    roof_w = project_rays(world[:1] - center, w_model)
    audit = dict(approximate_northwest_anchor_rms_px=nw_error,
                 west_tower_center_offset_px=rms(roof_w, np.array([[1575., 751.]])))
    if audit["west_tower_center_offset_px"] is None or audit["west_tower_center_offset_px"] > 120:
        raise ValueError("The linked West orientation failed its approximate tower check.")
    return [original, Reference("West", west, w_model), Reference("Northwest", nw, nw_model)], {
        "West": w_file.name, "Northwest": nw_file.name, **audit}


def heldout_quality(check, shape):
    h, w = shape
    span = np.ptp(check, axis=0) / [w, h]
    thirds = int(len(set((3 * check[:, 0] / w).astype(int))))
    return float(span[0]), float(span[1]), thirds


def fit_rotation_scale(ref, image, a, b, check_a, check_b, method):
    if len(a) < 14 or len(check_a) < 7:
        return None
    h, w = image.shape[:2]
    initial_focal = w * .80
    pc = np.array([w / 2, h / 2])
    world_fit = rays(a, ref.model)
    world_check = rays(check_a, ref.model)
    image_rays = np.column_stack(((b - pc) / initial_focal, np.ones(len(b))))
    initial, _ = Rotation.align_vectors(image_rays / np.linalg.norm(image_rays, axis=1)[:, None],
                                       world_fit / np.linalg.norm(world_fit, axis=1)[:, None])

    def predict(parameters, direction):
        local = Rotation.from_rotvec(parameters[:3]).apply(direction)
        return local[:, :2] * (np.exp(parameters[3]) / np.maximum(local[:, 2:], 0.01)) + pc

    fit = least_squares(lambda p: (predict(p, world_fit) - b).ravel(),
                        [*initial.as_rotvec(), np.log(initial_focal)],
                        bounds=([-np.inf] * 3 + [np.log(w * .28)],
                                [np.inf] * 3 + [np.log(w * 2.8)]),
                        loss="soft_l1", f_scale=3, max_nfev=85)
    errors = np.linalg.norm(predict(fit.x, world_check) - check_b, axis=1)
    keep = errors <= 7.
    if (not fit.success or fit.active_mask[3] or keep.sum() < 7 or keep.mean() < .6
            or np.any(Rotation.from_rotvec(fit.x[:3]).apply(world_check[keep])[:, 2] <= 0.05)):
        return None
    check = check_b[keep]
    span_x, span_y, thirds = heldout_quality(check, (h, w))
    if span_x < .12 or span_y < .08:
        return None
    model = {"rotation_world_to_camera": Rotation.from_rotvec(fit.x[:3]).as_matrix(),
             "focal_length_px": np.exp(fit.x[3])}
    pose = model_pose(model, w)
    if abs(pose[1]) > 34 or abs(pose[2]) > 21:
        return None
    return Solution(ref.name, method, pose, check, world_check[keep],
                    float(np.sqrt(np.mean(errors[keep] ** 2))), span_x, span_y, thirds, len(a))


def sift_solutions(ref, image, target_views, source_view):
    from register_video_views import registration
    for target in target_views:
        match = registration((source_view, target), 0, 1, "raw")
        if match is None:
            match = registration((source_view, target), 0, 1, "clahe")
        if match is not None:
            result = fit_rotation_scale(ref, image, match.fit_source / source_view.scale,
                                        match.fit_target / target.scale, match.check_source / source_view.scale,
                                        match.check_target / target.scale, "SIFT")
            if result is not None:
                yield result


@lru_cache(maxsize=1)
def dense_model():
    import torch
    from kornia.feature import LoFTR
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "loftr_outdoor.ckpt"
    if not checkpoint.is_file():
        return None
    torch.set_num_threads(4)
    return LoFTR(pretrained="outdoor").eval()


def crop_tensor(gray, rect):
    import torch
    h, w = gray.shape
    x, y, right, bottom = np.rint(np.asarray(rect) * [w, h, w, h]).astype(int)
    patch = gray[y:bottom, x:right]
    h, w = patch.shape
    scale = 576 / max(h, w)
    nw, nh = max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)
    gray = cv.resize(patch, (nw, nh), interpolation=cv.INTER_AREA)
    return torch.from_numpy(gray.astype(np.float32) / 255)[None, None], np.array([w / nw, h / nh]), [x, y]


def dense_matches(model, source_tiles, target_tiles):
    import torch
    for a, a_scale, a_offset in source_tiles:
        for b, b_scale, b_offset in target_tiles:
            with torch.inference_mode():
                prediction = model({"image0": a, "image1": b})
            mask = prediction["confidence"].numpy() >= .51
            points_a = prediction["keypoints0"].numpy()[mask] * a_scale + a_offset
            points_b = prediction["keypoints1"].numpy()[mask] * b_scale + b_offset
            if len(points_a) >= 23:
                yield points_a, points_b


def geometric_pairs(a, b):
    # Hold out spatial cells before fitting so adjacent dense matches cannot
    # all act as independent check correspondences.
    cell = np.floor(b / 25).astype(int)
    reserved = ((cell[:, 0] * 7 + cell[:, 1] * 11) % 5) == 0
    if (~reserved).sum() < 16 or reserved.sum() < 7:
        return None
    h, mask = cv.findHomography(a[~reserved], b[~reserved], cv.USAC_MAGSAC, 3.5,
                                maxIters=5000, confidence=.999)
    if h is None or mask is None or mask.sum() < 16:
        return None
    h = np.asarray(h)
    if not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3:
        return None
    kept = mask.ravel().astype(bool)
    verify = np.linalg.norm(cv.perspectiveTransform(a[reserved, None, :], h)[:, 0] - b[reserved], axis=1) < 4
    if kept.mean() < .24 or verify.sum() < 7 or verify.mean() < .25:
        return None
    if len(np.unique(cell[reserved][verify], axis=0)) < 4:
        return None
    return a[~reserved][kept], b[~reserved][kept], a[reserved][verify], b[reserved][verify]


def registration_trials(ref, image, target_views, source_view, model, source_tiles, target_tiles):
    sift = list(sift_solutions(ref, image, target_views, source_view))
    if sift:
        return sift
    if model is None:
        return []
    found = []
    for a, b in dense_matches(model, source_tiles, target_tiles):
        pairs = geometric_pairs(a, b)
        if pairs is not None:
            result = fit_rotation_scale(ref, image, *pairs, "LoFTR")
            if result is not None:
                found.append(result)
    return found


def roof_check(image, initial, roofs, rotation, center, origin, folder=None):
    shape = image.shape[:2]
    h, w = shape
    coarse = cv.resize(image, (640, round(h * 640 / w)), interpolation=cv.INTER_AREA)
    lines = map_stage.merge_detections(np.concatenate((
        map_stage.image_lines(image, 17),
        map_stage.image_lines(coarse, 14) * [w / coarse.shape[1], h / coarse.shape[0]],
    )))
    before = map_stage.match_lines(roofs, lines, initial.pose, shape, rotation, 18.)
    fit_pose, fit_matches, trail = map_stage.refine(roofs, lines, initial.pose, shape, rotation)
    paired = map_stage.match_lines(roofs, lines, initial.pose, shape, rotation, 14., reserved=True,
                                  forbidden=set(before.observed) | set(fit_matches.observed))
    fit_stats = map_stage.match_stats(fit_matches, roofs, w)
    check_stats = map_stage.match_stats(paired, roofs, w)
    start_rms = map_stage.frozen_rms(paired, lines, initial.pose, shape, rotation)
    after_rms = map_stage.frozen_rms(paired, lines, fit_pose, shape, rotation)
    model = model_from_pose(fit_pose, shape, origin, center, rotation)
    image_rms = rms(project_rays(initial.check_rays, model), initial.check_pixels)
    accepted = (fit_stats["buildings"] >= 4 and fit_stats["thirds"] == 3 and fit_stats["x_span"] >= .50
                and check_stats["buildings"] >= 2 and check_stats["thirds"] >= 2
                and start_rms is not None and after_rms is not None and after_rms <= start_rms - .5
                and image_rms is not None and image_rms <= initial.check_rms + .75
                and map_stage.angle_gap(fit_pose[0], initial.pose[0]) <= 2.5)
    if folder is not None:
        for name, pose, matching in (("before", initial.pose, before), ("attempt", fit_pose, fit_matches)):
            _, visible, _ = map_stage.project_visible(roofs.segments, pose, w, h, rotation)
            full = map_stage.check_projection(paired, pose, shape, rotation)
            caption = "Initial" if name == "before" else ("Accepted" if accepted else "Trial only")
            map_stage.annotate(image, folder / (name + ".jpg"), visible, matching, full, lines, pose[0], caption)
    return {"status": "ACCEPTED" if accepted else "IMAGE_SEED_RETAINED",
            "attempt": map_stage.pose_values(fit_pose), "final": map_stage.pose_values(fit_pose if accepted else initial.pose),
            "training_buildings": fit_stats["buildings"], "training_thirds": fit_stats["thirds"],
            "heldout_buildings": check_stats["buildings"], "heldout_thirds": check_stats["thirds"],
            "heldout_before_px": start_rms, "heldout_after_px": after_rms, "image_rms_after_px": image_rms,
            "iterations": trail}


def describe(solution):
    if solution is None:
        return None
    return {"reference": solution.reference, "matcher": solution.matcher,
            "pose": map_stage.pose_values(solution.pose), "checks": len(solution.check_pixels),
            "fit_matches": solution.fit_count, "rms_px": solution.check_rms,
            "coverage_x": solution.span_x, "coverage_y": solution.span_y, "thirds": solution.thirds}


def write_report(directory, results, references, inputs, model_enabled):
    data = {"references": references, "source_checks": inputs, "cached_dense_matching": model_enabled, "photos": results}
    (directory / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    columns = ("photo", "old_studio_heading_deg", "original_only_heading_deg", "expanded_reference",
               "expanded_initial_heading_deg", "expanded_reported_heading_deg", "image_checks", "image_rms_px",
               "map_status", "map_check_buildings", "map_rms_before_px", "map_rms_trial_px")
    cards = []
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for report in results:
            photo, original, expanded, roof = (report[key] for key in ("photo", "original_only", "expanded", "roof"))
            original, expanded, roof = original or {}, expanded or {}, roof or {}
            original_heading = original.get("pose", {}).get("heading_deg")
            initial = expanded.get("pose", {}).get("heading_deg")
            final = roof.get("final", {}).get("heading_deg", initial)
            writer.writerow([photo, report["old_studio_heading_deg"], original_heading, expanded.get("reference"),
                             initial, final, expanded.get("checks"), expanded.get("rms_px"),
                             roof.get("status"), roof.get("heldout_buildings"),
                             roof.get("heldout_before_px"), roof.get("heldout_after_px")])
            folder = Path(photo).stem
            imgs = []
            for label, name in (("Image matches", "matches.jpg"), ("Before", "before.jpg"), ("Roof refinement trial", "attempt.jpg")):
                if (directory / folder / name).is_file():
                    path = escape(f"{folder}/{name}")
                    imgs.append(f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{label}"></a><figcaption>{label}</figcaption></figure>')
            photos = "".join(imgs)
            fmt = map_stage.fmt
            cards.append(f'''<section><h2>{escape(photo)}</h2>
<p>Original-only heading {fmt(original_heading, "°")} · Expanded heading {fmt(final, "°")}
 · {escape(expanded.get("reference", "No sound image match"))}</p>
<p>Image checks {expanded.get("checks", 0)} · Image RMS {fmt(expanded.get("rms_px"), " px")}
 · Roof update {escape(roof.get("status", "UNAVAILABLE").replace("_", " "))}</p>
<p>Same held-out map lines {fmt(roof.get("heldout_before_px"), " px")} → {fmt(roof.get("heldout_after_px"), " px")}
 · {roof.get("heldout_buildings", 0)} buildings</p><div>{photos}</div></section>''')
    names = []
    for name, value in references.items():
        src = escape(value["preview"])
        names.append(f'<figure><a href="{src}"><img src="{src}" alt="{escape(name)}"></a>'
                     f'<figcaption>{escape(name)} · {value["pose"]["heading_deg"]:.1f}°</figcaption></figure>')
    (directory / "index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chicago Reference Comparison</title>
<style>body{{margin:0;background:#ebf0ee;color:#142323;font:16px system-ui}}main{{max-width:1460px;padding:2rem;margin:auto}}
h1{{font-size:clamp(2.1rem,5vw,4rem);margin:0}}h2{{font-size:1.1rem}}p{{color:#3c5450}}a{{color:#135e54}}
section{{background:#fff;border:1px solid #d3dfdc;border-radius:.6rem;padding:1.1rem;margin:1rem 0}}div{{display:grid;
grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:1rem}}img{{width:100%;display:block;border-radius:.35rem}}
figure{{margin:0}}figcaption{{padding:.4rem 0}}@media(max-width:650px){{main{{padding:1rem}}}}</style>
<main><h1>Chicago Reference Comparison</h1>
<p>Original only {sum(r["original_only"] is not None for r in results)}/{len(results)} · Expanded references
{sum(r["expanded"] is not None for r in results)}/{len(results)} ·
Roof updates accepted {sum(bool(r["roof"] and r["roof"]["status"] == "ACCEPTED") for r in results)}</p>
<p>Auxiliary heading is approximate. Image and map residuals are pixel agreement checks.</p>
<p><a href="summary.csv">Summary CSV</a> · <a href="report.json">Full diagnostics</a></p>
<section><h2>Reference frames</h2><div>{''.join(names)}</div></section>{''.join(cards)}</main></html>''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("photos", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.stem for p in args.photos}) != len(args.photos) or any(not p.is_file() for p in args.photos):
        parser.error("Provide existing photos with distinct filenames.")
    studio = args.studio.resolve()
    project = studio / "multiview_geometry"
    sys.path[:0] = [str(studio / "studio"), str(project)]
    from benchmark_west_roofs import fit_rotation, reserve
    from lens_distortion import rectify
    from register_video_views import View
    from video_calibration import fit_relative_sample, reference_camera

    cv.setNumThreads(2)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference, loaded = reference_camera()
    state = studio / "studio" / "reference-session.json"
    official = map_stage.read_json(state)["model"] if state.exists() else loaded
    k1 = official.get("radial_k1", 0.)
    if k1:
        reference = View(reference.name, "Reference", rectify(reference.image, k1), reference.sky_fraction)
        official = {**official, "radial_k1": 0.}
    origin = official["world_origin"]
    center = -np.asarray(official["rotation_world_to_camera"]).T @ official["translation_world_to_camera_m"]
    baseline = Reference("Chicago original", reference.image, official)
    refs, inputs = source_models(baseline, args.sources, origin, center, fit_rotation)
    model = dense_model()
    if model is None:
        print("Cached LoFTR checkpoint unavailable. Running SIFT-only comparison.", flush=True)
    _, roofs = map_stage.load_roofs(project / "projects/hybrid_map/hybrid_volumes.json", center, reserve)
    source_details, views, source_tiles = {}, {}, {}
    for ref in refs:
        name = ref.name
        preview = name.lower().replace(" ", "-") + ".jpg"
        cv.imwrite(str(output / preview), ref.image)
        source_details[name] = {"preview": preview, "pose": map_stage.pose_values(model_pose(ref.model, ref.image.shape[1])),
                                "source": inputs.get(name, "Original Chicago reference photo"),
                                "status": "ORIGINAL_CALIBRATION" if ref is baseline else "APPROXIMATE_REFERENCE",
                                "camera": ref.model, "frame_index": 150 if name in SOURCES else None}
        views[name] = reference if ref is baseline else View(name, "Input", ref.image, .64 if name == "West" else .44)
        if model is not None:
            gray = cv.cvtColor(ref.image, cv.COLOR_BGR2GRAY)
            source_tiles[name] = [crop_tensor(gray, rect) for rect in CROPS[name]]
        print(f"{name}: {source_details[name]['pose']['heading_deg']:.1f}°", flush=True)
    rows = []
    for path in args.photos:
        print(f"Testing {path.name} ...", flush=True)
        image = cv.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}.")
        h, w = image.shape[:2]
        width = min(WIDTH, w)
        original_app = cv.resize(image, (min(1920, w), round(h * min(1920, w) / w)),
                                  interpolation=cv.INTER_AREA)
        legacy = fit_relative_sample(View(path.name, "Input", original_app, .5), {
            "frame_index": 0, "time_from_clip_start_s": 0.}, reference, official)
        legacy_heading = legacy["fit"]["camera"]["heading_deg"] if legacy else None
        image = cv.resize(image, (width, round(h * width / w)), interpolation=cv.INTER_AREA)
        target_views = [View(path.name, "Input", image, fraction) for fraction in (.5, .27)]
        target_tiles = [crop_tensor(cv.cvtColor(image, cv.COLOR_BGR2GRAY), rect)
                        for rect in TARGET_CROPS] if model is not None else []
        hits = {}
        for ref in refs:
            fits = registration_trials(ref, image, target_views, views[ref.name], model,
                                       source_tiles.get(ref.name, ()), target_tiles)
            if fits:
                hits[ref.name] = max(fits, key=lambda x: x.quality)
        original = hits.get(baseline.name)
        best = max(hits.values(), key=lambda x: x.quality) if hits else None
        # Keep a separately verified original direction when another reference
        # produces a contradictory estimate. Both are shown in the diagnostics.
        if original is not None and map_stage.angle_gap(best.pose[0], original.pose[0]) > 10:
            best = original
        folder = output / path.stem
        folder.mkdir()
        if best is not None:
            annotated = image.copy()
            for point in best.check_pixels:
                cv.circle(annotated, tuple(np.rint(point).astype(int)), 4, (0, 213, 255), 1, cv.LINE_AA)
            cv.imwrite(str(folder / "matches.jpg"), annotated)
        roof = roof_check(image, best, roofs, fit_rotation, center, origin, folder) if best else None
        rows.append({"photo": path.name, "old_studio_heading_deg": legacy_heading, "original_only": describe(original),
                     "expanded": describe(best), "all_matches": {k: describe(v) for k, v in hits.items()}, "roof": roof})
        write_report(output, rows, source_details, inputs, model is not None)
        print(f"  {best.reference} · {best.pose[0]:.1f}° · {roof['status']}" if best else "  No verified image match",
              flush=True)
    print(output / "index.html", flush=True)


if __name__ == "__main__":
    main()
