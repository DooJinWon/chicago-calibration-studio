"""Photo and clip matching against the registered Chicago reference images."""
import json
from functools import lru_cache

import cv2 as cv
import numpy as np

import chicago_map_stage1 as map_stage
from chicago_multi_reference import (
    CROPS, TARGET_CROPS, Reference, crop_tensor, dense_model, model_from_pose, model_pose,
    registration_trials, roof_check, Solution, rms, project_rays,
)
from benchmark_west_roofs import fit_rotation, reserve
from calibrate_camera import camera_location
from lens_distortion import rectify
from map_data import metres_per_degree
from video_calibration import View, fit_relative_sample


def same_origin(a, b):
    return all(abs(a[key] - b[key]) < 1e-8 for key in ("lat", "lon"))


class ReferenceMatcher:
    def __init__(self, root, project, original_view):
        self.original_view = original_view
        self.root = root / "calibration-references"
        self.manifest = json.loads((self.root / "references.json").read_text())
        self.auxiliary = {}
        for name, row in self.manifest.items():
            image = cv.imread(str(self.root / row["file"]))
            if image is None:
                raise ValueError(f"The {name} reference image is missing.")
            self.auxiliary[name] = View(name, "Input", image, .64 if name == "West" else .44)
        self.map_path = project / "projects/hybrid_map/hybrid_volumes.json"
        self.volumes = map_stage.read_json(self.map_path)
        self.dense_tiles = {}
        self.center_key = None
        self.roofs = None

    def references(self, original):
        origin = original["world_origin"]
        center = -np.asarray(original["rotation_world_to_camera"]).T @ original["translation_world_to_camera_m"]
        refs = [Reference("Chicago original", self.original_view.image, original)]
        for name, row in self.manifest.items():
            native = row["model"]
            if not same_origin(native["world_origin"], origin):
                continue
            model = dict(native)
            model["translation_world_to_camera_m"] = (-np.asarray(model["rotation_world_to_camera"]) @ center).tolist()
            refs.append(Reference(name, self.auxiliary[name].image, model))
        return refs, center

    def describe(self, refs):
        collection = []
        for ref in refs:
            h, w = ref.image.shape[:2]
            view = {**ref.model, "image_size_px": [w, h],
                    "camera": camera_location(ref.model, ref.model["world_origin"], w)}
            collection.append({"name": ref.name, "pose": view, "approximate": ref.name != "Chicago original"})
        return collection

    def roof_geometry(self, center):
        key = tuple(center)
        if self.center_key != key:
            _, self.roofs = map_stage.load_roofs(self.map_path, center, reserve)
            self.center_key = key
        return self.roofs

    def scene(self, origin):
        east, north = metres_per_degree(origin["lat"])
        buildings = []
        for record in self.volumes:
            lower = record["points"][:len(record["points"]) // 2]
            if len(lower) < 3:
                continue
            points = [[e, n, origin["lat"] + n / north, origin["lon"] + e / east] for e, n, _ in lower]
            buildings.append({"id": record["id"], "name": record["name"], "footprint": points,
                              "height_m": record["height"], "height_source": record["source"]})
        return {"source": "Chicago hybrid buildings · OpenStreetMap / FEMA", "origin": origin,
                "metres_per_degree": {"east": east, "north": north}, "buildings": buildings}

    @lru_cache(maxsize=1)
    def original_view_for_lens(self, k1):
        if not k1:
            return self.original_view
        return View(self.original_view.name, "Reference",
                    rectify(self.original_view.image, k1), self.original_view.sky_fraction)

    def match(self, image, index, time, refs, center, clip_anchor=None, temporal=False, exterior_boxes=()):
        source = refs[0]
        k1 = source.model.get("radial_k1", 0.)
        original_view = self.original_view_for_lens(k1)
        original = Reference(source.name, original_view.image, {**source.model, "radial_k1": 0.})
        refs = [original, *refs[1:]]
        stamp = {"frame_index": index, "time_from_clip_start_s": time}
        primary = View("Input", "Input", image, .5, index)
        if temporal:
            # Most stationary clips remain aligned to the independently solved
            # anchor frame. Every later frame still supplies its own check points.
            original_fit = fit_relative_sample(primary, stamp, original_view, original.model)
            if original_fit is not None:
                return self.tag(original_fit, "Chicago original", "SIFT")
            if clip_anchor is not None:
                anchor_image, anchor_sample = clip_anchor
                anchor_view = anchor_sample.get("anchor_view")
                if anchor_view is None:
                    anchor_view = View("Clip anchor", "Input", anchor_image, .27, anchor_sample["frame_index"])
                    anchor_sample["anchor_view"] = anchor_view
                target = View("Input", "Input", image, .27, index)
                fit = fit_relative_sample(target, stamp, anchor_view, anchor_sample["fit"])
                if fit is not None:
                    return self.tag(fit, anchor_sample["reference"], "Clip tracking")

        target_views = [primary, View("Input", "Input", image, .27, index)]
        if exterior_boxes:
            target_views = [primary]
            height, width = primary.mask.shape
            primary.mask.fill(0)
            for left, top, right, bottom in exterior_boxes:
                primary.mask[int(top * height):int(np.ceil(bottom * height)),
                             int(left * width):int(np.ceil(right * width))] = 255
        source_views = {"Chicago original": original_view, **self.auxiliary}
        backend = dense_model()
        if backend is None:
            target_tiles = ()
        else:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            target_tiles = [crop_tensor(gray, rect) for rect in (exterior_boxes or TARGET_CROPS)]
        hits = {}
        for ref in refs:
            source_key = (ref.name, k1 if ref is original else 0.)
            if backend is not None and source_key not in self.dense_tiles:
                if ref is original:
                    # Editing the reference can invalidate its rectified feature tiles.
                    self.dense_tiles = {key: tiles for key, tiles in self.dense_tiles.items()
                                        if key[0] != ref.name}
                gray = cv.cvtColor(ref.image, cv.COLOR_BGR2GRAY)
                self.dense_tiles[source_key] = [crop_tensor(gray, rect) for rect in CROPS[ref.name]]
            matches = registration_trials(ref, image, target_views, source_views[ref.name], backend,
                                          self.dense_tiles.get(source_key, ()), target_tiles)
            if matches:
                hits[ref.name] = max(matches, key=lambda match: match.quality)
        if not hits:
            # Preserve the original Studio matcher for less distributed matches
            # it has already verified against the saved Chicago frame.
            cv.setRNGSeed(13)
            fit = fit_relative_sample(primary, stamp, original_view, original.model)
            return self.tag(fit, "Chicago original", "SIFT") if fit else None
        best = max(hits.values(), key=lambda match: match.quality)
        primary_hit = hits.get("Chicago original")
        if primary_hit is not None and map_stage.angle_gap(best.pose[0], primary_hit.pose[0]) > 10:
            best = primary_hit
        h, w = image.shape[:2]
        pose = best.pose
        model = model_from_pose(pose, (h, w), original.model["world_origin"], center, fit_rotation)
        model["camera"] = camera_location(model, model["world_origin"], w)
        sample = {**stamp, "width_px": w, "height_px": h, "fit": model,
                  "measured": best.check_pixels, "rays": best.check_rays, "match": best}
        return self.tag(sample, best.reference, best.matcher)

    @staticmethod
    def tag(sample, reference, matcher):
        sample.update(reference=reference, matcher=matcher, roof=None)
        return sample

    def refine(self, sample, image, center):
        if sample is None:
            return
        # Evaluate map lines separately from the image-feature observations.
        initial = sample.get("match")
        if initial is None:
            projected = project_rays(sample["rays"], sample["fit"])
            error = rms(projected, sample["measured"])
            if error is None:
                return
            initial = Solution(sample["reference"], sample["matcher"],
                               model_pose(sample["fit"], sample["width_px"]),
                               sample["measured"], sample["rays"], error, 0., 0., 0, 0)
        origin = sample["fit"]["world_origin"]
        roof = roof_check(image, initial, self.roof_geometry(center), fit_rotation, center, origin)
        sample["roof"] = {key: roof[key] for key in ("status", "training_buildings", "training_thirds",
                          "heldout_buildings", "heldout_before_px", "heldout_after_px")}
        if roof["status"] == "ACCEPTED":
            pose = roof["final"]
            model = model_from_pose([pose["heading_deg"], pose["pitch_deg"], pose["roll_deg"],
                                     pose["horizontal_fov_deg"]], image.shape[:2], origin, center, fit_rotation)
            model["camera"] = camera_location(model, origin, sample["width_px"])
            sample["fit"] = model
