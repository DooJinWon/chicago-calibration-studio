"""Offline geometry and local vision integration checks."""
import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import server
from building_search import search
from local_vision import MODEL, ask
from global_geometry import board_georeference, coordinates, fit_map_pose

ORIGIN = {"lat": 41.8789, "lon": -87.64678}
PHOTO = {"width": 1600, "height": 1000}
K = np.array([[1100., 0., 800.], [0., 1100., 500.], [0., 0., 1.]])
D = np.array([-.02, 0., 0., 0., 0.])
R = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
CENTER = np.array([5., -7., 36.])
T = -R @ CENTER


def controls():
    buildings, pairs = [], []
    for bi, (east, north, up) in enumerate([(-32, 92, 16), (22, 115, 54), (2, 155, 35)]):
        roof = np.array([[east+x, north+y, up] for x, y in [(-11,-8),(11,-8),(11,8),(-11,8)]], float)
        buildings.append({"name": str(bi), "roof": roof.tolist()})
        projected = cv2.projectPoints(roof, cv2.Rodrigues(R)[0], T, K, D)[0]
        pairs.extend({"building": bi, "vertex": vi, "pixel": p.ravel().tolist(), "check_only": bi == 2}
                     for vi, p in enumerate(projected))
    return buildings, pairs


class LocalizationTests(unittest.TestCase):
    def test_camera_location_and_rejected_holdout(self):
        buildings, pairs = controls()
        fit = fit_map_pose(pairs, buildings, PHOTO, K, D, ORIGIN)
        self.assertTrue(fit["accepted"], fit)
        np.testing.assert_allclose(fit["camera_center_enu_m"], CENTER, atol=.001)
        np.testing.assert_allclose(fit["rotation_world_to_camera"], R, atol=.0001)
        self.assertEqual(fit["holdout_count"], 4)
        self.assertLess(fit["holdout_rms_px"], .001)
        for pair in pairs[-4:]:
            pair["pixel"][1] += 42
        rejected = fit_map_pose(pairs, buildings, PHOTO, K, D, ORIGIN)
        self.assertFalse(rejected["accepted"])
        self.assertNotIn("gps", rejected)
        with self.assertRaises(ValueError):
            fit_map_pose(pairs[:4], buildings, PHOTO, K, D, ORIGIN)

    def test_equal_height_controls_are_rejected(self):
        buildings, pairs = controls()
        for building in buildings:
            for point in building["roof"]:
                point[2] = 35
        with self.assertRaisesRegex(ValueError, "noncoplanar"):
            fit_map_pose(pairs, buildings, PHOTO, K, D, ORIGIN)

    def test_transform_and_datum(self):
        scale = .04
        board_R = cv2.Rodrigues(np.array([.1, -.22, .3]))[0]
        translation = np.array([4., -2., 38.])
        anchor = (R @ board_R, (R @ translation+T)/scale)
        point = np.array([3., -7., 18.])
        out = board_georeference(point, scale, {"p": (R,T)}, {"p": anchor}, {"p"}, ORIGIN)
        np.testing.assert_allclose(out["global_candidates"][0]["enu_m"], board_R @ (point*scale)+translation)
        gps = out["global_candidates"][0]["gps_candidate"]
        self.assertIsNone(gps["altitude_m"])
        self.assertGreater(coordinates(np.array([10., 0, 0]), ORIGIN)["longitude_deg"], ORIGIN["lon"])
        self.assertGreater(coordinates(np.array([0, 10., 0]), ORIGIN)["latitude_deg"], ORIGIN["lat"])
        coords = coordinates(np.zeros(3), {**ORIGIN, "ellipsoid_height_m": 150})
        self.assertAlmostEqual(coords["altitude_m"], 150)
        self.assertFalse(board_georeference(point, scale, {"p": (R,T)}, {"p": anchor}, set(), ORIGIN)["global_candidates"])
        disagree = board_georeference(point, scale, {"p": (R,T), "q": (R,T+20)},
                                      {"p": anchor, "q": anchor}, {"p","q"}, ORIGIN)
        self.assertEqual(disagree["georeference_status"], "anchor_disagreement")

    def test_camera_to_antenna_workflow(self):
        buildings, pairs = controls()
        states = {"K": K, "D": D, "map_poses": {}, "global_poses": {},
                  "poses": {}, "board_registered": set()}
        names = ["view-one.jpg", "view-two.jpg"]
        scale = .04
        board_R = cv2.Rodrigues(np.array([.17, -.21, .28]))[0]
        translation = np.array([5., 2., 34.])
        points = {"A": np.array([.3, -.2, .4]), "B": np.array([1.1, .03, .7])}
        marks = {}
        for name, offset in zip(names, [np.zeros(3), np.array([2., 0., 0.])]):
            board_to_camera = R @ board_R
            camera_t = R @ translation + T + offset
            states["poses"][name] = (board_to_camera, camera_t/scale)
            states["board_registered"].add(name)
            marks[name] = {label: cv2.projectPoints(point.reshape(1,3), cv2.Rodrigues(board_to_camera)[0],
                                                   camera_t, K, D)[0].ravel().tolist()
                           for label, point in points.items()}
        with patch.object(server, "STATE", states), patch.object(server, "BUILDINGS", buildings), \
             patch.object(server, "PHOTOS", {name: PHOTO for name in names}):
            pose = server.global_pose({"photo": names[0], "pairs": pairs, "controls_confirmed": True})
            self.assertTrue(pose["accepted"])
            result = server.triangulate({"marks": marks, "square_mm": scale*1000,
                                         "square_size_verified": True})
            for label, point in points.items():
                candidate = result[label]["global_candidates"][0]
                np.testing.assert_allclose(candidate["enu_m"], board_R @ point+translation, atol=.002)
                self.assertFalse(candidate["absolute_accuracy_verified"])
            unchecked = server.triangulate({"marks": marks, "square_mm": scale*1000})
            self.assertFalse(unchecked["A"]["global_candidates"])
            # Inconsistent pixels cannot yield a map position or GPS.
            marks[names[1]]["B"][1] += 100
            weak = server.triangulate({"marks": marks, "square_mm": 40, "square_size_verified": True})
            self.assertEqual(weak["B"]["status"], "weak_geometry")
            self.assertFalse(weak["B"]["global_candidates"])

    def test_public_catalog_uses_requested_name_and_resolves_tower(self):
        def lookup(hint):
            return search({"mode": "catalog", "hint": hint},
                          server.PHOTOS, server.BUILDINGS, server.REF["world_origin"])
        madison = lookup("1 South Halsted")["references"][0]
        self.assertEqual(madison["name_hypothesis"], "727 West Madison")
        self.assertEqual(madison["geometry"]["status"], "geometry_missing")
        self.assertTrue(any(c["relation"]=="rejected_low_rise" for c in madison["geometry"]["candidates"]))
        self.assertGreater(madison["geometry"]["reference_footprint"]["highest_point_above_ground_m"],150)
        self.assertTrue(madison["image_url"].startswith("data:image/jpeg;base64,"))
        bmo = lookup("BMO Tower")["references"][0]
        self.assertEqual(bmo["name_hypothesis"], "BMO Tower")
        self.assertNotEqual(bmo["source"], madison["source"])

    def test_building_match_uses_local_model_and_validates_projection(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "photo.png"
            cv2.imwrite(str(path), np.zeros((500, 800, 3), dtype=np.uint8))
            photo = {"path": path, "width": 800, "height": 500}
            data = {"mode": "detect", "photo": "photo.png", "crop": [100, 40, 600, 410],
                    "hint": "this text should never enter the prompt"}
            reply = {"detections": [
                {"reference_id": "R1", "confidence": "high", "evidence": "Curved glass facade.",
                 "box_1000": [100, 200, 800, 900]},
                {"reference_id": "outside the catalog", "confidence": "high", "evidence": "Ignore."},
            ]}
            with patch("building_search.ask", return_value=reply) as vision:
                result = search(data, {"photo.png": photo}, server.BUILDINGS, server.REF["world_origin"])
            self.assertEqual(result["selected_building"], "727 West Madison")
            self.assertEqual(result["detections"][0]["box_px"], [150, 114, 500, 373])
            self.assertEqual(len(result["detections"]), 1)
            prompt, photos = vision.call_args.args
            self.assertNotIn(data["hint"], prompt)
            decoded = cv2.imdecode(np.frombuffer(photos[0], np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape[:2], (370, 500))

    def test_ollama_requests_require_an_installed_local_model(self):
        with patch("local_vision._request", return_value={"models": []}) as request:
            with self.assertRaisesRegex(RuntimeError, "local Ollama"):
                ask("Observe the exterior.", [b"example"])
        request.assert_called_once_with("/api/tags")

    def test_ollama_requests_use_the_pinned_model_and_image_bytes(self):
        installed = {"models": [{"model": MODEL, "details": {"format": "gguf"}}]}
        with patch("local_vision._request", side_effect=[
            installed, {"message": {"content": '{"detections": []}'}}
        ]) as request:
            self.assertEqual(ask("Observe the exterior.", [b"example"]), {"detections": []})
        endpoint, payload = request.call_args.args
        self.assertEqual(endpoint, "/api/chat")
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["messages"][0]["images"], [base64.b64encode(b"example").decode()])


if __name__ == "__main__":
    unittest.main()
