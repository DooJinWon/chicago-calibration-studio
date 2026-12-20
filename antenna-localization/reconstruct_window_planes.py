"""Reconstruct Chicago lab window planes from marked edges in three calibrated views."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import server
from solve_window_gps import JAMBS, unit

EDGES = ("SW_top", "SW_mid", "SW_post", "SW_right_jamb", "W_top", "W_mid", "W_left_jamb")


def reconstruct(poses, intrinsics, distortion, controls, frame_scale):
    centers = np.array([-rotation.T @ translation for rotation, translation in poses])
    rays = {}
    for edge in EDGES:
        rays[edge] = []
        for (rotation, _), pixels in zip(poses, controls[edge]):
            pixels = np.asarray(pixels) * frame_scale
            uv = cv2.undistortPoints(pixels.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
            rays[edge].append(np.column_stack((uv, np.ones(2))) @ rotation)

    solutions = []
    for views in [(0, 1, 2), *combinations(range(3), 2)]:
        cameras = centers[list(views)]
        lines = {}
        for edge, observations in rays.items():
            normals = np.array([unit(np.cross(*observations[view])) for view in views])
            direction = np.linalg.svd(normals)[2][-1]
            offsets = np.sum(normals * cameras, axis=1)
            point = np.linalg.lstsq(np.vstack((normals, direction)),
                                   np.r_[offsets, direction @ centers.mean(axis=0)], rcond=None)[0]
            rms = np.sqrt(np.mean((normals @ point - offsets) ** 2))
            lines[edge] = (point, direction, rms)

        southwest_jambs = np.array([lines[jamb][1] for jamb in JAMBS["SW"]])
        southwest_jambs *= np.sign(southwest_jambs @ southwest_jambs[0])[:, None]
        up = unit(southwest_jambs.mean(axis=0))
        if (poses[0][0] @ up)[1] > 0:
            up = -up
        faces = {}
        for face, jambs in JAMBS.items():
            directions, weights = [], []
            for edge in (face + "_top", face + "_mid"):
                for view in views:
                    start, end = rays[edge][view]
                    horizontal = np.cross(unit(np.cross(start, end)), up)
                    directions.append(unit(horizontal))
                    angle = np.arccos(np.clip(unit(start) @ unit(end), -1, 1))
                    weights.append(np.linalg.norm(horizontal) ** 2 * angle)
            directions = np.array(directions)
            directions *= np.sign(directions @ directions[0])[:, None]
            normal = unit(np.cross(up, unit(np.average(directions, axis=0, weights=weights))))
            anchors = np.array([lines[jamb][0] for jamb in jambs])
            if (anchors.mean(axis=0) - centers.mean(axis=0)) @ normal < 0:
                normal = -normal
            faces[face] = {"outward_normal_board": normal}

        angle = np.degrees(np.arccos(np.clip(
            faces["W"]["outward_normal_board"] @ faces["SW"]["outward_normal_board"], -1, 1
        )))
        solutions.append({"views": views, "up_board": up, "faces": faces,
                          "angle_deg": float(angle), "lines": lines})
    return solutions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", nargs=3, type=Path, required=True,
                        help="First two views with complete checkerboards, followed by the third view")
    parser.add_argument("--checkerboard-report", type=Path)
    parser.add_argument("--third-pose", type=Path, required=True, help="JSON with the third view's R and t")
    parser.add_argument("--controls", type=Path, required=True, help="Window edge endpoints as marked in each view")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        server.PHOTOS.update(server.load_photos(args.photos, args.checkerboard_report))
        server.calibrate()
        poses = [server.STATE["poses"][photo.name] for photo in args.photos[:2]]
        third = json.loads(args.third_pose.read_text())
        poses.append((np.asarray(third["R"]), np.asarray(third["t"]).reshape(3)))
        controls = json.loads(args.controls.read_text())
        frame_scale = server.PHOTOS[args.photos[0].name]["width"] / controls.pop("photo_pixel_frame_width")
        solutions = reconstruct(poses, server.STATE["K"], server.STATE["D"], controls, frame_scale)
    except (KeyError, OSError, TypeError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(solutions, indent=2, default=server.native, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
