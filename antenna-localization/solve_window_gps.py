"""Register indoor antenna estimates against the Chicago lab's two LiDAR facades."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from server import REF, native
from global_geometry import coordinates, metres_per_degree

FACES = ("W", "SW")
HEIGHT_BANDS = ((275, 289), (289, 298), (298, 306), (306, 312))
BOARD_SCALES_MM = (37.0, 39.85, 43.0)
WINDOW_INSETS_M = (0.0, 0.2, 0.6)
JAMBS = {"W": ("W_left_jamb",), "SW": ("SW_post", "SW_right_jamb")}
LABELS = {"A": "Left antenna", "B": "Right shelf antenna", "C": "Window-mounted antenna"}


def unit(vector):
    return vector / np.linalg.norm(vector)


def fit_facades(points, height_band):
    east, north, height = points[:, :3].T
    windows = {
        "W": (east < 239.3) & (north > 198) & (north < 208),
        "SW": ((east > 239.3) & (east < 243.8) & (north > 192.1)
               & (north < 196.8) & (east + north > 434) & (east + north < 436.7)),
    }
    in_band = (height >= height_band[0]) & (height < height_band[1])
    fits = {}
    for face, mask in windows.items():
        xy = points[mask & in_band, :2]
        for _ in range(3):
            if len(xy) < 20:
                raise ValueError(f"Insufficient LiDAR returns for {face} in {height_band}.")
            center = np.median(xy, axis=0)
            normal = np.linalg.svd(xy - center, full_matrices=False)[2][-1]
            normal = normal if normal[0] < 0 else -normal
            distances = np.sum(xy * normal, axis=1)
            xy = xy[np.abs(distances - np.median(distances)) <= 0.32]
        if len(xy) < 20:
            raise ValueError(f"Insufficient retained LiDAR returns for {face} in {height_band}.")
        distances = np.sum(xy * normal, axis=1)
        offset = np.median(distances)
        fits[face] = {
            "normal": normal,
            "offset": float(offset),
            "samples": len(xy),
            "point_to_plane_rms_m": float(np.sqrt(np.mean((distances - offset) ** 2))),
        }
    return fits


def register(indoor, exterior, scale_mm, insets):
    up = indoor["up_board"]
    east_axis = -np.asarray(indoor["faces"]["W"]["outward_normal_board"])
    north_axis = unit(np.cross(up, east_axis))
    baseline = np.vstack((east_axis, north_axis, up))
    mapped = np.array([
        unit((baseline @ indoor["faces"][face]["outward_normal_board"])[:2]) for face in FACES
    ])
    outside = np.array([exterior[face]["normal"] for face in FACES])
    angles = (np.arctan2(outside[:, 1], outside[:, 0])
              - np.arctan2(mapped[:, 1], mapped[:, 0]))
    yaw = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]) @ baseline
    offsets = []
    for face, inset in zip(FACES, insets):
        jamb_points = np.array([indoor["lines"][name][0] for name in JAMBS[face]]) * scale_mm / 1000
        observation = np.mean((jamb_points @ rotation.T)[:, :2] @ exterior[face]["normal"])
        offsets.append(exterior[face]["offset"] - inset - observation)
    return rotation, np.linalg.solve(outside, offsets)


def estimate(planes, lidar, reconstruction, photo_names, room_reference=None):
    # One two-view combination recovers near-parallel planes for this dataset.
    indoor = [entry for entry in planes if 33 <= entry["angle_deg"] <= 52]
    if not indoor:
        raise ValueError("No indoor fit recovered both Chicago window planes.")
    exterior = [fit_facades(lidar, band) for band in HEIGHT_BANDS]
    antennas = reconstruction.get("antennas", reconstruction.get("reconstruction", {}))
    marks = {
        label: antenna for label, antenna in antennas.items()
        if label in LABELS and "board_coordinates_square_units" in antenna
    }
    if not marks:
        raise ValueError("Supply at least one triangulated antenna in board square units.")
    xyz = np.array([antenna["board_coordinates_square_units"] for antenna in marks.values()])
    if xyz.shape != (len(marks), 3) or not np.isfinite(xyz).all():
        raise ValueError("Each antenna needs three finite board coordinates.")

    def positions(window_fit, lidar_fit, scale, insets):
        rotation, shift = register(window_fit, lidar_fit, scale, insets)
        return ((xyz * scale / 1000) @ rotation.T)[:, :2] + shift

    nominal = exterior[2]
    baseline = positions(indoor[0], nominal, 39.85, (0.2, 0.2))
    trials = np.array([
        positions(window_fit, lidar_fit, scale, insets)
        for window_fit, lidar_fit, scale, insets in product(
            indoor, exterior, BOARD_SCALES_MM, product(WINDOW_INSETS_M, repeat=2)
        )
    ])
    movement = np.max(np.linalg.norm(trials - baseline, axis=2), axis=0)
    angle = np.degrees(np.arccos(np.clip(nominal["W"]["normal"] @ nominal["SW"]["normal"], -1, 1)))
    report = {
        "status": "unverified_map_estimate",
        "method": "44th-floor window alignment",
        "source_photos": photo_names,
        "assumed_recess_m": 0.20,
        "height_datum_status": "Antenna altitude unavailable. LiDAR bands select facade points only.",
        "horizontal_shift_notes": "Largest tested change under the selected assumptions. "
                                  "These scenario shifts do not bound absolute error.",
        "coordinates": {},
        "diagnostics": {
            "lidar_angle_deg": angle,
            "indoor_angle_deg": indoor[0]["angle_deg"],
            "sensitivity_runs": len(trials),
            "lidar_bands_m": HEIGHT_BANDS,
            "facade_samples": nominal,
            "indoor_solution_views": [entry["views"] for entry in indoor],
        },
    }
    if room_reference is not None:
        lat, lon = room_reference
        east_scale, north_scale = metres_per_degree(lat)
        report["room_reference"] = {"latitude_deg": lat, "longitude_deg": lon, "used_in_fit": False}
    previous_positions = dict(zip(antennas, reconstruction.get("xyz", [])))
    for index, (label, antenna) in enumerate(marks.items()):
        point = coordinates(np.r_[baseline[index], 0], REF["world_origin"])
        point.update({
            "map_up_m": None,
            "altitude_m": None,
            "altitude_datum": None,
            "location": LABELS[label],
            "reprojection_rms_px": antenna.get("reprojection_rms_px"),
            "tested_horizontal_shift_m": float(movement[index]),
        })
        if label in previous_positions:
            point["distance_from_earlier_estimate_m"] = float(
                np.linalg.norm(baseline[index] - np.asarray(previous_positions[label])[:2])
            )
        if room_reference is not None:
            point["distance_from_unverified_room_reference_m"] = float(np.hypot(
                (point["longitude_deg"] - lon) * east_scale,
                (point["latitude_deg"] - lat) * north_scale,
            ))
        report["coordinates"][label] = point
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indoor", type=Path, required=True, help="Reconstructed window planes JSON")
    parser.add_argument("--lidar-enu", type=Path, required=True, help="Local LiDAR array with ENU columns")
    parser.add_argument("--reconstruction", type=Path, required=True, help="Local app export or earlier reconstruction JSON")
    parser.add_argument("--photos", type=Path, nargs=3, required=True, help="The three source photo names")
    parser.add_argument("--room-reference", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="Optional historical point for comparison only")
    parser.add_argument("--output-dir", type=Path, default=Path("results/window-gps"))
    args = parser.parse_args()
    names = [photo.name for photo in args.photos]
    if len(set(names)) != len(names):
        parser.error("Supply three distinct photo filenames.")
    try:
        report = estimate(json.loads(args.indoor.read_text()), np.load(args.lidar_enu, allow_pickle=False),
                          json.loads(args.reconstruction.read_text()), names, args.room_reference)
    except (KeyError, OSError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "chicago-window-antenna-estimates.json"
    csv_path = args.output_dir / "chicago-window-antenna-estimates.csv"
    json_path.write_text(json.dumps(report, indent=2, default=native, allow_nan=False) + "\n")
    with csv_path.open("w", newline="") as output:
        fields = ("latitude_deg", "longitude_deg", "tested_horizontal_shift_m",
                  "distance_from_earlier_estimate_m", "distance_from_unverified_room_reference_m")
        writer = csv.writer(output)
        writer.writerow(("antenna", *fields, "status"))
        for label, point in report["coordinates"].items():
            writer.writerow((label, *(point.get(field, "") for field in fields), report["status"]))
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
