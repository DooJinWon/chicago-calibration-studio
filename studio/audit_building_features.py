"""Compare held-out image features across the Chicago frame and target stills."""

import argparse
import csv
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("project", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("images", type=Path, nargs="+")
args = parser.parse_args()
sys.path.insert(0, str(args.project.resolve()))

import cv2
import numpy as np
from video_calibration import View, fit_relative_sample, project_rays, reference_camera


def count_thirds(points, width):
    columns = [np.count_nonzero((points[:, 0] >= i * width / 3) &
                                (points[:, 0] < (i + 1) * width / 3)) for i in range(3)]
    return [int(value) for value in columns]


def thumbnail(image, points):
    height, width = image.shape[:2]
    scale = min(1., 960 / width)
    preview = cv2.resize(image, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_AREA)
    h, w = preview.shape[:2]
    for boundary in (w // 3, 2 * w // 3):
        cv2.line(preview, (boundary, 0), (boundary, h), (55, 55, 55), 1, cv2.LINE_AA)
    for x, y in np.rint(points * scale).astype(int):
        cv2.circle(preview, (x, y), 5, (24, 24, 24), -1, cv2.LINE_AA)
        cv2.circle(preview, (x, y), 3, (50, 200, 255), -1, cv2.LINE_AA)
    return preview


def main():
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    reference, known = reference_camera()
    fields = ["file", "status", "reference_left", "reference_center", "reference_right",
              "input_left", "input_center", "input_right"]
    with (args.output / "feature_coverage.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for path in args.images:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Could not decode {path}")
            height, width = image.shape[:2]
            scale = min(1., 1920 / max(height, width))
            input_image = cv2.resize(image, (round(width * scale), round(height * scale)),
                                     interpolation=cv2.INTER_AREA)
            fit = None
            for fraction, seed in ((.5, 13), (.35, 7), (.4, 42), (.25, 13)):
                cv2.setRNGSeed(seed)
                target = View(path.name, "Video", input_image, fraction, 0)
                fit = fit_relative_sample(target, {"frame_index": 0, "time_from_clip_start_s": 0.},
                                          reference, known)
                if fit is not None:
                    break
            if fit is None:
                writer.writerow([path.name, "insufficient_overlap", *([""] * 6)])
                print(f"{path.name} | Insufficient reference overlap", flush=True)
                continue
            local = fit["rays"] @ np.asarray(known["rotation_world_to_camera"]).T
            points = project_rays(local, known["focal_length_px"], known["principal_point_px"])
            ref_counts = count_thirds(points, reference.image.shape[1])
            input_counts = count_thirds(fit["measured"], input_image.shape[1])
            writer.writerow([path.name, "matched", *ref_counts, *input_counts])
            print(f"{path.name} | Left / center / right | Reference {ref_counts} | Input {input_counts}",
                  flush=True)
            ref_preview = thumbnail(reference.image, points)
            input_preview = thumbnail(input_image, fit["measured"])
            output = args.output / f"{path.stem}_features.jpg"
            if not cv2.imwrite(str(output), np.vstack((ref_preview, input_preview))):
                raise OSError(f"Could not write {output}")


if __name__ == "__main__":
    main()
