"""Check an active Chicago Calibration Studio session from Terminal."""

import argparse
import http.client
import json
import mimetypes
from pathlib import Path
import sys


def request(port, method, route, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        connection.request(method, route, body=body, headers=headers or {})
        response = connection.getresponse()
        report = json.load(response)
        if response.status != 200:
            raise ValueError(report.get("error", f"HTTP {response.status}"))
        return report
    finally:
        connection.close()


def selected_frame(path, base_frame):
    if path is None:
        return base_frame
    document = json.loads(path.read_text())
    if "frames" not in document:
        raise ValueError("Use the JSON exported from the Chicago reference editor.")
    expected = (base_frame["width_px"], base_frame["height_px"])
    matches = [frame for frame in document["frames"]
               if frame.get("filename") in {"Chicago reference photo", base_frame["filename"]}
               and (frame.get("width_px"), frame.get("height_px")) == expected]
    if len(matches) != 1:
        raise ValueError("The export must contain one matching Chicago reference frame.")
    return matches[0]


def format_value(value, unit):
    return "—" if value is None else f"{value:.2f}{unit}"


def report_summary(report):
    frame = report["frame"]
    check = sum(bool(p.get("validation_only")) for p in frame["pairs"])
    print(f"Active reference: {report['active']}")
    print(f"Mapped points: {len(frame['pairs']) - check} fit + {check} held out · Edges: {len(frame['edges'])}")
    scores = report.get("scores")
    if scores:
        for key, label in (("original", "Original"), ("points", "Points"), ("points_edges", "Points + edges"),
                           ("points_radial", "Points + radial")):
            if key in scores:
                print(f"  {label:16} {format_value(scores[key], ' px')} held-out RMS")
        if report.get("trial_radial_k1") is not None:
            print(f"  Radial trial k1: {report['trial_radial_k1']:.5f}")
    else:
        model = report["model"]
        print("  Bundled calibration held-out RMS:",
              format_value(model.get("held_out_rms_px"), " px"))
    print()


def verify_media(port, path, check_app=False, radial_k1=0.):
    is_video = path.suffix.lower() == ".mp4"
    headers = {"Content-Type": "video/mp4" if is_video else mimetypes.guess_type(path)[0] or "application/octet-stream",
               "Content-Length": str(path.stat().st_size), "X-Radial-K1": str(radial_k1)}
    with path.open("rb") as source:
        report = request(port, "POST", "/api/studio-video" if is_video else "/api/studio-photo",
                         source, headers)
    if check_app:
        expected = [1, 5, 10] if is_video else [1]
        if [row["requested_frames"] for row in report["modes"]] != expected:
            raise ValueError(f"{path.name}: unexpected frame comparison modes.")
        available = {view["name"] for view in report["reference_views"]}
        if available != {"Chicago original", "West", "Northwest"}:
            raise ValueError(f"{path.name}: the three reference cameras are unavailable.")
        for row in report["modes"]:
            if sum(row["references"].values()) != row["used_frames"]:
                raise ValueError(f"{path.name}: reference counts do not match the frames used.")
            scene = report.get("map_scene")
            if row["camera"] and (not scene or len(scene["buildings"]) != 500
                                  or scene["origin"] != row["pose"]["world_origin"]):
                raise ValueError(f"{path.name}: the pose and 3D map are inconsistent.")
    print(path.name)
    if not report["method"]:
        print("  Insufficient overlap with the Chicago reference.")
    for row in report["modes"]:
        camera = row["camera"] or {}
        refs = ", ".join(f"{name} ×{count}" for name, count in row.get("references", {}).items()) or "—"
        print(f"  {row['requested_frames']:>2} frame(s) | {row['used_frames']} used"
              f" | heading {format_value(camera.get('heading_deg'), '°')}"
              f" | pitch {format_value(camera.get('pitch_deg'), '°')}"
              f" | HFOV {format_value(camera.get('horizontal_fov_deg'), '°')}"
              f" | RMS {format_value(row['rms_px'], ' px')} · {row['evaluation_points']} check points"
              f" | {refs} | roof updates {row.get('roof_updates', 0)}/{row.get('roof_trials', 0)}")
    print()
    report.pop("preview", None)
    report.pop("map_scene", None)
    return {"file": path.name, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8013)
    fit = parser.add_mutually_exclusive_group()
    fit.add_argument("--fit-current", action="store_true", help="Refit and save the landmarks already stored by Studio.")
    fit.add_argument("--fit-json", type=Path, help="Fit and save the Chicago reference frame from an export.")
    parser.add_argument("--output", type=Path, help="Write a new JSON report.")
    parser.add_argument("--radial-k1", type=float, default=0.,
                        help="Input radial coefficient normalized by the image half-diagonal.")
    parser.add_argument("--verify-three-references", action="store_true",
                        help="Verify the reference set, comparison modes and 3D map on the active app.")
    parser.add_argument("media", type=Path, nargs="*")
    args = parser.parse_intermixed_args()
    if args.output and args.output.exists():
        parser.error("Choose a new report filename.")
    try:
        reference = request(args.port, "GET", "/api/studio-reference")
        if args.fit_current or args.fit_json:
            frame = selected_frame(args.fit_json, reference["frame"])
            payload = json.dumps(frame, allow_nan=False).encode()
            request(args.port, "POST", "/api/studio-fit", payload, {"Content-Type": "application/json"})
            reference = request(args.port, "GET", "/api/studio-reference")
        report_summary(reference)
        if args.verify_three_references:
            shown = [view["name"] for view in reference.get("reference_views", [])]
            if set(shown) != {"Chicago original", "West", "Northwest"}:
                raise ValueError("The active app does not list all three reference cameras.")
            print("Reference cameras:", ", ".join(shown))
        results = [verify_media(args.port, path, args.verify_three_references, args.radial_k1) for path in args.media]
        if args.verify_three_references:
            images = [row for row in results if not row["file"].lower().endswith(".mp4")]
            videos = [row for row in results if row["file"].lower().endswith(".mp4")]
            print(f"Photo estimates: {sum(bool(row['method']) for row in images)}/{len(images)}")
            print(f"MP4 comparisons with all three estimates: "
                  f"{sum(all(row['camera'] is not None for row in video['modes']) for video in videos)}/{len(videos)}")
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump({"reference": {key: value for key, value in reference.items() if key != "scene"},
                           "media": results}, handle, indent=2, allow_nan=False)
            print(f"Report: {args.output}")
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f"Could not complete verification: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
