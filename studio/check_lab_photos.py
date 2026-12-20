"""Run the independent map-pose check on lab photos using window hints."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--windows", type=Path, default=Path(__file__).with_name("lab-window-hints.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radial-k1", type=float, default=0.)
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    windows = json.loads(args.windows.read_text())
    if any(not windows.get(photo.name) for photo in args.photos):
        parser.error("Every photo needs at least one exterior rectangle in the window hints file.")
    endpoint = f"http://127.0.0.1:{args.port}/api/studio-lab-photo"
    results = {}
    errors = 0
    for photo in args.photos:
        print(f"Checking {photo.name} ...", flush=True)
        request = Request(endpoint, data=photo.read_bytes(), headers={
            "Content-Type": "image/jpeg",
            "X-Exterior-Boxes": json.dumps(windows[photo.name], separators=(",", ":")),
            "X-Radial-K1": str(args.radial_k1),
        })
        try:
            with urlopen(request, timeout=240) as response:
                result = json.load(response)
        except HTTPError as error:
            result = {"status": "request_error", "message": json.load(error).get("error", error.reason)}
            errors += 1
        except (URLError, TimeoutError) as error:
            raise SystemExit(f"Could not reach Studio on port {args.port}: {error}") from error
        results[photo.name] = result
        seed = result.get("orientation_seed")
        print(f"  {result['status']} · {result.get('landmark_count', 0)} mapped corners"
              + (f" · reference direction candidate {seed['heading_deg']:.2f}°" if seed else ""),
              flush=True)
        print(f"  {result['message']}", flush=True)
        if result.get("camera"):
            camera = result["camera"]
            print(f"  {camera['lat']:.7f}, {camera['lon']:.7f} · "
                  f"heading {camera['heading_deg']:.2f}° · fit RMS {result['rms_px']:.2f} px",
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(args.output.resolve())
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
