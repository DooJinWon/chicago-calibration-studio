"""Run the multiview correspondence tool on localhost."""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Timer
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from map_data import (
    MAX_RESPONSE_BYTES,
    build_scene,
    demo_scene,
    live_scene,
    parse_location,
)


WEB_DIR = Path(__file__).resolve().parent / "web"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/video.js": ("video.js", "text/javascript"),
}

MAX_VIDEO_BYTES = 1_073_741_824


class Handler(BaseHTTPRequestHandler):
    def send_data(self, payload, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, data, status=200):
        self.send_data(json.dumps(data, allow_nan=False).encode(), "application/json", status)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, content_type = ASSETS[url.path]
            self.send_data((WEB_DIR / name).read_bytes(), f"{content_type}; charset=utf-8")
            return
        if url.path == "/favicon.ico":
            self.send_data(b"", "image/x-icon", 204)
            return
        if url.path == "/api/reference-camera":
            try:
                path = WEB_DIR.parent / "projects/chicago_arkadia/chicago_expanded_camera_fit.json"
                self.send_json(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                self.send_json({"error": "Saved Chicago reference camera is unavailable."}, 404)
            return
        if url.path == "/api/demo":
            self.send_json(demo_scene())
            return
        if url.path != "/api/buildings":
            self.send_error(404)
            return
        try:
            query = parse_qs(url.query)
            lat, lon, radius = parse_location(*(query.get(key, [""])[0] for key in ("lat", "lon", "radius")))
            self.send_json(live_scene(lat, lon, radius))
        except (URLError, TimeoutError, json.JSONDecodeError, OSError):
            self.send_json({"error": "OpenStreetMap lookup failed. Try again or import an Overpass JSON file."}, 502)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)

    def do_POST(self):
        if self.path == "/api/video-calibration":
            self.calibrate_video()
            return
        if self.path == "/api/auto-match":
            self.match_image()
            return
        if self.path == "/api/camera-fit":
            self.estimate_camera()
            return
        if self.path != "/api/import":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_RESPONSE_BYTES:
                raise ValueError("Choose an Overpass JSON file smaller than 8 MB.")
            data = json.loads(self.rfile.read(size))
            lat, lon, radius = parse_location(data["lat"], data["lon"], data["radius"])
            self.send_json(build_scene(data["map"], lat, lon, radius, "OpenStreetMap · imported JSON"))
        except (ValueError, TypeError, KeyError, UnicodeDecodeError) as error:
            self.send_json({"error": f"Unable to import map. {error}"}, 400)

    def calibrate_video(self):
        try:
            from video_calibration import calibrate_clip
        except ImportError:
            self.send_json({"error": "Install requirements-auto.txt to enable video calibration."}, 503)
            return
        try:
            remaining = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            remaining = 0
        if remaining > MAX_VIDEO_BYTES:
            self.send_json({"error": "Choose an MP4 file up to 1 GiB."}, 413)
            return
        if remaining <= 0 or self.headers.get_content_type() != "video/mp4":
            self.send_json({"error": "Choose a nonempty MP4 file."}, 400)
            return
        try:
            with NamedTemporaryFile(suffix=".mp4") as upload:
                while remaining:
                    chunk = self.rfile.read(min(remaining, 256 * 1024))
                    if not chunk:
                        raise ValueError("The MP4 transfer ended early. Select the file again.")
                    upload.write(chunk)
                    remaining -= len(chunk)
                upload.flush()
                result = calibrate_clip(Path(upload.name))
        except ValueError as error:
            self.send_json({"error": str(error)}, 422)
            return
        except OSError:
            self.send_json({"error": "Could not read or store the MP4 on this computer."}, 500)
            return
        self.send_json(result)

    def match_image(self):
        try:
            from auto_match import match_chicago
        except ImportError:
            self.send_json({"error": "Install requirements-auto.txt to enable automatic matching."}, 503)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_RESPONSE_BYTES or self.headers.get_content_type() != "image/jpeg":
                raise ValueError("Expected a JPEG image smaller than 8 MB.")
            self.send_json(match_chicago(self.rfile.read(size)))
        except ValueError as error:
            self.send_json({"error": str(error)}, 422)
        except OSError as error:
            self.send_json({"error": str(error)}, 500)

    def estimate_camera(self):
        try:
            from calibrate_camera import estimate_frame
        except ImportError:
            self.send_json({"error": "Install requirements-auto.txt to enable camera estimation."}, 503)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 200_000:
                raise ValueError("Expected a correspondence JSON file smaller than 200 KB.")
            data = json.loads(self.rfile.read(size))
            frame = data["frame"]
            if len(frame["pairs"]) > 120:
                raise ValueError("Use up to 120 landmarks per frame.")
            self.send_json(estimate_frame(frame, data.get("ground_altitude_m"), data.get("vertical_datum")))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.send_json({"error": str(error)}, 422)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Multiview Geometry is running at {url}", flush=True)
        if not args.no_browser:
            Timer(0.25, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
