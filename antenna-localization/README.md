# App 2 · Chicago Hybrid Localization

Estimate a camera pose from exterior landmarks and reconstruct antenna positions from multiple lab photos. The app combines a **local vision-language model (Qwen3-VL 2B via Ollama)** with OpenCV feature matching, checkerboard calibration, the Chicago 3D map, and measured rooftop LiDAR controls.

The browser and Python server run on this computer. The vision endpoint is bound to loopback, and the app uses an installed local GGUF model and a bundled reference catalog. Camera and antenna geometry run locally with or without the model. Set Ollama to local-only mode before using vision.

## Start

Create a Python 3.9 or newer environment in this directory.

```sh
cd antenna-localization
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For building recognition, corner suggestions, or semantic map comparison, [install Ollama](https://ollama.com/download). Stop any existing Ollama server on the default port, then start Ollama in [local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) in a separate terminal.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

Download the model weights once. Package and model installation require network access. The app can run offline after installation.

```sh
ollama pull qwen3-vl:2b-instruct
```

Pass explicit paths to the JPEG or PNG photos on your computer. The three December lab views use the app's preset board and window regions. For new photos use a board with 14 × 7 inner corners, preserve the same camera/lens setting across views, and choose the visible exterior crop in the app. Keep the board stationary across views and measure its physical square size before estimating metric positions.

```sh
.venv/bin/python server.py --photos /path/to/first.jpg /path/to/second.jpg /path/to/third.jpg
```

The server opens [the local app](http://127.0.0.1:8031/). Use `--no-open` to start without opening the browser or `--port` to choose a free port. An existing local report can be supplied with `--checkerboard-report /path/to/checkerboard_report.json`. The app uses map and calibration assets from the repository root. Set `CHICAGO_STUDIO_DIR` only if those assets live in another checkout.

## Workflow

1. Choose **Calibrate Cameras** to fit the lens and check separate checkerboard observations.
2. Select **Exterior AI Crop** if needed, then choose **Detect Buildings from Photo** to compare the crop with bundled building photos. **Search Reference DB** filters the local catalog by name. Photo credits are in [the reference attributions](references/ATTRIBUTION.md).
3. Use **Auto-mark Corners & Estimate Position** to transfer calibrated image features onto the new photo. The optional local model proposes corner identities and locations. Image matching, corner detection, and independent checks determine whether to accept a map pose. You can also pair and check map corners manually.
4. For the December 18 final lab photo choose **Fit Measured LiDAR Roofs** to test the 727 West Madison roof and a separate Arkadia roof. The [2022 Cook County LiDAR archive](https://clearinghouse.isgs.illinois.edu/node/1879) supplies the measured roof points. These samples cover part of the roofs.
5. Mark the same physical antenna in two full-board views and choose **Triangulate Antennas**. A GPS candidate also requires a verified map pose in a view with confirmed board registration and a measured scale.

The final lab photo's LiDAR fit did not pass its independent check. Its partial board was also unresolved for GPS registration. Local antenna coordinates and reprojection errors are distinct from validated geographic coordinates.

## Verify

```sh
.venv/bin/python -B -m unittest -v
```

The tests use synthetic geometry and mocked responses at the local-model boundary. The repository contains code, measured map controls, and licensed building reference photos. Supply lab photos and their measurement results locally.
