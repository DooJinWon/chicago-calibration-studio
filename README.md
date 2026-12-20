# Chicago Camera Projects

| App | What it does | Run it |
| --- | --- | --- |
| **App 1 · Chicago Calibration Studio and ADS-B** | Calibrates photos and video against three Chicago references and projects recorded aircraft tracks. | Run the [Studio launcher](run_aircraft.command) from the repository root. |
| **App 2 · Chicago Hybrid Localization** | Uses local Qwen3-VL for visual suggestions, triangulates marked antennas, and displays local GPS estimates from the measured window facades. | Open [the second app and setup instructions](antenna-localization/README.md). |

## App 1 · Chicago Calibration Studio

Chicago Calibration Studio estimates the viewing direction of a camera from photographs and short videos of the Chicago skyline. It compares an upload with three calibrated views, tests the resulting camera against building geometry, and displays the result on a local 3D map. If recorded ADS-B data are available for the same time, it can also project aircraft positions onto the footage.

The app is intended for cameras near the Chicago reference location. It runs a Python server on localhost and uses Safari for the interface. The bundled 3D scene has 500 building volumes.

## Run on macOS

From the repository root, create an environment with Python 3.9 and install the application dependencies. These versions were tested on macOS. If your Python 3.9 interpreter is named `python3`, use that name in the first command.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp -n studio/reference-session.seed.json studio/reference-session.json
bash run_aircraft.command
```

The launcher picks an available localhost port and opens Safari. It also prints the URL in Terminal. Leave the terminal running while you use the app. To choose a port, run `bash run_aircraft.command 8024`. To open the calibration editor with the manual ADS-B overlay and without the historical lookup panel, run `bash run.command` and visit [http://127.0.0.1:8013/](http://127.0.0.1:8013/).

The seed file contains the saved Chicago calibration from this snapshot. Changes made with **Fit and save reference** go to `studio/reference-session.json`. The verification and map experiments use that file when it is present. Keep a copy if you want to compare results before and after an edit.

## Estimate a camera

1. In **Photo and video calibration**, select **Open photo or MP4**. A still image is processed once. An MP4 is sampled at up to ten positions across the clip.
2. For video, compare **Single frame**, **Average · up to 5**, and **Average · up to 10**. The app counts the usable fits in each group and checks the aggregate poses on separate sampled frames when available. Short clips with a stationary camera are the best fit for this comparison.
3. Select an estimate and click **Show on 3D map** to compare the camera directions and fields of view. The matching path assumes the saved camera center, so the reported position inherits the location of the reference camera.

In the reference editor, use identifiable building corners that can also be located on the map. A line annotation uses two existing point landmarks on the same building and image samples along the visible edge. Saving a fit compares the available point and line combinations using held-out reference landmarks.

### Estimate a separate position for each photo

Use **Open images** in the image and map workspace. Pair a visible exterior corner with the same corner on the 3D map. Select **Estimate from mapped corners** for each photo. The fit solves for camera position and direction together. It needs at least six distinct corners from two buildings, spread across the image and at different heights and depths. It uses the current **Input radial k1** value and fits focal length when no measurement is supplied.

Mark two or more points on a separate building as **Check only** to measure the reprojection error on corners excluded from the fit. A low pixel error measures agreement with the selected map geometry. Measuring absolute position accuracy requires surveyed control or another independent position measurement.

The lab verifier searches the specified exterior rectangles using the existing feature matcher. A reference match can provide a direction candidate. Verified matches to mapped corners are required to compute a separate camera position. The rectangles in `studio/lab-window-hints.json` use fractions of the full image in left, top, right, bottom order. Start Studio on port 8027 before running the check.

```sh
.venv/bin/python -B studio/check_lab_photos.py --port 8027 \
  --output results/lab-map-pose.json \
  "$HOME/Downloads/20261218_140928.jpg" \
  "$HOME/Downloads/20261218_140937.jpg" \
  "$HOME/Downloads/20261218_140948.jpg"
```

### Reference images

- [Chicago original](multiview_geometry/projects/chicago_arkadia/chicago_frame.png) is the manually calibrated reference image.
- [West](studio/calibration-references/west.png) comes from frame index 150 of `20261209T135705.644685957_video_10secs_snippet.mp4`.
- [Northwest](studio/calibration-references/northwest.png) comes from frame index 150 of `20261211T132914.326206723_video_10secs_snippet.mp4`.

The two auxiliary poses are approximate. Their initial calibration and source filenames are recorded in [references.json](studio/calibration-references/references.json). Test uploads are supplied separately.

### How the estimate is checked

The matcher finds correspondences between the upload and reference views using SIFT. It also tries LoFTR if the outdoor checkpoint `loftr_outdoor.ckpt` is already in the PyTorch Hub checkpoints directory. The camera fit uses matching rays to estimate heading, pitch, roll, and focal length at the saved camera center. The camera model uses a centered principal point and supports one radial distortion coefficient.

The roof refinement pass projects candidate roof edges into the frame, associates nearby image line segments, and refits the orientation and field of view. It checks whether the matches cover several buildings and spread across the image. The update is accepted only when its separate checks support it. A poor or ambiguous fit can leave the reference-based estimate in place.

Image-feature RMS measures how well the reference-based projection predicts matching image points. Map-corner and roofline errors measure agreement with mapped building geometry. These residuals depend on the working image resolution and the quality of the correspondences. They do not establish an absolute heading error unless there is an independent measurement of the true heading.

In the five-photo development comparison, the three-reference matcher produced estimates for four uploads. It had insufficient overlap for `20261215_090753.jpg`, and none of the roof updates passed the acceptance checks. The standalone map search found competing headings or a skyline mismatch on the same set. These are results from the development run with the original footage and workstation cache.

In a check of the repository files with an empty LoFTR cache, the three references and the 500-building map loaded successfully. The December 14 Android clip used in the ADS-B demo produced estimates for all three video modes. The West-facing test still `20261215_090822.jpg` returned insufficient overlap in that SIFT-only check.

### Lens distortion

**Fit and save reference** compares a points-only radial fit with the existing reference fits when there are enough distributed landmarks. The app reports the trial coefficient and held-out pixel error. It selects the radial fit if it improves held-out RMS by more than 0.1 px over the best existing model.

Set **Input radial k1** before opening a photo or MP4 if you know the coefficient for that lens, zoom, and crop. Leave it at zero for footage without a measured coefficient. Input and reference coefficients are independent. The app rectifies the corresponding images for matching and roof refinement, then maps the preview points and aircraft overlays back into the original image coordinates.

The coefficient uses the half-diagonal of the image as its unit of radius. For an OpenCV calibration with a centered principal point and square pixels, convert the first coefficient with `k1_studio = k1_opencv * (hypot(width, height) / (2 * focal_px))**2`. This model uses the first radial term only. A fit from outdoor landmarks is provisional. A checkerboard sequence for the same lens and zoom can provide an independent measurement.

To repeat a Terminal comparison with a measured coefficient, add `--radial-k1 VALUE` to the verifier command.

## Overlay recorded ADS-B

Open a video and wait for calibration. With `run_aircraft.command`, the **Automatic ADS-B · 3D flight paths** panel first looks for local records. A recognized filename may provide a time estimate. Use **Recording UTC** to enter a verified clip start and reload if the image clock or capture metadata differ from the filename. The optional archive download pulls historical traces from [adsb.lol](https://github.com/adsblol). A day of traces can be several gigabytes.

For manual import, use **Open ADS-B CSV** in **Aircraft tracking**. The CSV uses the following header.

```text
timestamp_utc,aircraft_id,lat,lon,altitude_wgs84_m
```

Use ISO 8601 timestamps with a timezone offset, latitude and longitude in decimal degrees, and geometric altitude in meters above the WGS 84 ellipsoid. Set the recording start and the ellipsoid height of the map origin. For an MP4, the player time is added to the start timestamp. The overlay converts aircraft coordinates into the map's local east, north, and up axes and interpolates between nearby observations. The 3D panel can show synchronized tracks outside the video frame.

For the December 14 Android clip named `20261214T130802.202463233_android_10secs_snippet.mp4`, the visible clock gave a start near `2026-12-14T19:08:08.067Z`. The Chicago map-origin ellipsoid height used in that demo was approximately 147.197 m. Window reflections, precipitation, distance, and an uncertain recording clock can make an aircraft difficult to verify in the footage. A projected marker shows a predicted image position from the ADS-B record and camera fit.

## Run a comparison from Terminal

Start Studio on a known port, then run the verifier in a second terminal from the repository root. Replace the media paths with your copies.

```sh
.venv/bin/python -B studio/verify.py \
  --port 8024 --verify-three-references \
  photo.jpg stationary-clip.mp4
```

The verifier prints the reference set and the estimates returned for each file. Add `--output report.json` to save the diagnostics to a new file.

The independent map search is useful for testing whether the skyline and mapped roof edges can resolve the heading without reference-image matching. Its skyline segmentation also requires Transformers and the SegFormer checkpoint. Install them before running this experiment if you have not used it on this machine.

```sh
.venv/bin/python -m pip install 'transformers==4.57.6'
.venv/bin/python -B studio/chicago_map_stage1.py \
  --studio . --output results/map-search photo1.jpg photo2.jpg
```

Open `results/map-search/index.html` to inspect the overlays. The same directory contains a CSV and JSON report with the candidate heading, fit support, and the reason for rejecting an estimate if applicable.

## Repository notes

- [studio/](studio/) contains the editor, photo and video comparison, roof refinement experiments, and the ADS-B interface and server extension.
- [multiview_geometry/](multiview_geometry/) contains camera projection, landmark handling, video registration, and the Chicago map data used by the app.
- The 3D building geometry combines OpenStreetMap and FEMA data. The app credits [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
- Raw recordings, test uploads, working reports, Python environments, and downloaded ADS-B archives are kept locally. The three reference images and saved seed calibration are included so a new checkout can run the editor.
