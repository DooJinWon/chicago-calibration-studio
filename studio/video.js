import { setAircraftMedia } from "./aircraft.js";
import { clearVideoCameraMap, showVideoCameraOnMap } from "./app.js";

const input = document.getElementById("video-file");
const radial = document.getElementById("video-radial-k1");
const status = document.getElementById("video-status");
const progress = document.getElementById("video-progress");
const resultPanel = document.getElementById("video-result");
const rows = document.getElementById("video-rows");
const previewPanel = document.getElementById("video-preview");
const figures = document.getElementById("video-figures");
const overlayControls = document.getElementById("video-overlay-controls");
const landmarkLabels = document.getElementById("video-landmark-labels");
const diagnostics = document.getElementById("video-diagnostics");
const mapControls = document.getElementById("video-map-controls");
const mapMode = document.getElementById("video-map-mode");
const showMap = document.getElementById("show-video-map");
let photoInput = false;

function label(count) {
  return count === 1 ? (photoInput ? "Single photo" : "Single frame") : `Average · up to ${count}`;
}

function position(camera, method) {
  if (!camera) return "—";
  if (method === "reference_center") return "Reference location";
  return `${camera.lat.toFixed(5)}, ${camera.lon.toFixed(5)} · ${camera.height_above_reference_m.toFixed(1)} m above mapped ground`;
}

function compareModes(result) {
  const measured = result.modes.filter((mode) => mode.rms_px !== null);
  const lowest = Math.min(...measured.map((mode) => mode.rms_px));
  const showMapRms = result.modes.some((mode) => mode.map_check_points > 0);
  document.getElementById("video-rms-heading").textContent =
    result.method === "reference_center" ? "Image feature RMS" : "Validation RMS";
  document.getElementById("video-map-rms").hidden = !showMapRms;
  rows.replaceChildren();
  for (const mode of result.modes) {
    const camera = mode.camera;
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = label(mode.requested_frames);
    const row = document.createElement("tr");
    row.append(name);
    const values = [
      `${mode.used_frames} / ${mode.requested_frames}`,
      Object.entries(mode.references ?? {}).map(([name, count]) =>
        photoInput ? name : `${name} (${count})`).join(", ") || "—",
      mode.rms_px === null ? "—" : `${mode.rms_px.toFixed(2)} px`,
      mode.evaluation_frames ? `${mode.evaluation_frames} / ${mode.evaluation_points}` : "—",
      camera ? `${camera.heading_deg.toFixed(1)}° / ${camera.pitch_deg.toFixed(1)}°` : "—",
      camera ? `${camera.horizontal_fov_deg.toFixed(1)}°` : "—",
      mode.roof_trials ? `${mode.roof_updates} / ${mode.roof_trials} accepted` : "—",
      position(camera, result.method),
    ];
    if (showMapRms) values.splice(4, 0, mode.map_check_points
      ? `${mode.map_rms_px.toFixed(2)} px · ${mode.map_check_points} points` : "—");
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    if (mode.rms_px !== null) {
      row.cells[3].classList.add("video-rms");
      if (measured.length > 1 && mode.rms_px.toFixed(2) === lowest.toFixed(2)) row.cells[3].classList.add("best");
    }
    rows.append(row);
  }
  return measured;
}

function setMapOptions(result, fileName, previewImage) {
  const fits = result.map_scene ? result.modes.filter((mode) => mode.camera) : [];
  mapControls.hidden = !fits.length;
  mapMode.replaceChildren(...fits.map((mode) => new Option(label(mode.requested_frames), mode.requested_frames)));
  showMap.onclick = null;
  if (!fits.length) return;
  const ranked = [...fits].sort((a, b) =>
    (a.rms_px ?? Infinity) - (b.rms_px ?? Infinity) || b.used_frames - a.used_frames);
  mapMode.value = String(ranked[0].requested_frames);
  const showSelected = () => {
    const fit = fits.find((mode) => mode.requested_frames === Number(mapMode.value));
    if (!fit) return;
    showVideoCameraOnMap({
      scene: result.map_scene, camera: fit.camera, pose: fit.pose,
      method: result.method, modeLabel: label(fit.requested_frames), fileName,
      landmarks: result.preview?.map_landmarks?.world ?? [],
      previewImage, preview: result.preview, references: result.reference_views ?? [],
      preferredReference: Object.entries(fit.references ?? {}).sort(([, a], [, b]) => b - a)[0]?.[0],
    });
  };
  showMap.onclick = showSelected;
  mapMode.onchange = () => {
    if (!document.getElementById("return-image-map").hidden) showSelected();
  };
}

function drawFigure(image, preview, observations, count) {
  const figure = document.createElement("figure");
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.setAttribute("aria-label", count === null ? (photoInput ? "Input photo" : "Decoded video frame") : `${label(count)} reprojection`);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0);
  if (count !== null) {
    const sx = canvas.width / preview.width;
    const sy = canvas.height / preview.height;
    const radius = Math.max(4, Math.round(canvas.width / 220));
    ctx.lineWidth = 2;
    observations.measured.forEach(([x, y], index) => {
      const [u, v] = observations.predicted[count][index];
      ctx.strokeStyle = "#ffbd48";
      ctx.beginPath();
      ctx.arc(x * sx, y * sy, radius, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.strokeStyle = "#34e8df";
      ctx.beginPath();
      ctx.moveTo(u * sx - radius, v * sy);
      ctx.lineTo(u * sx + radius, v * sy);
      ctx.moveTo(u * sx, v * sy - radius);
      ctx.lineTo(u * sx, v * sy + radius);
      ctx.stroke();
      if (observations.labels) {
        const number = String(index + 1);
        ctx.font = "bold 19px system-ui";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#132524";
        ctx.fillStyle = "#fff";
        ctx.strokeText(number, x * sx + radius + 3, y * sy - radius);
        ctx.fillText(number, x * sx + radius + 3, y * sy - radius);
        ctx.lineWidth = 2;
      }
    });
  }
  const caption = document.createElement("figcaption");
  caption.textContent = count === null ? (photoInput ? "Input photo" : "Decoded video frame") : label(count);
  figure.append(canvas, caption);
  return figure;
}

async function renderPreview(preview, method) {
  previewPanel.hidden = true;
  figures.replaceChildren();
  overlayControls.replaceChildren();
  overlayControls.hidden = true;
  landmarkLabels.replaceChildren();
  landmarkLabels.hidden = true;
  if (!preview) return;
  const image = new Image();
  image.src = `data:image/jpeg;base64,${preview.jpeg}`;
  try {
    await image.decode();
  } catch {
    return;
  }
  const map = preview.map_landmarks;
  const show = (observations) => {
    const available = Object.keys(observations.predicted).map(Number);
    const average = available.filter((count) => count > 1).at(-1);
    const selected = [available.includes(1) ? 1 : null, average].filter((count) => count != null);
    if (!selected.length) selected.push(null);
    figures.replaceChildren(...selected.map((count) => drawFigure(image, preview, observations, count)));
    const pointType = observations.labels ? "Mapped landmarks" : "Image features";
    let note = photoInput ? "Input photo." : `Preview frame at ${preview.time_s.toFixed(2)} s.`;
    if (available.length) {
      note = `${photoInput ? "Photo validation." : `Validation frame at ${preview.time_s.toFixed(2)} s.`} ${pointType}: ${observations.measured.length}. Amber circles show detections. Cyan crosses show projections.`;
      if (method === "reference_center" && !map) note += " No map corners verified in this frame.";
    }
    document.getElementById("video-preview-note").textContent = note;
    landmarkLabels.replaceChildren();
    for (const label of observations.labels ?? []) {
      const item = document.createElement("li");
      item.textContent = label;
      landmarkLabels.append(item);
    }
    landmarkLabels.hidden = !landmarkLabels.children.length;
  };
  if (method === "reference_center" && map) {
    const choices = [
      [`Map corners (${map.measured.length})`, map],
      [`Image features (${preview.measured.length})`, preview],
    ];
    for (const [title, observations] of choices) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = title;
      button.setAttribute("aria-pressed", String(observations === map));
      button.addEventListener("click", () => {
        for (const control of overlayControls.children) control.setAttribute("aria-pressed", String(control === button));
        show(observations);
      });
      overlayControls.append(button);
    }
    overlayControls.hidden = false;
  }
  show(map ?? preview);
  previewPanel.hidden = false;
  return image;
}

async function showResult(result, fileName) {
  document.getElementById("video-name").textContent = fileName;
  document.getElementById("video-samples").textContent = photoInput ? "One photo" :
    `${result.duration_s.toFixed(2)} s · ${result.calibrated_frames}/${result.sampled_frames} sampled frames calibrated`;
  document.getElementById("video-method").textContent = ({
    map_landmarks: "Calibration from 3D map landmarks.",
    reference_center: "Direction and zoom from verified image matches. Roof updates require support from separate mapped buildings.",
  })[result.method] ?? "The input does not share enough verified features with the three reference images.";
  if (result.radial_k1) {
    document.getElementById("video-method").textContent += ` Input radial k1 ${result.radial_k1}.`;
  }
  const scored = compareModes(result);
  const evaluation = document.getElementById("video-evaluation");
  evaluation.textContent = scored.length
    ? (result.method === "reference_center"
      ? (photoInput ? "Image feature RMS uses held-out image matches from this photo." : "Image feature RMS uses held-out frames. Preview map corner RMS uses verified 3D landmarks in the displayed frame.")
      : "Validation RMS measures pixel alignment on the same separate check frames. Lower values mean closer alignment.")
    : (result.method
      ? "There were too few comparable check frames to measure validation error."
      : "Choose an image or clip that shares visible buildings with the reference views.");
  const list = document.getElementById("video-diagnostic-list");
  list.replaceChildren();
  for (const [reason, count] of Object.entries(result.diagnostics)) {
    const item = document.createElement("li");
    item.textContent = `${count} frame${count === 1 ? "" : "s"} · ${reason}`;
    list.append(item);
  }
  diagnostics.open = false;
  diagnostics.hidden = result.method === "reference_center" || list.children.length === 0;
  resultPanel.hidden = false;
  const previewImage = await renderPreview(result.preview, result.method);
  setMapOptions(result, fileName, previewImage);
}

input.addEventListener("change", async () => {
  const file = input.files[0];
  input.value = "";
  if (!file || !radial.reportValidity()) return;
  const k1 = radial.value || "0";
  clearVideoCameraMap();
  setAircraftMedia(null, null);
  resultPanel.hidden = true;
  mapControls.hidden = true;
  previewPanel.hidden = true;
  status.classList.remove("error");
  photoInput = !file.name.toLowerCase().endsWith(".mp4");
  if (!file.size) {
    status.textContent = "Choose a nonempty image or MP4.";
    status.classList.add("error");
    return;
  }
  input.disabled = true;
  progress.hidden = false;
  status.textContent = `Analyzing ${file.name} locally…`;
  try {
    const response = await fetch(photoInput ? "/api/studio-photo" : "/api/studio-video", {
      method: "POST",
      headers: {
        "Content-Type": photoInput ? (file.type || "application/octet-stream") : "video/mp4",
        "X-Radial-K1": k1,
      },
      body: file,
    });
    const result = await response.json().catch(() => null);
    if (!response.ok || !result) throw new Error(result?.error || "The local server could not analyze this file.");
    await showResult(result, file.name);
    setAircraftMedia(file, result);
    status.textContent = "";
  } catch (error) {
    status.classList.add("error");
    status.textContent = error instanceof TypeError ? "Could not reach the local calibration server." : error.message;
  } finally {
    progress.hidden = true;
    input.disabled = false;
  }
});
