import { cameraForPose, localFrame, parseTrackCsv, prepareTracks, timestampUTC, trackAt } from "./aircraft-geometry.js";

const $ = id => document.getElementById(id);
const panel = $("aircraft");
const video = $("aircraft-video");
const photo = $("aircraft-photo");
const canvas = $("aircraft-overlay");
const ctx = canvas.getContext("2d");
const stage = $("aircraft-stage");
const mode = $("aircraft-camera-mode");
const start = $("aircraft-start-utc");
const ground = $("aircraft-ground-height");
const targetHeight = $("aircraft-target-height");
const seek = $("aircraft-demo-time");
const demoButton = $("aircraft-load-demo");
const measure = $("aircraft-measure");
const status = $("aircraft-status");
const trackInfo = $("aircraft-track-info");
const reading = $("aircraft-reading");
const demoStart = Date.UTC(2026, 0, 1, 12, 0);
let configurations = [];
let loaded = null;
let tracks = null;
let prepared = null;
let geometry = null;
let hasGround = false;
let mediaUrl = null;
let revision = 0;
let demo = false;
let picking = false;
let picked = null;
let frameRequest = 0;

function setStatus(message) {
  if (status.textContent !== message) status.textContent = message;
}

function configurePoses(list) {
  configurations = list;
  mode.replaceChildren(...list.map((item, index) => new Option(item.label, String(index))));
  mode.disabled = !list.length;
  geometry = null;
  prepared = null;
}

function number(input) {
  return input.value.trim() === "" ? NaN : Number(input.value);
}

function calibrate() {
  const selected = configurations[Number(mode.value)];
  const altitude = number(ground);
  geometry = null;
  prepared = null;
  hasGround = Number.isFinite(altitude) && Math.abs(altitude) <= 10000;
  if (selected) {
    const frame = localFrame(selected.pose.world_origin, hasGround ? altitude : 0);
    geometry = cameraForPose(selected.pose, frame);
    if (tracks && hasGround) prepared = prepareTracks(tracks.tracks, frame);
  }
  measure.disabled = !geometry;
  if (!geometry) setPicking(false);
  draw();
}

function setPicking(value) {
  picking = value;
  canvas.classList.toggle("picking", value);
  measure.setAttribute("aria-pressed", String(value));
  if (value) {
    video.pause();
    reading.textContent = "Click the aircraft in the displayed frame.";
  }
}

function clearMedia() {
  loaded = null;
  demo = false;
  video.pause();
  cancelPlayback();
  video.removeAttribute("src");
  video.load();
  photo.removeAttribute("src");
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = null;
  stage.hidden = true;
  $("aircraft-demo-controls").hidden = true;
  start.readOnly = false;
  ground.readOnly = false;
  picked = null;
  setPicking(false);
  reading.textContent = "";
  configurePoses([]);
}

export function setRecordedAircraftTracks(file, imported, utc, height, label) {
  if (!loaded || loaded.file !== file || demo) return false;
  tracks = imported;
  start.value = utc;
  ground.value = String(height);
  $("aircraft-track-name").textContent = `${label} · ${tracks.tracks.size} aircraft`;
  trackInfo.textContent = imported.skipped ? `${imported.skipped} incomplete or invalid rows skipped.` : "";
  calibrate();
  return true;
}

export function setAircraftMedia(file, result) {
  revision++;
  const wasDemo = demo;
  clearMedia();
  if (wasDemo) {
    tracks = null;
    ground.value = "";
    $("aircraft-track-name").textContent = "";
  }
  start.value = "";
  if (!file || !result) {
    setStatus("Load a calibrated photo or MP4, or try the synthetic demo.");
    trackInfo.textContent = "";
    return;
  }
  const choices = result.modes.filter(item => item.pose).map(item => ({
    label: result.duration_s === 0 ? "Single photo" :
      item.requested_frames === 1 ? "Single frame" : `Average · up to ${item.requested_frames}`,
    pose: item.pose,
  }));
  if (!choices.length) {
    setStatus("The input needs a camera estimate before aircraft positions can be projected.");
    return;
  }
  configurePoses(choices);
  mode.value = String(choices.length - 1);
  loaded = { file, kind: result.duration_s > 0 ? "video" : "photo" };
  mediaUrl = URL.createObjectURL(file);
  const usePreview = loaded.kind === "photo" && result.preview?.jpeg;
  video.hidden = loaded.kind !== "video";
  photo.hidden = loaded.kind !== "photo";
  if (!video.hidden) video.src = mediaUrl;
  else photo.src = usePreview ? `data:image/jpeg;base64,${result.preview.jpeg}` : mediaUrl;
  stage.hidden = false;
  calibrate();
  document.dispatchEvent(new CustomEvent("studio-aircraft-media-ready", { detail: file }));
}

function readPixel() {
  if (!geometry || !picked || picking) return;
  const u = picked[0] * geometry.width, v = picked[1] * geometry.height;
  const direction = geometry.heading(u, v);
  let result = `Pixel (${Math.round(u)}, ${Math.round(v)}) · Bearing ${direction.bearing.toFixed(2)}° · Elevation ${direction.elevation.toFixed(2)}°`;
  const h = number(targetHeight);
  if (Number.isFinite(h) && Math.abs(h) <= 100000 && hasGround) {
    const fix = geometry.intersectHeight(u, v, h);
    result += fix ? ` · At the supplied altitude: ${fix.lat.toFixed(5)}°, ${fix.lon.toFixed(5)}° · Slant range ${(fix.range / 1000).toFixed(2)} km`
      : " · Position needs an upward ray and an altitude above the camera.";
  } else if (Number.isFinite(h) && !hasGround) result += " · Enter map-origin ground height to estimate a position.";
  reading.textContent = result;
}

function overlaySize() {
  const image = loaded?.kind === "video" ? video : photo;
  if (stage.hidden || image.hidden) return null;
  const rect = image.getBoundingClientRect(), outer = stage.getBoundingClientRect();
  const source = loaded.kind === "video" ? [video.videoWidth, video.videoHeight] : [photo.naturalWidth, photo.naturalHeight];
  if (!rect.width || !rect.height || !source[0] || !source[1]) return null;
  const factor = Math.min(rect.width / source[0], rect.height / source[1]);
  const w = factor * source[0], h = factor * source[1];
  const dpr = window.devicePixelRatio || 1;
  canvas.style.left = `${rect.left - outer.left + (rect.width - w) / 2}px`;
  canvas.style.top = `${rect.top - outer.top + (rect.height - h) / 2}px`;
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const width = Math.round(w * dpr), height = Math.round(h * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width; canvas.height = height;
  }
  return { w, h, dpr };
}

function draw(presentationTime) {
  if (!loaded) return;
  const box = overlaySize();
  const videoTime = Number.isFinite(presentationTime) ? presentationTime : video.currentTime;
  const seconds = demo ? Number(seek.value) : loaded.kind === "video" ? videoTime : 0;
  if (demo) $("aircraft-demo-second").textContent = `${seconds.toFixed(1)} s`;
  if (box) {
    ctx.setTransform(box.dpr, 0, 0, box.dpr, 0, 0);
    ctx.clearRect(0, 0, box.w, box.h);
  }
  if (!geometry) {
    setStatus("Load a calibrated photo or MP4, or try the synthetic demo.");
    return;
  }
  if (picked && box) {
    const [x, y] = [picked[0] * box.w, picked[1] * box.h];
    ctx.strokeStyle = "#ffce75";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x - 10, y); ctx.lineTo(x + 10, y);
    ctx.moveTo(x, y - 10); ctx.lineTo(x, y + 10);
    ctx.stroke();
    readPixel();
  }
  const fileStart = timestampUTC(start.value);
  if (!hasGround) {
    setStatus("Enter the WGS‑84 ground height at the map origin to project ADS‑B positions.");
    return;
  }
  if (!prepared) {
    setStatus("Load an ADS‑B CSV to display predicted positions, or select Measure pixel.");
    return;
  }
  if (!Number.isFinite(fileStart)) {
    setStatus("Enter the photo time or clip start time as ISO 8601 with Z or a UTC offset.");
    return;
  }
  const absolute = fileStart + 1000 * seconds;
  let timed = 0, onScreen = 0;
  for (const [id, rows] of prepared) {
    const current = trackAt(rows, absolute);
    if (!current) continue;
    timed++;
    const projection = geometry.project(current);
    if (projection.status !== "inside") continue;
    onScreen++;
    if (!box) continue;
    const toCanvas = pt => [pt.u * box.w / geometry.width, pt.v * box.h / geometry.height];
    const [x, y] = toCanvas(projection);
    let inTrail = false;
    ctx.strokeStyle = "rgba(84, 242, 221, 0.8)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let past = 6; past >= 0; past--) {
      const sample = trackAt(rows, absolute - past * 1000);
      const projected = sample && geometry.project(sample);
      if (projected?.status !== "inside") { inTrail = false; continue; }
      const [sx, sy] = toCanvas(projected);
      if (inTrail) ctx.lineTo(sx, sy);
      else ctx.moveTo(sx, sy);
      inTrail = true;
    }
    ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 7, 0, 2 * Math.PI); ctx.stroke();
    ctx.font = "600 13px system-ui";
    ctx.textAlign = x > box.w * .75 ? "right" : "left";
    const textX = x + (ctx.textAlign === "right" ? -11 : 11);
    ctx.fillStyle = "#b8fff3";
    ctx.strokeStyle = "#132524"; ctx.lineWidth = 3;
    ctx.strokeText(id, textX, y - 9);
    ctx.fillText(id, textX, y - 9);
  }
  if (!timed) setStatus("No track samples bracket this frame time within 20 seconds.");
  else setStatus(`${onScreen} projected inside the frame · ${timed} synchronized aircraft${demo ? " · synthetic track" : ""}`);
}

function cancelPlayback() {
  if (!frameRequest) return;
  if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameRequest);
  else cancelAnimationFrame(frameRequest);
  frameRequest = 0;
}

function queuePlayback() {
  if (frameRequest) return;
  const onFrame = mediaTime => {
    frameRequest = 0;
    draw(mediaTime);
    if (!video.paused && loaded?.kind === "video") queuePlayback();
  };
  frameRequest = video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback((_, metadata) => onFrame(metadata.mediaTime))
    : requestAnimationFrame(() => onFrame());
}

for (const name of ["loadedmetadata", "seeked"]) video.addEventListener(name, draw);
for (const name of ["pause", "ended"]) video.addEventListener(name, () => { cancelPlayback(); draw(); });
video.addEventListener("play", queuePlayback);
video.addEventListener("error", () => {
  if (loaded?.kind === "video") trackInfo.textContent = "Safari could not play this MP4 track.";
});
photo.addEventListener("load", draw);
new ResizeObserver(draw).observe(stage);
seek.addEventListener("input", draw);
mode.addEventListener("change", calibrate);
ground.addEventListener("input", calibrate);
start.addEventListener("input", draw);
targetHeight.addEventListener("input", readPixel);
measure.addEventListener("click", () => {
  if (!geometry) return;
  setPicking(!picking);
  if (!picking) { reading.textContent = ""; readPixel(); }
});
canvas.addEventListener("click", event => {
  if (!picking || !geometry) return;
  const rect = canvas.getBoundingClientRect();
  picked = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
  setPicking(false);
  draw();
});

$("aircraft-track").addEventListener("change", async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  if (demo) {
    trackInfo.textContent = "Upload and calibrate a real photo or clip before attaching a recorded track.";
    return;
  }
  const request = revision;
  try {
    if (file.size > 12 * 1024 * 1024) throw new Error("Export a shorter CSV segment up to 12 MB.");
    const imported = parseTrackCsv(await file.text());
    if (request !== revision) return;
    tracks = imported;
    $("aircraft-track-name").textContent = `${file.name} · ${tracks.tracks.size} aircraft`;
    trackInfo.textContent = imported.skipped ? `${imported.skipped} incomplete or invalid rows skipped.` : "";
    calibrate();
  } catch (error) {
    if (request === revision) trackInfo.textContent = error.message;
  }
});

async function loadDemo() {
  const request = ++revision;
  demoButton.disabled = true;
  try {
    const response = await fetch("/api/reference-camera");
    if (!response.ok) throw new Error("Could not read the Chicago reference camera.");
    const pose = await response.json();
    if (request !== revision) return;
    clearMedia();
    demo = true;
    loaded = { kind: "photo" };
    const demoGround = 155;
    const frame = localFrame(pose.world_origin, demoGround);
    const camera = cameraForPose(pose, frame);
    const rows = ["timestamp_utc,aircraft_id,lat,lon,altitude_wgs84_m"];
    for (let second = 0; second <= 40; second += 2) {
      const direction = camera.ray(camera.width * (.22 + .55 * second / 40),
        camera.height * (.15 + .04 * Math.sin(second / 20)));
      const point = camera.center.map((n, i) => n + (12500 + second * 45) * direction[i]);
      const position = frame.toGeodetic(point);
      rows.push([new Date(demoStart + 1000 * second).toISOString(), "DEMO01", ...position].join(","));
    }
    tracks = parseTrackCsv(rows.join("\n"));
    start.value = new Date(demoStart).toISOString();
    ground.value = String(demoGround);
    start.readOnly = true; ground.readOnly = true;
    $("aircraft-track-name").textContent = "Synthetic Chicago demo · DEMO01";
    trackInfo.textContent = "Demo ground height and flight coordinates are synthetic.";
    photo.src = "/reference.png";
    photo.hidden = false;
    video.hidden = true;
    stage.hidden = false;
    seek.value = "12";
    $("aircraft-demo-controls").hidden = false;
    configurePoses([{ label: "Chicago original · demo", pose }]);
    calibrate();
  } catch (error) {
    if (request === revision) setStatus(error.message);
  } finally {
    demoButton.disabled = false;
  }
}

demoButton.addEventListener("click", loadDemo);
if (new URLSearchParams(location.search).get("aircraft") === "demo") {
  loadDemo().then(() => panel.scrollIntoView({ block: "start" }));
}
