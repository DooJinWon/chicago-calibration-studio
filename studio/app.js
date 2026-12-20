import { undistortOffset } from "./aircraft-geometry.js";

const $ = (id) => document.getElementById(id);
const imageCanvas = $("image-view");
const mapCanvas = $("map-view");
let referenceFrame, edgeDraft;
const mapInstructions = "Drag to orbit · Shift-drag to pan · Scroll to zoom";
const defaultMapView = () => ({ yaw: -0.46, tilt: 0.65, zoom: 1, x: 0, y: 0, top: false });
const state = {
  scene: null,
  bounds: null,
  frames: [],
  frame: null,
  pixel: null,
  world: null,
  hover: null,
  ground: { altitude: null, datum: "unspecified" },
  camera: defaultMapView(),
  videoMap: null,
  referencePose: null,
  referenceError: null,
  image: { zoom: 1, x: 0, y: 0 },
};

const colors = {
  background: "#172925",
  ground: "#344b43",
  wall: "#71988c",
  roof: "#afccc0",
  white: "#ecf5ed",
  image: "#f7ad54",
  map: "#a1f3d2",
};

function surface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { context, width, height };
}

function sceneBounds(buildings, extra = []) {
  const vertices = buildings.flatMap((building) => building.footprint).concat(extra);
  const east = vertices.map((point) => point[0]);
  const north = vertices.map((point) => point[1]);
  const lowE = Math.min(...east), highE = Math.max(...east);
  const lowN = Math.min(...north), highN = Math.max(...north);
  const height = Math.max(...buildings.map((building) => building.height_m));
  return { east: (lowE + highE) / 2, north: (lowN + highN) / 2, height,
    span: Math.max(highE - lowE, highN - lowN, height, 1) };
}

function projection(camera, bounds, width, height) {
  const scale = Math.min(width, height) / (bounds.span * 1.08) * camera.zoom;
  const cosYaw = Math.cos(camera.yaw), sinYaw = Math.sin(camera.yaw);
  const cosTilt = Math.cos(camera.tilt), sinTilt = Math.sin(camera.tilt);
  return ([east, north, up]) => {
    const e = east - bounds.east, n = north - bounds.north;
    const forward = e * sinYaw + n * cosYaw;
    const z = up - bounds.height * 0.35;
    return {
      x: width / 2 + camera.x + scale * (e * cosYaw - n * sinYaw),
      y: height / 2 + camera.y - scale * (forward * sinTilt + z * cosTilt),
      depth: forward * cosTilt - z * sinTilt,
    };
  };
}

function path(context, points, { stroke, fill, close = true }) {
  context.beginPath();
  context.moveTo(points[0].x, points[0].y);
  for (const point of points.slice(1)) context.lineTo(point.x, point.y);
  if (close) context.closePath();
  if (fill) {
    context.fillStyle = fill;
    context.fill();
  }
  if (stroke) {
    context.strokeStyle = stroke;
    context.stroke();
  }
}

function drawGeometry(context, project, buildings, practice = false) {
  const shapes = buildings.map((building) => ({
    building,
    base: building.footprint.map(([e, n]) => project([e, n, 0])),
    roof: building.footprint.map(([e, n]) => project([e, n, building.height_m])),
  }));
  const depth = (points) => points.reduce((sum, point) => sum + point.depth, 0) / points.length;
  shapes.sort((a, b) => depth(b.base) - depth(a.base));
  for (const shape of shapes) {
    const { base, roof } = shape;
    context.lineWidth = 1;
    path(context, base, { stroke: colors.ground, fill: practice ? "#42574f" : null });
    for (let index = 0; index < base.length; index++) {
      const next = (index + 1) % base.length;
      if (practice) {
        path(context, [base[index], base[next], roof[next], roof[index]],
          { stroke: "#aaa898", fill: "#677872" });
      } else {
        path(context, [base[index], roof[index]], { stroke: colors.wall, close: false });
      }
    }
    path(context, roof, { stroke: practice ? "#e6ddbb" : colors.roof, fill: practice ? "#9b9f84" : null });
  }
  return shapes;
}

function drawGrid(context, project, bounds) {
  const step = bounds.span > 400 ? 100 : 50;
  const e0 = Math.floor((bounds.east - bounds.span * 0.7) / step) * step;
  const n0 = Math.floor((bounds.north - bounds.span * 0.7) / step) * step;
  const lines = Math.ceil(bounds.span * 1.4 / step);
  context.lineWidth = 1;
  for (let i = 0; i <= lines; i++) {
    const e = e0 + i * step, n = n0 + i * step;
    path(context, [project([e, n0, 0]), project([e, n0 + lines * step, 0])],
      { stroke: "#284039", close: false });
    path(context, [project([e0, n, 0]), project([e0 + lines * step, n, 0])],
      { stroke: "#284039", close: false });
  }
}

function marker(context, x, y, color, text = "", labelBefore = false) {
  context.beginPath();
  context.arc(x, y, 6, 0, Math.PI * 2);
  context.fillStyle = color;
  context.fill();
  context.lineWidth = 2;
  context.strokeStyle = "#142421";
  context.stroke();
  if (text !== "") {
    context.font = "bold 12px system-ui";
    context.lineWidth = 4;
    const labelX = labelBefore ? x - 9 - context.measureText(text).width : x + 9;
    context.strokeText(text, labelX, y - 7);
    context.fillStyle = colors.white;
    context.fillText(text, labelX, y - 7);
  }
}

function mapCoordinates(world, scene = state.scene) {
  const { origin, metres_per_degree: scale } = scene;
  const east = ((world.lon - origin.lon + 540) % 360 - 180) * scale.east;
  const north = (world.lat - origin.lat) * scale.north;
  if (world.height_above_ground_m !== null) return [east, north, world.height_above_ground_m];
  if (state.ground.altitude !== null && world.altitude_datum === state.ground.datum) {
    return [east, north, world.altitude_m - state.ground.altitude];
  }
  return null;
}

function worldCorner(building, index, kind) {
  const [east, north, lat, lon] = building.footprint[index];
  const height = kind === "roof" ? building.height_m : 0;
  const { altitude, datum } = state.ground;
  return {
    lat, lon,
    altitude_m: altitude === null ? null : altitude + height,
    altitude_datum: altitude === null ? null : datum,
    height_above_ground_m: height,
    height_source: kind === "roof" ? building.height_source : "Local ground plane",
    source: "OpenStreetMap",
    label: `${building.name} · ${kind} corner ${index + 1}`,
    osm_way_id: building.id,
    corner_index: index,
    corner_type: kind,
    local_m: { east, north, up: height },
    local_origin: state.scene.origin,
  };
}

let visibleCorners = [];

function activeMapView() {
  return state.videoMap?.view ?? state.camera;
}

function syncMapControls() {
  const video = state.videoMap;
  $("top-view").setAttribute("aria-pressed", String(activeMapView().top));
  $("return-image-map").hidden = !video;
  $("map-pick-control").hidden = Boolean(video);
  $("video-map-caption").hidden = !video;
  $("map-info").textContent = video ? `Chicago · ${video.modeLabel}` : mapInstructions;
  const choices = $("compare-reference-choice");
  $("compare-reference-control").hidden = !video?.references.length;
  choices.replaceChildren(...(video?.references ?? []).map(({name}) => new Option(name, name)));
  if (video) choices.value = video.referenceName ?? "";
  $("video-map-caption").textContent = video
    ? `${video.fileName} · ${video.camera.height_above_reference_m.toFixed(1)} m above mapped ground · Heading ${video.camera.heading_deg.toFixed(1)}° · ${video.scene.source}`
    : "";
  mapCanvas.setAttribute("aria-label", video ? "Chicago wireframe with reference and estimated video camera viewing directions"
    : "Click a building corner to select its 3D coordinates");
  $("workbench").classList.toggle("video-without-frame", Boolean(video && !video.frame));
  $("frame-panel").hidden = Boolean(video && !video.frame);
  $("frame-heading").textContent = video ? (video.modeLabel === "Single photo" ? "Photo validation" : "Video validation frame") : "Image frame";
  $("video-frame-info").hidden = !video;
  $("video-frame-info").textContent = video?.frame ? `${video.modeLabel === "Single photo" ? "" : `${video.frame.time.toFixed(2)} s · `}${video.frame.width} × ${video.frame.height} px` : "";
  $("image-info").hidden = Boolean(video);
  $("photo-actions").hidden = Boolean(video);
  $("frame-select").hidden = Boolean(video);
  $("map-form").hidden = Boolean(video);
  $("status").hidden = Boolean(video);
  $("camera-heading").closest(".camera-panel").hidden = Boolean(video);
  $("reference-heading").closest(".reference-tools").hidden = Boolean(video) || state.frame !== referenceFrame;
  $("pair-count").closest(".pairs").hidden = Boolean(video);
  imageCanvas.setAttribute("aria-label", video ? "Validation frame with the mapped video landmarks"
    : "Click the image to select a pixel");
}

export function showVideoCameraOnMap({ scene, camera, pose, method, modeLabel, fileName, landmarks, previewImage, preview,
  references = [], preferredReference }) {
  const point = mapCoordinates({ lat: camera.lat, lon: camera.lon,
    height_above_ground_m: camera.height_above_reference_m }, scene);
  const frame = previewImage && preview ? {
    image: previewImage, width: preview.width, height: preview.height, time: preview.time_s,
    pairs: (preview.map_landmarks?.measured ?? []).map(([x, y], index) => ({ id: index + 1, image: { x, y } })),
  } : null;
  const previous = state.videoMap;
  const refName = previous?.fileName === fileName && previous.referencePicked
    ? previous.referenceName : (preferredReference ?? references[0]?.name);
  state.videoMap = { scene, camera, pose, method, modeLabel, fileName, landmarks, point,
    references, referenceName: refName, referencePicked: previous?.fileName === fileName && previous.referencePicked,
    bounds: comparisonBounds(scene, point, references.find((item) => item.name === refName)?.pose),
    view: previous?.fileName === fileName ? previous.view : defaultMapView(),
    frame, imageView: previous?.fileName === fileName ? previous.imageView : { zoom: 1, x: 0, y: 0 } };
  syncMapControls();
  drawImage();
  drawMap();
  $("wireframe-panel").focus({ preventScroll: true });
  $("wireframe-panel").scrollIntoView({ block: "start" });
}

export function clearVideoCameraMap() {
  if (!state.videoMap) return;
  state.videoMap = null;
  syncMapControls();
  drawImage();
  drawMap();
}

// Camera coordinates: right, down, forward. World coordinates: east, north, up.
const comparisonColors = { reference: "#65aaff", current: "#39e6a0" };
const sameOrigin = (a, b) => Boolean(a && b &&
  Math.abs(a.lat - b.lat) < 1e-8 && Math.abs(a.lon - b.lon) < 1e-8);
const dot3 = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const deg = (x) => x * 180 / Math.PI;
const wrapAngle = (x) => ((x + 180) % 360 + 360) % 360 - 180;
const finiteVector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);

function cameraGeometry(pose, scene) {
  if (!sameOrigin(pose?.world_origin, scene?.origin)) return null;
  const R = pose.rotation_world_to_camera, t = pose.translation_world_to_camera_m;
  const f = pose.focal_length_px, principal = pose.principal_point_px;
  const size = pose.image_size_px ?? principal?.map((v) => v * 2);
  if (!Array.isArray(R) || R.length !== 3 || !R.every((v) => finiteVector(v, 3)) ||
      !finiteVector(t, 3) || !finiteVector(principal, 2) || !finiteVector(size, 2) ||
      !Number.isFinite(f) || f <= 0 || size.some((v) => v <= 0)) return null;
  // R is world-to-camera. R transpose maps camera rays to world directions.
  const toWorld = (v) => [0, 1, 2].map((i) => R.reduce((s, row, j) => s + row[i] * v[j], 0));
  const center = toWorld(t).map((v) => -v);
  const forward = R[2];
  const heading = (deg(Math.atan2(forward[0], forward[1])) + 360) % 360;
  const pitch = deg(Math.atan2(forward[2], Math.hypot(forward[0], forward[1])));
  const a = heading * Math.PI / 180;
  const levelRight = [Math.cos(a), -Math.sin(a), 0];
  const roll = deg(Math.atan2(dot3(R[1], levelRight), dot3(R[0], levelRight)));
  const [w, h] = size, [cx, cy] = principal;
  const offset = (x, y) => undistortOffset(x - cx, y - cy, w, h, pose.radial_k1);
  const hfov = deg(Math.atan2(offset(w, cy)[0], f) - Math.atan2(offset(0, cy)[0], f));
  const vfov = deg(Math.atan2(offset(cx, h)[1], f) - Math.atan2(offset(cx, 0)[1], f));
  const rays = [[0,0], [w,0], [w,h], [0,h]].map(([x,y]) => {
    const [dx, dy] = offset(x, y);
    return toWorld([dx / f, dy / f, 1]);
  });
  return { center, forward, rays, heading, pitch, roll, hfov, vfov, f };
}

function comparisonBounds(scene, point, referencePose = state.referencePose) {
  const ref = cameraGeometry(referencePose, scene);
  return sceneBounds(scene.buildings, ref ? [point, ref.center] : [point]);
}

function comparisonFor(scene) {
  const video = state.videoMap;
  const pose = video ? video.pose : state.frame?.cameraEstimate;
  const selected = video?.references.find(({name}) => name === video.referenceName);
  return { reference: cameraGeometry(selected?.pose ?? state.referencePose, scene), selected,
    current: cameraGeometry(pose, scene), pose, video };
}

function drawCameraFrustum(context, project, camera, bounds, color, label, reference) {
  const depth = bounds.span * 0.24;
  const pointAt = (ray) => camera.center.map((v, i) => v + ray[i] * depth);
  const center = project(camera.center);
  const corners = camera.rays.map((r) => project(pointAt(r)));
  const tip = project(pointAt(camera.forward));
  context.save();
  context.lineWidth = 1.5;
  if ($("compare-frustum").checked) {
    // A translucent image-plane pyramid. Draw its far face and four rays.
    // Its depth is arbitrary and identical for both cameras.
    for (let i = 0; i < 4; i++) {
      path(context, [center, corners[i], corners[(i+1)%4]], { fill: color + "12" });
    }
    path(context, corners, { stroke: color, fill: color + "14" });
    context.setLineDash(reference ? [5, 4] : []);
    for (const corner of corners) path(context, [center, corner], { stroke: color, close: false });
  }
  context.setLineDash([3, 5]);
  path(context, [center, project([camera.center[0], camera.center[1], 0])], { stroke: color, close: false });
  context.setLineDash(reference ? [7, 4] : []);
  context.lineWidth = 3;
  path(context, [center, tip], { stroke: color, close: false });
  context.setLineDash([]);
  const angle = Math.atan2(tip.y-center.y, tip.x-center.x);
  if (Math.hypot(tip.x-center.x,tip.y-center.y) > 2) {
    const side = (d) => ({x:tip.x-10*Math.cos(angle+d), y:tip.y-10*Math.sin(angle+d)});
    path(context, [side(-.5),tip,side(.5)], {stroke:color,close:false});
  }
  // A blue ring remains visible when the two camera centers coincide.
  context.beginPath();
  context.arc(center.x, center.y, reference ? 8 : 4.5, 0, 2*Math.PI);
  if (reference) { context.strokeStyle=color; context.lineWidth=3; context.stroke(); }
  else { context.fillStyle=color; context.fill(); }
  context.font = "bold 12px system-ui";
  context.textAlign = center.x > mapCanvas.getBoundingClientRect().width - 150 ? "right" : "left";
  const x = center.x + (context.textAlign === "right" ? -12 : 12);
  const y = center.y + (reference ? -13 : 20);
  context.lineWidth = 4; context.strokeStyle = colors.background;
  const text = `${label} · ${camera.heading.toFixed(1)}°`;
  context.strokeText(text,x,y); context.fillStyle=color; context.fillText(text,x,y);
  context.restore();
}

function drawComparison(context, project, scene, bounds) {
  const {reference, selected, current} = comparisonFor(scene);
  if (reference && $("compare-reference").checked)
    drawCameraFrustum(context, project, reference, bounds, comparisonColors.reference, selected?.name ?? "Reference", true);
  if (current && $("compare-new").checked)
    drawCameraFrustum(context, project, current, bounds, comparisonColors.current, "New", false);
}

function renderComparison(scene) {
  const panel = $("camera-comparison");
  const body = $("comparison-rows");
  const {reference: a, selected, current: b, pose, video} = comparisonFor(scene);
  panel.hidden = !(a || b || pose || video);
  if (panel.hidden) return;
  $("compare-reference").disabled = !a;
  $("compare-new").disabled = !b;
  const notes = [];
  if (!a) notes.push(state.referenceError || "Reference pose unavailable or map origin differs from Chicago.");
  else if (selected) notes.push(`Reference camera: ${selected.name}${selected.approximate ? " (approximate orientation)" : ""}.`);
  else notes.push("Reference camera: saved Chicago calibration.");
  if (video?.method === "reference_center") notes.push("The estimate uses the saved Chicago camera position.");
  else if (b) notes.push("New position is a fitted estimate, not surveyed ground truth.");
  else if (pose || video) notes.push("New pose unavailable or uses a different map origin; comparison is restricted.");
  else notes.push("Open a new image and estimate its camera, or use Show on 3D map after video calibration.");
  $("comparison-note").textContent = notes.join(" ");
  const fixed = (x, unit) => x == null ? "—" : `${x.toFixed(2)}${unit}`;
  const signed = (x, unit) => x == null ? "—" : `${x > 0 ? "+" : ""}${x.toFixed(2)}${unit}`;
  const rows = [];
  for (const [title,key,wrap,unit] of [
    ["Heading","heading",true,"°"], ["Pitch","pitch",false,"°"], ["Roll","roll",true,"°"],
    ["Horizontal FOV","hfov",false,"°"], ["Vertical FOV","vfov",false,"°"], ["Focal length","f",false," px"]]) {
    const av = a?.[key], bv = b?.[key];
    // Focal length in pixels depends on image resolution; FOV is the zoom comparison.
    const diff = (a && b && key !== "f") ? (wrap ? wrapAngle(bv-av) : bv-av) : null;
    rows.push([title,fixed(av,unit),fixed(bv,unit),signed(diff,unit)]);
  }
  ["East","North","Up (mapped ground)"].forEach((title,i) => rows.push([title,
    fixed(a?.center[i]," m"),fixed(b?.center[i]," m"),signed(a&&b?b.center[i]-a.center[i]:null," m")]));
  if (a && b) rows.push(["Position separation","—","—",fixed(Math.hypot(...b.center.map((v,i)=>v-a.center[i]))," m")]);
  body.replaceChildren(...rows.map((values) => {
    const tr = document.createElement("tr");
    values.forEach((value,i) => { const cell=document.createElement(i===0?"th":"td");
      if(i===0) cell.scope="row"; cell.textContent=value; tr.append(cell); });
    return tr;
  }));
}

function drawVideoCamera(context, project, video, width) {
  for (const [index, world] of video.landmarks.entries()) {
    const point = mapCoordinates(world, video.scene);
    if (!point) continue;
    const { x, y } = project(point);
    marker(context, x, y, colors.map, String(index + 1));
  }
  drawComparison(context, project, video.scene, video.bounds);
}

function drawMap() {
  const { context, width, height } = surface(mapCanvas);
  context.fillStyle = colors.background;
  context.fillRect(0, 0, width, height);
  visibleCorners = [];
  const video = state.videoMap;
  const scene = video?.scene ?? state.scene;
  if (!scene) { $("camera-comparison").hidden = true; return; }
  renderComparison(scene);
  const bounds = video?.bounds ?? state.bounds;
  const project = projection(activeMapView(), bounds, width, height);
  drawGrid(context, project, bounds);
  const shapes = drawGeometry(context, project, scene.buildings);
  if (video) {
    drawVideoCamera(context, project, video, width);
    return;
  }
  const mode = $("pick-mode").value;
  for (const shape of shapes) {
    for (const kind of mode === "both" ? ["ground", "roof"] : [mode]) {
      const vertices = kind === "roof" ? shape.roof : shape.base;
      vertices.forEach((point, index) => {
        if (point.x < 0 || point.x > width || point.y < 0 || point.y > height) return;
        visibleCorners.push({ ...point, building: shape.building, index, kind });
        context.fillStyle = kind === "roof" ? "#b6dccd" : "#7a998e";
        context.fillRect(point.x - 1.4, point.y - 1.4, 2.8, 2.8);
      });
    }
  }
  for (const pair of state.frame?.pairs ?? []) {
    const point = mapCoordinates(pair.world);
    if (point) {
      const { x, y } = project(point);
      marker(context, x, y, colors.map, String(pair.id));
    }
  }
  if (state.frame === referenceFrame && !state.videoMap) {
    const pairsById = new Map(referenceFrame.pairs.map(pair => [pair.id, pair.world]));
    context.strokeStyle = "#65c8ff";
    context.lineWidth = 2;
    for (const edge of referenceFrame.edges) {
      const endpoints = edge.landmark_ids.map(id => pairsById.get(id));
      if (endpoints.some(point => !point)) continue;
      const world = endpoints.map(point => mapCoordinates(point));
      if (world.some(point => !point)) continue;
      const [a,b] = world.map(project);
      context.beginPath();
      context.moveTo(a.x,a.y);
      context.lineTo(b.x,b.y);
      context.stroke();
    }
  }
  drawComparison(context, project, scene, bounds);
  if (state.hover) {
    const { x, y } = state.hover;
    context.beginPath();
    context.arc(x, y, 7, 0, 2 * Math.PI);
    context.strokeStyle = colors.map;
    context.lineWidth = 2;
    context.stroke();
  }
  const selected = state.world && mapCoordinates(state.world);
  if (selected) {
    const { x, y } = project(selected);
    marker(context, x, y, colors.map);
  }
}

function activeImageView() {
  return state.videoMap?.imageView ?? state.image;
}

function imageTransform(width, height, frame) {
  const view = activeImageView();
  const scale = Math.min(width / frame.width, height / frame.height) * view.zoom;
  return { scale, left: (width - frame.width * scale) / 2 + view.x,
    top: (height - frame.height * scale) / 2 + view.y };
}

function drawImage() {
  const { context, width, height } = surface(imageCanvas);
  context.fillStyle = "#19201f";
  context.fillRect(0, 0, width, height);
  const frame = state.videoMap ? state.videoMap.frame : state.frame;
  if (!frame) return;
  const { image, width: imageWidth, height: imageHeight, pairs } = frame;
  const { scale, left, top } = imageTransform(width, height, frame);
  context.drawImage(image, left, top, imageWidth * scale, imageHeight * scale);
  if (frame === referenceFrame) {
    const traces = frame.edges.map(edge => edge.image_samples_px);
    if (edgeDraft) traces.push(edgeDraft.samples);
    for (const samples of traces) {
      context.strokeStyle = "#65c8ff";
      context.fillStyle = "#65c8ff";
      context.lineWidth = 2;
      context.beginPath();
      for (const [x, y] of samples) context.lineTo(left + x*scale, top + y*scale);
      context.stroke();
      for (const [x, y] of samples) context.fillRect(left+x*scale-2,top+y*scale-2,4,4);
    }
  }
  for (const pair of pairs) {
    marker(context, left + pair.image.x * scale, top + pair.image.y * scale, colors.image, String(pair.id));
  }
  if (!state.videoMap && state.pixel) marker(context, left + state.pixel.x * scale, top + state.pixel.y * scale, colors.image);
}

function notice(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function frameCounts() {
  return state.frames.reduce((sum, frame) => sum + frame.pairs.length, 0);
}

function renderPairs() {
  const pairs = state.frame?.pairs ?? [];
  const rows = $("pair-rows");
  rows.replaceChildren();
  for (const pair of pairs) {
    const row = rows.insertRow();
    const world = pair.world;
    const altitude = world.altitude_m === null
      ? `${world.height_above_ground_m.toFixed(2)} above ground`
      : `${world.altitude_m.toFixed(2)} · ${world.altitude_datum.replaceAll("_", " ")}`;
    const role = pair.validation_only ? " · validation only" : pair.automatic_match ? " · auto" : "";
    const landmark = world.label + role;
    for (const value of [pair.id, `${pair.image.x.toFixed(2)}, ${pair.image.y.toFixed(2)}`,
      landmark, `${world.lat.toFixed(7)}, ${world.lon.toFixed(7)}`, altitude]) {
      row.insertCell().textContent = value;
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove pair ${pair.id}`);
    remove.addEventListener("click", () => {
      state.frame.pairs = pairs.filter((saved) => saved.id !== pair.id);
      if (state.frame === referenceFrame) {
        referenceFrame.edges = referenceFrame.edges.filter(edge => !edge.landmark_ids.includes(pair.id));
        edgeDraft = null;
        updateReferenceTools();
      }
      resetCameraEstimate(state.frame);
      refresh();
      notice(`Removed pair ${pair.id}.`);
    });
    const actions = row.insertCell();
    if (canEstimateMapCamera(state.frame)) {
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = Boolean(pair.validation_only);
      check.setAttribute("aria-label", `Use pair ${pair.id} for validation only`);
      check.addEventListener("change", () => {
        pair.validation_only = check.checked;
        resetCameraEstimate(state.frame);
        refresh();
        rows.querySelector(`input[aria-label="Use pair ${pair.id} for validation only"]`)?.focus();
      });
      const label = document.createElement("label");
      label.append(check, " Check only ");
      actions.append(label);
    }
    actions.append(remove);
  }
  $("pair-count").textContent = `${pairs.length} ${pairs.length === 1 ? "pair" : "pairs"} in frame`;
  $("table-wrapper").hidden = pairs.length === 0;
  $("empty-pairs").hidden = pairs.length > 0;
  $("export").disabled = frameCounts() === 0;
}

function refresh() {
  $("add-pair").disabled = !(state.frame && state.pixel && state.world);
  $("find-points").disabled = state.frame?.kind !== "user" || state.frame.matching || state.frame.estimating;
  $("pixel-selection").textContent = state.pixel
    ? `x ${state.pixel.x.toFixed(2)}, y ${state.pixel.y.toFixed(2)} px`
    : "Click a point in the image.";
  const point = state.world;
  const altitude = point && (point.altitude_m === null
    ? `${point.height_above_ground_m.toFixed(2)} m above ground`
    : `${point.altitude_m.toFixed(2)} m altitude`);
  $("world-selection").textContent = point
    ? `${point.label} · ${point.lat.toFixed(7)}, ${point.lon.toFixed(7)} · ${altitude} · ${point.height_source}`
    : "Click a building corner.";
  renderPairs();
  renderCameraEstimate();
  drawImage();
  drawMap();
}

function resetCameraEstimate(frame) {
  if (!frame) return;
  frame.cameraEstimate = null;
  frame.cameraError = null;
  frame.cameraRevision = (frame.cameraRevision || 0) + 1;
}

function canEstimateCamera(frame) {
  return frame?.kind === "user" && frame.pairs.filter((pair) => !pair.validation_only).length >= 4;
}

function canEstimateMapCamera(frame) {
  return frame?.kind === "user" && frame !== referenceFrame;
}

function renderCameraEstimate() {
  const frame = state.frame;
  const eligible = canEstimateCamera(frame);
  $("estimate-camera").disabled = !eligible || frame.estimating || frame.matching;
  $("estimate-map-camera").disabled = !canEstimateMapCamera(frame) || frame.estimating || frame.matching;
  const estimate = frame?.cameraEstimate;
  $("camera-result").hidden = !estimate;
  if (!estimate) {
    $("camera-status").textContent = frame?.estimating ? "Estimating the camera from the landmark pairs…"
      : frame?.cameraError || (eligible ? "Use the current landmark pairs to estimate the camera."
        : "Open a photo and match at least four distinct landmarks.");
    return;
  }
  const camera = estimate.camera;
  const coverage = estimate.building_count === 1 ? " One mapped building limits the estimate." : "";
  const checkRms = estimate.holdout_rms_px;
  const checks = checkRms == null ? "" : ` Check error ${checkRms.toFixed(1)} px RMS.`;
  $("camera-status").textContent = estimate.status
    ? `${estimate.message} Fit error ${estimate.rms_px.toFixed(1)} px RMS.${checks}`
    : `Approximate location from ${estimate.landmark_count} pairs. Fit error ${estimate.rms_px.toFixed(1)} px RMS.${coverage}`;
  $("camera-lat").textContent = camera.lat.toFixed(estimate.status ? 7 : 5);
  $("camera-lon").textContent = camera.lon.toFixed(estimate.status ? 7 : 5);
  $("camera-height").textContent = `${camera.height_above_reference_m.toFixed(1)} m`;
  $("camera-direction").textContent = `${camera.heading_deg.toFixed(1)}° / ${camera.pitch_deg.toFixed(1)}°`;
  $("camera-fov").textContent = `${camera.horizontal_fov_deg.toFixed(1)}°`;
  $("camera-altitude-row").hidden = camera.altitude_m === null;
  $("camera-altitude").textContent = camera.altitude_m === null ? ""
    : `${camera.altitude_m.toFixed(1)} m (${camera.altitude_datum.replaceAll("_", " ")})`;
}

function selectFrame(frame) {
  clearVideoCameraMap();
  state.frame = frame;
  $("reference-heading").closest(".reference-tools").hidden = frame !== referenceFrame;
  state.pixel = state.world = null;
  state.image = { zoom: 1, x: 0, y: 0 };
  $("frame-select").value = frame.id;
  $("image-info").textContent = `${frame.kind === "practice" ? "Practice projection · " : ""}${frame.width} × ${frame.height} px`;
  showMatchingMap(frame);
  refresh();
}

function showMatchingMap(frame) {
  const scene = frame.matchedScene;
  if (!scene || state.scene?.source === scene.source) return;
  $("lat").value = scene.origin.lat;
  $("lon").value = scene.origin.lon;
  $("radius").value = scene.origin.radius_m;
  setScene(scene);
}

function addFrame(name, image, kind) {
  const frame = {
    id: String(state.frames.length + 1), name, image, kind, pairs: [], nextPair: 1,
    width: image.naturalWidth || image.width, height: image.naturalHeight || image.height,
  };
  state.frames.push(frame);
  $("frame-select").append(new Option(name, frame.id));
  return frame;
}

function loadPractice(scene) {
  const image = document.createElement("canvas");
  image.width = 1200;
  image.height = 770;
  const context = image.getContext("2d");
  const shade = context.createLinearGradient(0, 0, 0, image.height);
  shade.addColorStop(0, "#465b54");
  shade.addColorStop(1, "#273b33");
  context.fillStyle = shade;
  context.fillRect(0, 0, image.width, image.height);
  const project = projection({ ...state.camera, zoom: 1.2 }, state.bounds, image.width, image.height);
  drawGeometry(context, project, scene.buildings, true);
  selectFrame(addFrame("UIUC practice frame", image, "practice"));
}

function setScene(scene) {
  clearVideoCameraMap();
  state.scene = scene;
  state.bounds = sceneBounds(scene.buildings);
  state.world = state.hover = null;
  state.ground = { altitude: null, datum: "unspecified" };
  $("ground-alt").value = "";
  $("ground-datum").value = "unspecified";
  $("map-source").textContent = `${scene.source} · ${scene.buildings.length} buildings`;
  resetMap();
}

function resetMap() {
  Object.assign(activeMapView(), defaultMapView());
  syncMapControls();
  refresh();
}

async function fetchScene(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? "Map lookup failed.");
  return body;
}

const locationInput = () => ({ lat: $("lat").value, lon: $("lon").value, radius: $("radius").value });
let mapLoading = false;

async function changeMap(url, options) {
  if (mapLoading) return;
  mapLoading = true;
  $("load-map").disabled = $("map-file").disabled = true;
  notice("Loading building outlines…");
  try {
    setScene(await fetchScene(url, options));
    notice("Map ready. Choose a roof or ground corner.");
  } catch (error) {
    notice(error.message, true);
  } finally {
    mapLoading = false;
    $("load-map").disabled = $("map-file").disabled = false;
  }
}

$("map-form").addEventListener("submit", (event) => {
  event.preventDefault();
  changeMap(`/api/buildings?${new URLSearchParams(locationInput())}`);
});

$("map-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  const input = $("map-form");
  if (!input.reportValidity()) return;
  try {
    if (file.size > 8_000_000) throw new Error("Choose a map JSON file smaller than 8 MB.");
    const map = JSON.parse(await file.text());
    await changeMap("/api/import", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...locationInput(), map }) });
  } catch (error) {
    notice(error.message, true);
  }
});

async function loadImage(file) {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return addFrame(file.name, image, "user");
  } finally {
    URL.revokeObjectURL(url);
  }
}

function matchingImage(frame) {
  const image = document.createElement("canvas");
  const scale = Math.min(1, 1920 / Math.max(frame.width, frame.height));
  image.width = Math.max(1, Math.round(frame.width * scale));
  image.height = Math.max(1, Math.round(frame.height * scale));
  image.getContext("2d").drawImage(frame.image, 0, 0, image.width, image.height);
  return new Promise((resolve) => image.toBlob(resolve, "image/jpeg", 0.93));
}

function worldKey(point) {
  return [point.osm_way_id, point.corner_type, point.corner_index].join("/");
}

async function estimateCamera(frame, useMappedCorners = false) {
  const eligible = useMappedCorners ? canEstimateMapCamera(frame) : canEstimateCamera(frame);
  if (!eligible || frame.estimating || frame.matching) return;
  const revision = frame.cameraRevision;
  frame.estimating = true;
  frame.cameraError = null;
  if (state.frame === frame) refresh();
  const ground = state.frame === frame && state.ground.altitude !== null && state.ground.datum !== "unspecified"
    ? { ground_altitude_m: state.ground.altitude, vertical_datum: state.ground.datum }
    : {};
  try {
    const headers = { "Content-Type": "application/json" };
    if (useMappedCorners) headers["X-Radial-K1"] = $("video-radial-k1").value || "0";
    const fit = await fetchScene(useMappedCorners ? "/api/studio-map-pose" : "/api/camera-fit", {
      method: "POST",
      headers,
      body: JSON.stringify({
        frame: { width_px: frame.width, height_px: frame.height, pairs: frame.pairs },
        ...ground,
      }),
    });
    if (frame.cameraRevision === revision) {
      frame.cameraEstimate = fit.camera ? fit : null;
      frame.cameraError = fit.camera ? null : fit.message;
    }
  } catch (error) {
    if (frame.cameraRevision === revision) frame.cameraError = error.message;
  } finally {
    frame.estimating = false;
    if (state.frame === frame) refresh();
  }
}

async function findMatches(frame) {
  if (frame?.kind !== "user" || frame.matching || frame.estimating) return;
  frame.matching = true;
  let added = 0;
  if (state.frame === frame) {
    notice("Looking for the same buildings in the Chicago reference…");
    refresh();
  }
  try {
    const blob = await matchingImage(frame);
    if (!blob) throw new Error("Could not read this image for automatic matching.");
    const result = await fetchScene("/api/auto-match", {
      method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob,
    });
    const landmarks = new Set(frame.pairs.map(({ world }) => worldKey(world)));
    for (const pair of result.pairs) {
      const key = worldKey(pair.world);
      if (landmarks.has(key)) continue;
      landmarks.add(key);
      frame.pairs.push({
        ...pair,
        id: frame.nextPair++,
        image: {
          x: pair.image.x * frame.width / result.width_px,
          y: pair.image.y * frame.height / result.height_px,
        },
      });
      added++;
    }
    if (added) resetCameraEstimate(frame);
    frame.matchedScene = result.scene;
    if (state.frame === frame) {
      showMatchingMap(frame);
      notice(added
        ? `Found ${added} automatic Chicago matches. Review the numbered points before exporting.`
        : "The detected landmarks are already paired in this frame.");
    }
  } catch (error) {
    if (state.frame === frame) notice(`${error.message} Manual pairing is available.`, true);
  } finally {
    frame.matching = false;
    frame.matchAttempted = true;
    if (state.frame === frame) refresh();
  }
  if (added) await estimateCamera(frame);
}

$("image-files").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  let first = null;
  const failed = [];
  for (const file of files) {
    try {
      const frame = await loadImage(file);
      first ??= frame;
    } catch {
      failed.push(file.name);
    }
  }
  if (first) selectFrame(first);
  if (failed.length) notice(`Could not open ${failed.join(", ")}. Try PNG, JPEG, or WebP.`, true);
  if (first) await findMatches(first);
});

$("frame-select").addEventListener("change", () => {
  const frame = state.frames.find(({ id }) => id === $("frame-select").value);
  if (!frame) return;
  selectFrame(frame);
  if (!frame.matchAttempted) findMatches(frame);
});

$("find-points").addEventListener("click", () => findMatches(state.frame));
$("estimate-camera").addEventListener("click", () => estimateCamera(state.frame));
$("estimate-map-camera").addEventListener("click", () => estimateCamera(state.frame, true));

function nearestCorner(x, y) {
  let nearest = null;
  let distance = 12;
  for (const corner of visibleCorners) {
    const next = Math.hypot(x - corner.x, y - corner.y);
    if (next < distance || (next === distance && nearest && corner.depth < nearest.depth)) {
      nearest = corner;
      distance = next;
    }
  }
  return nearest;
}

function eventPoint(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

function bindCanvas(canvas, { click, drag, hover, zoom }) {
  let start = null;
  canvas.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    const point = eventPoint(canvas, event);
    start = { initial: point, prior: point, dragged: false, id: event.pointerId };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    const point = eventPoint(canvas, event);
    if (!start) {
      hover?.(point);
      return;
    }
    if (start.id !== event.pointerId) return;
    if (!start.dragged && Math.hypot(point.x - start.initial.x, point.y - start.initial.y) < 4) return;
    start.dragged = true;
    canvas.classList.add("dragging");
    drag(point.x - start.prior.x, point.y - start.prior.y, event.shiftKey);
    start.prior = point;
  });
  canvas.addEventListener("pointerup", (event) => {
    if (!start || start.id !== event.pointerId) return;
    if (!start.dragged) click(eventPoint(canvas, event));
    start = null;
    canvas.classList.remove("dragging");
  });
  canvas.addEventListener("pointercancel", () => {
    start = null;
    canvas.classList.remove("dragging");
  });
  canvas.addEventListener("pointerleave", () => hover?.(null));
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.12 : 1 / 1.12);
  }, { passive: false });
}

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
function zoomImage(factor) {
  const view = activeImageView();
  view.zoom = clamp(view.zoom * factor, 0.5, 10);
  drawImage();
}

bindCanvas(imageCanvas, {
  click: ({ x, y }) => {
    const frame = state.frame;
    if (!frame || state.videoMap) return;
    const { width, height } = imageCanvas.getBoundingClientRect();
    const transform = imageTransform(width, height, frame);
    const u = (x - transform.left) / transform.scale;
    const v = (y - transform.top) / transform.scale;
    if (u >= 0 && u < frame.width && v >= 0 && v < frame.height) {
      if (edgeDraft && frame === referenceFrame) {
        edgeDraft.samples.push([u, v]);
        updateReferenceTools();
        drawImage();
        return;
      }
      state.pixel = { x: u, y: v };
      refresh();
    }
  },
  drag: (dx, dy) => {
    const view = activeImageView();
    view.x += dx;
    view.y += dy;
    drawImage();
  },
  zoom: zoomImage,
});

bindCanvas(mapCanvas, {
  click: ({ x, y }) => {
    if (state.videoMap) return;
    const corner = nearestCorner(x, y);
    if (!corner) {
      notice("Click near a visible building corner or zoom in to choose one.");
      return;
    }
    state.world = worldCorner(corner.building, corner.index, corner.kind);
    refresh();
  },
  hover: (point) => {
    if (state.videoMap) return;
    const corner = point && nearestCorner(point.x, point.y);
    state.hover = corner;
    $("map-info").textContent = corner ? `${corner.building.name} · ${corner.kind} corner ${corner.index + 1}`
      : mapInstructions;
    drawMap();
  },
  drag: (dx, dy, shift) => {
    state.hover = null;
    const view = activeMapView();
    if (shift || view.top) {
      view.x += dx;
      view.y += dy;
    } else {
      view.yaw += dx * 0.009;
      view.tilt = clamp(view.tilt + dy * 0.009, 0.10, Math.PI / 2);
    }
    drawMap();
  },
  zoom: (factor) => {
    state.hover = null;
    const view = activeMapView();
    view.zoom = clamp(view.zoom * factor, 0.25, 14);
    drawMap();
  },
});

$("reset-map").addEventListener("click", resetMap);
$("return-image-map").addEventListener("click", clearVideoCameraMap);
$("pick-mode").addEventListener("change", () => {
  state.hover = null;
  drawMap();
});
$("top-view").addEventListener("click", () => {
  const view = activeMapView();
  if (view.top) {
    resetMap();
  } else {
    Object.assign(view, { yaw: 0, tilt: Math.PI / 2, zoom: 1, x: 0, y: 0, top: true });
    state.hover = null;
    syncMapControls();
    drawMap();
  }
});
$("image-in").addEventListener("click", () => zoomImage(1.25));
$("image-out").addEventListener("click", () => zoomImage(0.8));
$("image-fit").addEventListener("click", () => {
  Object.assign(activeImageView(), { zoom: 1, x: 0, y: 0 });
  drawImage();
});

$("manual-form").addEventListener("submit", (event) => {
  event.preventDefault();
  state.world = {
    label: $("manual-label").value.trim() || "Manual landmark",
    lat: Number($("manual-lat").value),
    lon: Number($("manual-lon").value),
    altitude_m: Number($("manual-alt").value),
    altitude_datum: $("manual-datum").value,
    height_above_ground_m: null,
    height_source: "User-provided altitude",
    source: "Manual",
  };
  refresh();
});

$("elevation-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const value = $("ground-alt").value;
  state.ground = { altitude: value === "" ? null : Number(value), datum: $("ground-datum").value };
  resetCameraEstimate(state.frame);
  if (state.world?.source === "OpenStreetMap") {
    const building = state.scene.buildings.find(({ id }) => id === state.world.osm_way_id);
    state.world = worldCorner(building, state.world.corner_index, state.world.corner_type);
  }
  refresh();
  notice("Elevation reference applied to new map points.");
});

$("add-pair").addEventListener("click", () => {
  if (!(state.frame && state.pixel && state.world)) return;
  const id = state.frame.nextPair++;
  state.frame.pairs.push({ id, image: state.pixel, world: state.world });
  if (state.frame === referenceFrame) updateReferenceTools();
  resetCameraEstimate(state.frame);
  state.pixel = state.world = null;
  refresh();
  notice(`Added pair ${id} to ${state.frame.name}.`);
});

$("export").addEventListener("click", () => {
  const frames = state.frames.filter((frame) => frame.pairs.length)
    .map(({ id, name, width, height, kind, pairs, edges, cameraEstimate }) => ({
      id, filename: name, width_px: width, height_px: height, kind, pairs, ...(edges ? {edges} : {}),
      ...(cameraEstimate ? { camera_estimate: cameraEstimate } : {}),
    }));
  if (!frames.length) return;
  const project = {
    schema_version: 1,
    pixel_origin: "top-left",
    horizontal_datum: "WGS84",
    frames,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(project, null, 2) + "\n"], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "correspondences.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  notice(`Exported ${frameCounts()} point pairs across ${frames.length} image frames.`);
});

for (const id of ["compare-reference", "compare-new", "compare-frustum"]) {
  $(id).addEventListener("change", drawMap);
}

$("compare-reference-choice").addEventListener("change", (event) => {
  const video = state.videoMap;
  if (!video) return;
  video.referenceName = event.target.value;
  video.referencePicked = true;
  const selected = video.references.find(({name}) => name === video.referenceName);
  video.bounds = comparisonBounds(video.scene, video.point, selected?.pose);
  drawMap();
});

async function loadReferencePose() {
  try {
    state.referencePose = await fetchScene("/api/reference-camera");
    if (state.videoMap) {
      const video = state.videoMap;
      const selected = video.references.find(({name}) => name === video.referenceName);
      video.bounds = comparisonBounds(video.scene, video.point, selected?.pose);
    }
  } catch (error) {
    state.referenceError = error.message;
  }
  drawMap();
}

const resize = new ResizeObserver(() => {
  state.hover = null;
  drawImage();
  drawMap();
});
resize.observe(imageCanvas);
resize.observe(mapCanvas);



function updateReferenceTools() {
  if (!referenceFrame) return;
  const pairs = referenceFrame.pairs.filter(pair => !pair.validation_only);
  for (const id of ["edge-first","edge-last"]) {
    const select = $(id);
    const value = select.value;
    select.replaceChildren(new Option("Select a point", ""), ...pairs.map(pair =>
      new Option(`${pair.id} · ${pair.world.label}`,pair.id)));
    if (pairs.some(pair => String(pair.id) === value)) select.value = value;
    select.disabled = Boolean(edgeDraft);
  }
  $("start-edge").disabled = Boolean(edgeDraft);
  $("cancel-edge").disabled = !edgeDraft;
  $("save-edge").disabled = !edgeDraft || edgeDraft.samples.length < 2;
  $("edge-list").replaceChildren(...referenceFrame.edges.map((edge,index) => {
    const li = document.createElement("li");
    li.textContent = `${edge.label} · ${edge.image_samples_px.length} samples`;
    const remove = document.createElement("button");
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      referenceFrame.edges.splice(index,1);
      updateReferenceTools();
      refresh();
    });
    li.append(remove);
    return li;
  }));
  $("edge-status").textContent = edgeDraft ?
    `Tracing ${edgeDraft.first} → ${edgeDraft.last}: ${edgeDraft.samples.length} samples. Click along the visible edge.` :
    `${referenceFrame.pairs.length} mapped points · ${referenceFrame.edges.length} roof or facade edges`;
}

$("start-edge").addEventListener("click", () => {
  const first = Number($("edge-first").value), last = Number($("edge-last").value);
  if (!first || !last || first === last) {
    $("edge-status").textContent = "Choose two different mapped points on the same physical edge.";
    return;
  }
  if (state.frame !== referenceFrame) selectFrame(referenceFrame);
  edgeDraft = {first,last,samples:[]};
  updateReferenceTools();
});
$("cancel-edge").addEventListener("click", () => {
  edgeDraft = null;
  updateReferenceTools();
  drawImage();
});
$("save-edge").addEventListener("click", () => {
  if (!edgeDraft || edgeDraft.samples.length < 2) return;
  const {first,last,samples} = edgeDraft;
  referenceFrame.edges.push({label:`Edge ${first}–${last}`,landmark_ids:[first,last],image_samples_px:samples});
  edgeDraft = null;
  updateReferenceTools();
  refresh();
});
$("save-reference").addEventListener("click", async () => {
  if (!referenceFrame) return;
  if (edgeDraft) {
    $("reference-status").textContent = "Add or cancel the current edge before fitting.";
    return;
  }
  const button = $("save-reference");
  button.disabled = true;
  $("reference-status").textContent = "Checking point, edge, and radial fits on withheld landmarks…";
  try {
    const frame = {width_px:referenceFrame.width, height_px:referenceFrame.height,
                   pairs:referenceFrame.pairs, edges:referenceFrame.edges};
    const result = await fetchScene("/api/studio-fit", {method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(frame)});
    state.referencePose = result.model;
    const score = value => value == null ? "—" : `${value.toFixed(2)} px`;
    const radial = result.trial_radial_k1 == null ? "unavailable" :
      `${score(result.scores.points_radial)} (k1 ${result.trial_radial_k1.toFixed(4)})`;
    $("reference-status").textContent = `Saved. Held-out RMS · Original ${score(result.scores.original)} · Points ${score(result.scores.points)} · Points + edges ${score(result.scores.points_edges)} · Points + radial ${radial}. Active model: ${result.active}.`;
    refresh();
  } catch (error) {
    $("reference-status").textContent = error.message;
  } finally { button.disabled = false; }
});

try {
  const data = await fetchScene("/api/studio-reference");
  const image = new Image();
  image.src = "/reference.png";
  await image.decode();
  setScene(data.scene);
  referenceFrame = addFrame("Chicago reference photo", image, "user");
  referenceFrame.pairs = data.frame.pairs;
  referenceFrame.edges = data.frame.edges ?? [];
  referenceFrame.nextPair = Math.max(0, ...referenceFrame.pairs.map(pair => pair.id)) + 1;
  referenceFrame.matchAttempted = true;
  state.referencePose = data.model;
  selectFrame(referenceFrame);
  updateReferenceTools();
  notice("Chicago reference ready. Add matching corners or trace an edge.");
} catch (error) {
  notice(`Could not load the Chicago reference. ${error.message}`, true);
}
