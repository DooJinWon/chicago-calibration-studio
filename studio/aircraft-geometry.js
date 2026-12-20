const A = 6378137;
const F = 1 / 298.257223563;
const E2 = F * (2 - F);
const B = A * (1 - F);
const RAD = Math.PI / 180;

const add = (a, b) => a.map((n, i) => n + b[i]);
const sub = (a, b) => a.map((n, i) => n - b[i]);
const dot = (a, b) => a.reduce((total, n, i) => total + n * b[i], 0);
const scale = (a, factor) => a.map(n => n * factor);
const transposeMultiply = (matrix, vector) =>
  [0, 1, 2].map(i => matrix.reduce((total, row, j) => total + row[i] * vector[j], 0));

export function geodeticToEcef(latDeg, lonDeg, height) {
  const lat = latDeg * RAD, lon = lonDeg * RAD;
  const sin = Math.sin(lat), cos = Math.cos(lat);
  const primeRadius = A / Math.sqrt(1 - E2 * sin ** 2);
  return [(primeRadius + height) * cos * Math.cos(lon),
    (primeRadius + height) * cos * Math.sin(lon),
    (primeRadius * (1 - E2) + height) * sin];
}

function ecefToGeodetic([x, y, z]) {
  const p = Math.hypot(x, y);
  const lng = Math.atan2(y, x);
  if (p < 1e-6) return [Math.sign(z || 1) * 90, lng / RAD, Math.abs(z) - B];
  let lat = Math.atan2(z, p * (1 - E2));
  for (let pass = 0; pass < 7; pass++) {
    const sin = Math.sin(lat);
    const n = A / Math.sqrt(1 - E2 * sin ** 2);
    lat = Math.atan2(z + E2 * n * sin, p);
  }
  const sin = Math.sin(lat);
  const height = p * Math.cos(lat) + z * sin - A * Math.sqrt(1 - E2 * sin ** 2);
  return [lat / RAD, lng / RAD, height];
}

export function localFrame(origin, groundHeight) {
  const lat = origin.lat * RAD, lon = origin.lon * RAD;
  const axes = [
    [-Math.sin(lon), Math.cos(lon), 0],
    [-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat)],
    [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)],
  ];
  const zero = geodeticToEcef(origin.lat, origin.lon, groundHeight);
  const toEcef = enu => add(zero, transposeMultiply(axes, enu));
  return {
    fromGeodetic: (latDeg, lonDeg, height) => {
      const delta = sub(geodeticToEcef(latDeg, lonDeg, height), zero);
      return axes.map(row => dot(row, delta));
    },
    toGeodetic: enu => ecefToGeodetic(toEcef(enu)),
  };
}

export function undistortOffset(dx, dy, width, height, k1) {
  if (!k1) return [dx, dy];
  const distorted = Math.hypot(dx, dy) / (Math.hypot(width, height) / 2);
  let low = 0, high = 1.25;
  for (let pass = 0; pass < 28; pass++) {
    const mid = (low + high) / 2;
    if (mid * (1 + k1 * mid ** 2) < distorted) low = mid;
    else high = mid;
  }
  const factor = 1 + k1 * ((low + high) / 2) ** 2;
  return [dx / factor, dy / factor];
}

export function cameraForPose(pose, frame) {
  const rotation = pose.rotation_world_to_camera;
  const translation = pose.translation_world_to_camera_m;
  const center = scale(transposeMultiply(rotation, translation), -1);
  const focal = pose.focal_length_px;
  const [cx, cy] = pose.principal_point_px;
  const [width, height] = pose.image_size_px;
  const k1 = pose.radial_k1 ?? 0;
  const radius = Math.hypot(width, height) / 2;
  function project(point) {
    const camera = add(rotation.map(axis => dot(axis, point)), translation);
    const [x, y, z] = camera;
    if (z <= .01) return { status: "behind" };
    const dx = focal * x / z, dy = focal * y / z;
    const factor = 1 + k1 * Math.min((dx / radius) ** 2 + (dy / radius) ** 2, 1.25 ** 2);
    const u = dx * factor + cx, v = dy * factor + cy;
    return { u, v, status: u >= 0 && u < width && v >= 0 && v < height ? "inside" : "outside" };
  }
  function ray(u, v) {
    const [dx, dy] = undistortOffset(u - cx, v - cy, width, height, k1);
    const direction = transposeMultiply(rotation, [dx / focal, dy / focal, 1]);
    return scale(direction, 1 / Math.hypot(...direction));
  }
  function heading(u, v) {
    const [e, n, up] = ray(u, v);
    return { bearing: (Math.atan2(e, n) / RAD + 360) % 360,
      elevation: Math.atan2(up, Math.hypot(e, n)) / RAD };
  }
  function intersectHeight(u, v, heightM) {
    const direction = ray(u, v);
    const atRange = range => frame.toGeodetic(add(center, scale(direction, range)));
    const start = atRange(0)[2] - heightM;
    // The classroom aircraft use case looks up from a camera below the target.
    // On an upward ray, height rises monotonically on the local WGS84 surface.
    if (direction[2] <= 0 || start >= 0) return null;
    let lo = 0, hi = 1000;
    while (atRange(hi)[2] < heightM) hi *= 2;
    for (let pass = 0; pass < 36; pass++) {
      const mid = (lo + hi) / 2;
      if (atRange(mid)[2] >= heightM) hi = mid;
      else lo = mid;
    }
    const range = (lo + hi) / 2;
    const [lat, lon] = atRange(range);
    return { lat, lon, range };
  }
  return { center, width, height, project, ray, heading, intersectHeight };
}

function csvRows(text) {
  const rows = [];
  let row = [], field = "", quoted = false, closed = false;
  const endField = () => { row.push(field.trim()); field = ""; closed = false; };
  const endRow = () => {
    endField();
    if (row.some(Boolean)) rows.push(row);
    row = [];
  };
  for (let index = 0; index < text.length; index++) {
    const c = text[index];
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[index + 1] === '"') { field += c; index++; }
      else { quoted = false; closed = true; }
    } else if (c === ",") endField();
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[index + 1] === "\n") index++;
      endRow();
    } else if (c === '"' && !field.trim() && !closed) { quoted = true; field = ""; }
    else if (closed ? c.trim() : c === '"') throw new Error("Invalid CSV quoting.");
    else field += c;
  }
  if (quoted) throw new Error("Unclosed quote in CSV.");
  endRow();
  return rows;
}

export function timestampUTC(value) {
  const raw = value.trim();
  if (/^\d{9,13}(?:\.\d+)?$/.test(raw)) {
    const epoch = Number(raw);
    return epoch >= 1e12 ? epoch : epoch * 1000;
  }
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/i.test(raw)) return NaN;
  return Date.parse(raw);
}

export function parseTrackCsv(source) {
  const [header, ...rows] = csvRows(source.replace(/^\uFEFF/, ""));
  if (!header) throw new Error("The track CSV is empty.");
  const names = header.map(name => name.toLowerCase());
  const column = (...aliases) => aliases.map(name => names.indexOf(name)).find(index => index !== -1) ?? -1;
  const t = column("timestamp_utc", "timestamp", "time_position", "time");
  const id = column("aircraft_id", "icao24", "hex", "callsign");
  const lat = column("lat", "latitude");
  const lon = column("lon", "longitude");
  const meters = column("altitude_wgs84_m", "geo_altitude");
  const feet = column("alt_geom");
  if ([t, id, lat, lon].some(i => i < 0) || (meters < 0 && feet < 0)) {
    throw new Error("CSV needs timestamp_utc, aircraft_id, lat, lon and altitude_wgs84_m. Geometric altitude aliases are geo_altitude (m) and alt_geom (ft).");
  }
  const tracks = new Map();
  let skipped = 0;
  for (const row of rows) {
    const time = timestampUTC(row[t] ?? "");
    const aircraft = row[id]?.slice(0, 32);
    const angle = [row[lat], row[lon]].map(text => text ? Number(text) : NaN);
    const height = row[meters] ? Number(row[meters]) : row[feet] ? Number(row[feet]) * .3048 : NaN;
    if (!aircraft || ![time, ...angle, height].every(Number.isFinite)
        || Math.abs(angle[0]) > 90 || Math.abs(angle[1]) > 180 || Math.abs(height) > 100000) {
      skipped++; continue;
    }
    if (!tracks.has(aircraft)) tracks.set(aircraft, new Map());
    tracks.get(aircraft).set(time, { time, position: [...angle, height] });
  }
  if (!tracks.size) throw new Error("No timestamped geometric positions could be read.");
  return {
    tracks: new Map(Array.from(tracks, ([id, positions]) => [id, Array.from(positions.values()).sort((a, b) => a.time - b.time)])),
    skipped,
  };
}

export function prepareTracks(tracks, frame) {
  return new Map(Array.from(tracks, ([id, rows]) => [id, rows.map(({ time, position }) =>
    ({ time, point: frame.fromGeodetic(...position) }))]));
}

export function trackAt(rows, time, maximumGapMs = 20000) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].time < time) lo = mid + 1;
    else hi = mid;
  }
  if (rows[lo]?.time === time) return rows[lo].point;
  if (lo === 0 || lo === rows.length) return null;
  const a = rows[lo - 1], b = rows[lo];
  if (b.time - a.time > maximumGapMs) return null;
  const fraction = (time - a.time) / (b.time - a.time);
  return a.point.map((value, i) => value + fraction * (b.point[i] - value));
}
