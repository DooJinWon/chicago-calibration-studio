"""Build a local 3D scene from OpenStreetMap building outlines."""

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEMO_ORIGIN = (40.1105, -88.2270)
DEMO_RADIUS = 180
DEMO_FILE = Path(__file__).resolve().parent / "data" / "uiuc_buildings.json"
OSM_MAP_URL = "https://api.openstreetmap.org/api/0.6/map.json"
MAX_RESPONSE_BYTES = 8_000_000


def parse_location(lat, lon, radius):
    lat, lon, radius = float(lat), float(lon), float(radius)
    if not all(map(math.isfinite, (lat, lon, radius))):
        raise ValueError("Use finite numbers for latitude, longitude, and radius.")
    if not -85 <= lat <= 85 or not -180 <= lon <= 180:
        raise ValueError("Use a latitude between −85 and 85 and a longitude between −180 and 180.")
    if not 50 <= radius <= 800:
        raise ValueError("Use a search radius between 50 and 800 metres.")
    return lat, lon, radius


def metres_per_degree(latitude):
    # WGS84 tangent scale at the scene origin, suitable for this local area.
    a = 6_378_137.0
    e2 = 0.00669437999014
    phi = math.radians(latitude)
    base = 1 - e2 * math.sin(phi) ** 2
    north = math.radians(1) * a * (1 - e2) / base ** 1.5
    east = math.radians(1) * a * math.cos(phi) / math.sqrt(base)
    return east, north


def tagged_length(value):
    raw = str(value).strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|ft|feet)?", raw, re.IGNORECASE)
    if match:
        length = float(match[1])
        return length * (0.3048 if match[2] and match[2].lower() in ("ft", "feet") else 1)
    match = re.fullmatch(r"(\d+)'\s*(?:(\d+)\s*(?:\"|in))?", raw)
    if match:
        return (12 * int(match[1]) + int(match[2] or 0)) * 0.0254
    return None


def building_height(tags):
    for name in ("height", "building:height"):
        height = tagged_length(tags.get(name))
        if height is not None and 0 < height <= 500:
            return height, "OSM height tag"
    levels = tagged_length(tags.get("building:levels"))
    if levels is not None and 0 < levels <= 150:
        return 3 * levels, "Estimated from OSM levels"
    return 9, "Default estimate"


def building_ways(data):
    if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
        raise ValueError("Expected OSM JSON with an elements array.")
    nodes = {
        item["id"]: {"lat": item.get("lat"), "lon": item.get("lon")}
        for item in data["elements"]
        if isinstance(item, dict) and item.get("type") == "node" and "id" in item
    }
    for way in data["elements"]:
        if not isinstance(way, dict) or way.get("type") != "way":
            continue
        tags = way.get("tags") or {}
        if not isinstance(tags, dict) or tags.get("building") in (None, "no"):
            continue
        geometry = way.get("geometry") or []
        if not geometry and isinstance(way.get("nodes"), list):
            geometry = [nodes.get(node) for node in way["nodes"]]
        if not isinstance(geometry, list) or len(geometry) < 4 or geometry[0] != geometry[-1]:
            continue
        yield {"type": "way", "id": way.get("id"), "tags": tags, "geometry": geometry}


def build_scene(data, lat, lon, radius, source):
    scale_e, scale_n = metres_per_degree(lat)
    buildings = []
    for way in building_ways(data):
        tags = way["tags"]
        geometry = way["geometry"]
        height, height_source = building_height(tags)
        points = []
        for point in geometry[:-1]:
            if not isinstance(point, dict):
                points = []
                break
            point_lat, point_lon = point.get("lat"), point.get("lon")
            if not isinstance(point_lat, (int, float)) or not isinstance(point_lon, (int, float)):
                points = []
                break
            if not -90 <= point_lat <= 90 or not -180 <= point_lon <= 180:
                points = []
                break
            east = ((point_lon - lon + 180) % 360 - 180) * scale_e
            north = (point_lat - lat) * scale_n
            points.append([east, north, point_lat, point_lon])
        if len(points) < 3:
            continue
        easting, northing, *_ = zip(*points)
        if min(easting) > radius or max(easting) < -radius or min(northing) > radius or max(northing) < -radius:
            continue
        building_id = way["id"] if way["id"] is not None else len(buildings) + 1
        buildings.append({
            "id": str(building_id),
            "name": tags.get("name") or f"Building {building_id}",
            "height_m": height,
            "height_source": height_source,
            "footprint": points,
        })
    if not buildings:
        raise ValueError("No closed building outlines found. Try a nearby centre or a larger radius.")
    buildings.sort(key=lambda building: min(e * e + n * n for e, n, *_ in building["footprint"]))
    return {
        "origin": {"lat": lat, "lon": lon, "radius_m": radius},
        "metres_per_degree": {"east": scale_e, "north": scale_n},
        "source": source,
        "buildings": buildings[:180],
    }


@lru_cache(maxsize=8)
def live_scene(lat, lon, radius):
    scale_e, scale_n = metres_per_degree(lat)
    dx, dy = radius / scale_e, radius / scale_n
    bounds = (max(-180, lon - dx), lat - dy, min(180, lon + dx), lat + dy)
    bbox = ",".join(f"{value:.7f}" for value in bounds)
    if bounds[0] == bounds[2]:
        raise ValueError("Move the map centre away from the 180° meridian.")
    url = f"{OSM_MAP_URL}?{urlencode({'bbox': bbox})}"
    request = Request(url, headers={"User-Agent": "MultiviewGeometry/1.0 (IE 421 education)"})
    with urlopen(request, timeout=22) as response:
        payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("This area returned too much map data. Use a smaller radius.")
    data = json.loads(payload)
    return build_scene(data, lat, lon, radius, "OpenStreetMap")


@lru_cache(maxsize=1)
def demo_scene():
    data = json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    return build_scene(data, *DEMO_ORIGIN, DEMO_RADIUS, "OpenStreetMap · UIUC sample")
