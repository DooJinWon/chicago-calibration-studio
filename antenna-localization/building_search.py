"""Search bundled reference photos and compare local exterior crops."""
import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from global_geometry import normal_name, resolve_reference
from local_vision import MODEL, ask

REFERENCE_DIR = Path(__file__).with_name("references")

# Regions from the example photo sequence, normalized to the image size.
WINDOW_BOXES = {
    "20261218_140928.jpg": (.763814, .438702, .863489, .473558),
    "20261218_140937.jpg": (.421993, .399038, .517876, .515625),
    "20261218_140948.jpg": (.747562, .298077, .879740, .587740),
}


@lru_cache(maxsize=1)
def catalog():
    return json.loads((REFERENCE_DIR / "catalog.json").read_text())


def public_reference(entry, buildings, origin):
    raw = (REFERENCE_DIR / entry["file"]).read_bytes()
    return {**{k: v for k, v in entry.items() if k != "file"},
            "image_url": "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii"),
            "geometry": resolve_reference(entry, buildings, origin)}


@lru_cache(maxsize=1)
def reference_sheet():
    sheet = Image.new("RGB", (1320, 960), "#182331")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.load_default(size=22)
    for index, entry in enumerate(catalog()):
        left, top = (index % 3) * 440, (index // 3) * 480
        with Image.open(REFERENCE_DIR / entry["file"]) as raw:
            photo = ImageOps.contain(raw.convert("RGB"), (410, 425))
        sheet.paste(photo, (left + (440-photo.width)//2, top+30))
        draw.text((left+20, top+12), entry["id"], fill="white", font=label_font)
    stream = io.BytesIO()
    sheet.save(stream, "JPEG", quality=92)
    return stream.getvalue()


def search(data, photos, buildings, origin):
    mode = data.get("mode", "catalog")
    if mode == "catalog":
        hint = normal_name(str(data.get("hint") or "")[:100])
        references = [public_reference(entry, buildings, origin) for entry in catalog()
                      if not hint or any(hint in normal_name(name) for name in
                                         [entry["name_hypothesis"], *entry["aliases"]])]
        return {"status": "catalog_matches" if references else "no_catalog_matches", "references": references}
    if mode != "detect":
        raise ValueError("Choose catalog search or local photo detection.")
    name = data.get("photo")
    if name not in photos:
        raise ValueError("Select a known photograph.")
    photo = photos[name]
    box = crop_bounds(photo, data.get("crop") or suggested_crop(name, photo))
    entries = {entry["id"]: entry for entry in catalog()}
    prompt = (
        "Image 1 is a Chicago exterior crop. Image 2 is a sheet of reference buildings whose IDs "
        "are, left to right and top to bottom, " + ", ".join(entries) + ". Compare roof shape, "
        "facade, windows and proportions. Return a JSON object with a detections list. Each item "
        "must have reference_id, confidence (high or medium), evidence (short string), and box_1000 "
        "([left, top, right, bottom] integers normalized to 0–1000 on image 1). "
        "Box only the visible part of the matched building. If uncertain return an empty list."
    )
    answer = ask(prompt, [exterior_jpeg(photo, box), reference_sheet()])
    matches = answer.get("detections")
    if not isinstance(matches, list):
        raise ValueError("The local vision model did not return a detection list.")

    left, top, right, bottom = box
    detected = {}
    for item in matches[:12]:
        if not isinstance(item, dict):
            continue
        key, coords = item.get("reference_id"), item.get("box_1000")
        confidence, evidence = item.get("confidence"), item.get("evidence")
        if (not isinstance(key, str) or key not in entries or key in detected
                or confidence not in ("high", "medium") or not isinstance(evidence, str)
                or not evidence.strip() or not isinstance(coords, list) or len(coords) != 4
                or any(type(v) is not int or not 0 <= v <= 1000 for v in coords)
                or coords[2]-coords[0] < 5 or coords[3]-coords[1] < 5):
            continue
        detected[key] = {"reference_id": key, "building": entries[key]["name_hypothesis"],
                         "confidence": confidence, "evidence": evidence.strip()[:420],
                         "box_px": [round(o+v*s/1000) for v,o,s in zip(
                             coords, (left, top)*2, (right-left, bottom-top)*2)]}
        if len(detected) == 3:
            break
    references = [public_reference(entries[key], buildings, origin) for key in detected]
    return {"status": "buildings_detected" if detected else "no_supported_identity",
            "photo": name, "model": MODEL, "exterior_crop_px": box,
            "selected_building": references[0]["name_hypothesis"] if references else "Unknown",
            "compared_reference_count": len(entries), "detections": list(detected.values()),
            "references": references}


def suggested_crop(name, photo):
    box = WINDOW_BOXES.get(name)
    if box is None or (photo["width"], photo["height"]) != (4032, 1816):
        return None
    return [round(value * size) for value, size in zip(box, (photo["width"], photo["height"])*2)]


def crop_bounds(photo, box):
    coords = np.asarray(box, dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        raise ValueError("Select an exterior rectangle on the original photo.")
    width, height = photo["width"], photo["height"]
    x0, y0, x1, y1 = coords
    left, right = sorted((int(x0), int(x1)))
    top, bottom = sorted((int(y0), int(y1)))
    if not (0 <= left < right <= width and 0 <= top < bottom <= height
            and right-left >= 30 and bottom-top >= 30):
        raise ValueError("Select an exterior rectangle of at least 30 × 30 pixels inside the photo.")
    if (right-left)*(bottom-top) > .65*width*height:
        raise ValueError("Select the visible exterior window area.")
    return [left, top, right, bottom]


def exterior_jpeg(photo, box):
    left, top, right, bottom = box
    width, height = photo["width"], photo["height"]
    decoded = cv2.imread(str(photo["path"]))
    if decoded is None or decoded.shape[:2] != (height, width):
        raise ValueError("The photo's decoded dimensions differ from the checkerboard report.")
    cropped = decoded[top:bottom, left:right]
    scale = min(1., 1400 / max(cropped.shape[:2]))
    if scale < 1:
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cropped)
    if not ok:
        raise ValueError("Could not encode the exterior crop.")
    return encoded.tobytes()
