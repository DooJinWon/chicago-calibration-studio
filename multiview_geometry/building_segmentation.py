from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation
)

MODEL_NAME = (
    "nvidia/segformer-b0-finetuned-ade-512-512"
)


@lru_cache(maxsize=1)
def load_model():

    processor = (
        SegformerImageProcessor.from_pretrained(
            MODEL_NAME
        )
    )

    model = (
        SegformerForSemanticSegmentation
        .from_pretrained(MODEL_NAME)
        .eval()
    )

    return processor, model


def building_mask(image):

    processor, model = load_model()

    if image.ndim == 2:
        rgb = cv2.cvtColor(
            image, cv2.COLOR_GRAY2RGB
        )
    else:
        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

    h, w = rgb.shape[:2]

    inputs = processor(
        images=rgb,
        return_tensors="pt"
    )

    with torch.inference_mode():

        logits = model(**inputs).logits

        logits = torch.nn.functional.interpolate(
            logits,
            size=(min(h, 720), min(w, 1280)),
            mode="bilinear",
            align_corners=False
        )

        labels = logits.argmax(
            dim=1
        )[0].cpu().numpy()

    building_ids = [
        int(i)
        for i, label in
        model.config.id2label.items()
        if label.lower() == "building"
    ]

    if not building_ids:
        raise RuntimeError(
            "Building class not found"
        )

    mask = np.isin(
        labels, building_ids
    ).astype(np.uint8)

    mask = cv2.resize(
        mask,
        (w,h),
        interpolation=cv2.INTER_NEAREST
    )

    return mask.astype(bool)


def save_overlay(image, mask, output):

    if image.ndim == 2:
        image = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

    overlay = image.copy()

    overlay[mask] = (
        0.55 * overlay[mask]
        + 0.45 * np.array([0,255,0])
    ).astype(np.uint8)

    cv2.imwrite(str(output), overlay)


if __name__ == "__main__":

    import sys

    output = Path(
        "projects/building_segmentation"
    )

    output.mkdir(
        parents=True, exist_ok=True
    )

    for filename in sys.argv[1:]:

        path = Path(filename)

        if path.suffix.lower() == ".mp4":

            cap = cv2.VideoCapture(str(path))

            total = int(cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            ))

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                total//2
            )

            ok, image = cap.read()
            cap.release()

            if not ok:
                print("Cannot read:", path)
                continue

        else:
            image = cv2.imread(str(path))

        if image is None:
            continue

        mask = building_mask(image)

        save_overlay(
            image,
            mask,
            output / f"{path.stem}_building.png"
        )

        cv2.imwrite(
            str(output / f"{path.stem}_mask.png"),
            mask.astype(np.uint8)*255
        )

        print(
            path.name,
            "| Building coverage:",
            round(mask.mean()*100, 2),
            "%",
            flush=True
        )
