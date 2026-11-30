"""ProofFlight v0: stress-test a drone vision model.

For every image, apply each corruption at several strengths,
run the detector, and log how many objects it still finds.
Where the count drops, the model is failing.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


# Each corruption takes an image and a strength from 0 (none) to 1 (worst).
def blur(img, s):
    k = int(1 + s * 20) | 1  # kernel size must be odd
    return cv2.GaussianBlur(img, (k, k), 0)

def dark(img, s):
    return (img * (1 - 0.9 * s)).astype(np.uint8)

def fog(img, s):
    white = np.full_like(img, 255)
    return cv2.addWeighted(img, 1 - 0.8 * s, white, 0.8 * s, 0)

def noise(img, s):
    n = np.random.normal(0, 60 * s, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)

def altitude(img, s):
    # Shrink then re-enlarge: objects lose detail, like flying higher.
    h, w = img.shape[:2]
    f = 1 - 0.85 * s
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))))
    return cv2.resize(small, (w, h))

CORRUPTIONS = {"blur": blur, "dark": dark, "fog": fog, "noise": noise, "altitude": altitude}
STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of .jpg/.png images")
    ap.add_argument("--out", default="results/run.csv")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.model)
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        for name, fn in CORRUPTIONS.items():
            for s in STRENGTHS:
                res = model(fn(img, s), conf=args.conf, verbose=False)[0]
                rows.append({"image": p.name, "corruption": name, "strength": s,
                             "detections": len(res.boxes)})

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # Detections kept, as a share of the clean image (strength 0).
    base = df[df.strength == 0].set_index(["image", "corruption"]).detections
    df["kept"] = df.apply(lambda r: r.detections / max(base[(r.image, r.corruption)], 1), axis=1)
    print(df.groupby(["corruption", "strength"]).kept.mean().unstack().round(2))


if __name__ == "__main__":
    main()
