"""Galia Labs trainer v0: practice spotting people in drone images.

How to play:
  - Left-click every person you see.
  - U = undo last click, ENTER or SPACE = submit, Q = quit.
  - After submitting you see the answer: green = found, red = missed,
    orange X = click on nothing. Press any key for the next image.

Answer key: VisDrone labels (category 1 = pedestrian, 2 = people).
People smaller than --min-size pixels (longest side) are too small to
find fairly. They are not scored: missing one is not a miss, and a click
on one is not a false click. They show in gray on the answer screen.
Results are appended to results/trainer_log.csv.
"""
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PERSON = {1, 2}
MAX_W, MAX_H = 1280, 760   # fit the window on a laptop screen
MARGIN = 6                 # px of slack around each box (original image)
MIN_SIZE = 15              # px; smaller people are not scored


# ---------- difficulty (same effects as stress_test.py) ----------
def fog(img, s):
    return cv2.addWeighted(img, 1 - 0.8 * s, np.full_like(img, 255), 0.8 * s, 0)

def dark(img, s):
    return (img * (1 - 0.9 * s)).astype(np.uint8)

def blur(img, s):
    k = int(1 + s * 20) | 1
    return cv2.GaussianBlur(img, (k, k), 0)

def noise(img, s):
    # Grainy sensor noise, like a low-light or long-zoom drone camera.
    # Hurt YOLO detection the most in stress_test.py.
    n = np.random.normal(0, 60 * s, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

LEVELS = {  # level -> list of (effect, strength)
    0: [],
    1: [(fog, 0.25), (dark, 0.25)],
    2: [(fog, 0.45), (dark, 0.45), (blur, 0.25)],
    3: [(fog, 0.6), (dark, 0.6), (blur, 0.4)],
    4: [(noise, 0.5)],  # camera noise only: compare human vs. YOLO
}


# ---------- answer key + scoring ----------
def load_people(ann_path):
    """Return person boxes as (x, y, w, h) from a VisDrone label file."""
    boxes = []
    for line in Path(ann_path).read_text().splitlines():
        p = line.strip().rstrip(",").split(",")
        if len(p) < 6:
            continue
        x, y, w, h, score, cat = map(int, p[:6])
        if score == 1 and cat in PERSON:
            boxes.append((x, y, w, h))
    return boxes


def split_by_size(boxes, min_size=MIN_SIZE):
    """Split person boxes into (targets, tiny). Tiny = longest side < min_size."""
    targets = [b for b in boxes if max(b[2], b[3]) >= min_size]
    tiny = [b for b in boxes if max(b[2], b[3]) < min_size]
    return targets, tiny


def inside(box, cx, cy, margin=MARGIN):
    x, y, w, h = box
    return x - margin <= cx <= x + w + margin and y - margin <= cy <= y + h + margin


def score_clicks(boxes, clicks, margin=MARGIN, tiny=()):
    """Match clicks to boxes. Each box counts once.
    Clicks on tiny (unscored) people are neither hits nor false clicks.
    Returns (hit_box_ids, false_click_ids)."""
    hit, false = set(), []
    for ci, (cx, cy) in enumerate(clicks):
        found = None
        for bi, box in enumerate(boxes):
            if bi in hit:
                continue
            if inside(box, cx, cy, margin):
                found = bi
                break
        if found is None:
            if not any(inside(t, cx, cy, margin) for t in tiny):
                false.append(ci)
        else:
            hit.add(found)
    return hit, false


# ---------- one round ----------
def play(img, boxes, title, tiny=()):
    h0, w0 = img.shape[:2]
    scale = min(MAX_W / w0, MAX_H / h0, 1.0)
    view = cv2.resize(img, (int(w0 * scale), int(h0 * scale)))
    clicks = []  # stored in ORIGINAL image coordinates

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / scale, y / scale))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    start = time.time()
    while True:
        frame = view.copy()
        for cx, cy in clicks:
            cv2.circle(frame, (int(cx * scale), int(cy * scale)), 6, (255, 255, 0), 2)
        cv2.putText(frame, f"Clicks: {len(clicks)}  |  ENTER=submit  U=undo  Q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(title, frame)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):
            break
        if key == ord("u") and clicks:
            clicks.pop()
        if key == ord("q"):
            cv2.destroyAllWindows()
            return None
    seconds = time.time() - start

    hit, false = score_clicks(boxes, clicks, tiny=tiny)
    # answer screen (gray = too small to score)
    for x, y, w, h in tiny:
        cv2.rectangle(frame, (int(x * scale), int(y * scale)),
                      (int((x + w) * scale), int((y + h) * scale)), (160, 160, 160), 1)
    for bi, (x, y, w, h) in enumerate(boxes):
        color = (0, 200, 0) if bi in hit else (0, 0, 255)
        cv2.rectangle(frame, (int(x * scale), int(y * scale)),
                      (int((x + w) * scale), int((y + h) * scale)), color, 2)
    for ci in false:
        cx, cy = clicks[ci]
        p = (int(cx * scale), int(cy * scale))
        cv2.drawMarker(frame, p, (0, 140, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    msg = f"Found {len(hit)}/{len(boxes)}  |  false clicks {len(false)}  |  {seconds:.1f}s  (any key)"
    cv2.rectangle(frame, (0, 32), (frame.shape[1], 62), (0, 0, 0), -1)
    cv2.putText(frame, msg, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow(title, frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return len(hit), len(false), seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/VisDrone2019-DET-val")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--level", type=int, default=0, choices=LEVELS)
    ap.add_argument("--name", default="trainee")
    ap.add_argument("--min-people", type=int, default=1)
    ap.add_argument("--max-people", type=int, default=12)
    ap.add_argument("--min-size", type=int, default=MIN_SIZE,
                    help="people smaller than this (px, longest side) are not scored")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    data = Path(args.data)
    pool = []
    for img_path in sorted((data / "images").glob("*.jpg")):
        people = load_people(data / "annotations" / (img_path.stem + ".txt"))
        boxes, tiny = split_by_size(people, args.min_size)
        # skips images where every person is tiny (0 targets)
        if max(args.min_people, 1) <= len(boxes) <= args.max_people:
            pool.append((img_path, boxes, tiny))
    if not pool:
        raise SystemExit("No usable images found. Check --data path, or lower --min-size.")
    random.Random(args.seed).shuffle(pool)

    log = Path("results/trainer_log.csv")
    log.parent.mkdir(exist_ok=True)
    new = not log.exists()
    session = datetime.now().strftime("%Y-%m-%d %H:%M")
    total_t = total_h = total_f = 0
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["session", "name", "level", "image", "targets", "hits", "false_clicks", "seconds"])
        for i, (img_path, boxes, tiny) in enumerate(pool[: args.rounds], 1):
            img = cv2.imread(str(img_path))
            for fn, s in LEVELS[args.level]:
                img = fn(img, s)
            res = play(img, boxes, f"Galia trainer - round {i}/{args.rounds}", tiny)
            if res is None:
                break
            hits, false, secs = res
            w.writerow([session, args.name, args.level, img_path.name, len(boxes), hits, false, round(secs, 1)])
            total_t += len(boxes); total_h += hits; total_f += false

    if total_t:
        print(f"Detection rate: {total_h}/{total_t} = {total_h / total_t:.0%}  |  false clicks: {total_f}")
        print(f"Saved to {log}")


if __name__ == "__main__":
    main()
