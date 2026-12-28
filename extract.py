import json
import os
from multiprocessing import Pool

import cv2
import mediapipe as mp
import numpy as np

PARTS = [
    ("face_landmarks", 468),
    ("left_hand_landmarks", 21),
    ("pose_landmarks", 33),
    ("right_hand_landmarks", 21),
]


def frame_points(result):
    rows = []
    for name, count in PARTS:
        found = getattr(result, name)
        if found:
            rows += [[p.x, p.y] for p in found.landmark[:count]]
        else:
            rows += [[np.nan, np.nan]] * count
    return rows


def extract(video_id):
    source = f"data/videos/{video_id}.mp4"
    target = f"data/keypoints/{video_id}.npy"
    if os.path.exists(target):
        return
    capture = cv2.VideoCapture(source)
    frames = []
    with mp.solutions.holistic.Holistic() as holistic:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(frame_points(result))
    capture.release()
    if frames:
        np.save(target, np.array(frames, dtype=np.float32))


if __name__ == "__main__":
    os.makedirs("data/keypoints", exist_ok=True)
    with open("data/WLASL_v0.3.json") as f:
        data = json.load(f)[:100]
    ids = [
        v["video_id"]
        for e in data
        for v in e["instances"]
        if os.path.exists(f"data/videos/{v['video_id']}.mp4")
    ]
    with Pool(max(1, os.cpu_count() // 2)) as pool:
        for i, _ in enumerate(pool.imap_unordered(extract, ids), 1):
            print(f"\r{i}/{len(ids)}", end="", flush=True)
    print("\nSaved:", len(os.listdir("data/keypoints")))