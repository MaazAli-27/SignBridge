import json
import os
import urllib.request

import numpy as np

with open("data/WLASL_v0.3.json") as f:
    data = json.load(f)[:100]

word, path = next(
    (e["gloss"], f"data/keypoints/{v['video_id']}.npy")
    for e in data
    for v in e["instances"]
    if v["split"] == "test" and os.path.exists(f"data/keypoints/{v['video_id']}.npy")
)

points = np.load(path)
frames = [[[None if np.isnan(c) else float(c) for c in p] for p in f] for f in points]

request = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps({"frames": frames}).encode(),
    headers={"Content-Type": "application/json"},
)
print("Actual:", word)
print("Predicted:", urllib.request.urlopen(request).read().decode())