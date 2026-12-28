import json
import os
import sys

with open("data/WLASL_v0.3.json") as f:
    data = json.load(f)[:100]

entry = next(e for e in data if e["gloss"] == sys.argv[1])
paths = [f"data/videos/{v['video_id']}.mp4" for v in entry["instances"]]
path = next(p for p in paths if os.path.exists(p))
os.startfile(os.path.abspath(path))