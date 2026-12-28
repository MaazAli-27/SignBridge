import json
import os

with open("data/WLASL_v0.3.json") as f:
    data = json.load(f)[:100]

counts = {"train": 0, "val": 0, "test": 0}
missing = 0

for entry in data:
    for video in entry["instances"]:
        if os.path.exists(f"data/videos/{video['video_id']}.mp4"):
            counts[video["split"]] += 1
        else:
            missing += 1

print("Words:", len(data))
print("First 10:", [e["gloss"] for e in data[:10]])
print("Videos found:", counts)
print("Missing:", missing)