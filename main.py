import os

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import SELECT, SignModel, preprocess

torch.set_num_threads(1)

checkpoint = torch.load("asl_model.pt", map_location="cpu")
model = SignModel(len(checkpoint["words"]))
model.load_state_dict(checkpoint["model"])
model.eval()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", os.getenv("ALLOWED_ORIGIN", "").rstrip("/")],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Clip(BaseModel):
    frames: list[list[list[float | None]]]


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(clip: Clip):
    points = np.array(clip.frames, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] != (543, 2) or len(points) < 4:
        raise HTTPException(400, "Need at least 4 frames of 543 [x, y] points")
    points = points[:, SELECT]
    if np.isnan(points[:, :42]).all():
        raise HTTPException(400, "No hand detected")
    x = torch.from_numpy(preprocess(points))[None]
    with torch.no_grad():
        probs = model(x, torch.tensor([x.shape[1]])).softmax(-1)[0]
    top = probs.topk(3)
    return [
        {"word": checkpoint["words"][i], "confidence": p}
        for p, i in zip(top.values.tolist(), top.indices.tolist())
    ]