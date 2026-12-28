import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import SELECT, SignModel, Signs, preprocess

EPOCHS = 150
BATCH = 32


def load_splits():
    with open("data/WLASL_v0.3.json") as f:
        data = json.load(f)[:100]
    splits = {name: ([], []) for name in ["train", "val", "test"]}
    for label, entry in enumerate(data):
        for video in entry["instances"]:
            path = f"data/keypoints/{video['video_id']}.npy"
            if os.path.exists(path):
                sequences, labels = splits[video["split"]]
                sequences.append(preprocess(np.load(path)[:, SELECT]))
                labels.append(label)
    return splits, [entry["gloss"] for entry in data]


def evaluate(model, loader, k):
    model.eval()
    top1 = topk = count = 0
    with torch.no_grad():
        for x, lengths, y in loader:
            best = model(x, lengths).topk(k).indices
            top1 += (best[:, 0] == y).sum().item()
            topk += (best == y[:, None]).any(1).sum().item()
            count += len(y)
    return top1 / count, topk / count


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    splits, words = load_splits()
    print({name: len(labels) for name, (_, labels) in splits.items()})

    train_loader = DataLoader(Signs(*splits["train"], True), BATCH, shuffle=True)
    val_loader = DataLoader(Signs(*splits["val"], False), BATCH)
    test_loader = DataLoader(Signs(*splits["test"], False), BATCH)

    model = SignModel(len(words))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 1e-3, epochs=EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.1
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    k = min(5, len(words))
    best = -1

    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for x, lengths, y in train_loader:
            loss = loss_fn(model(x, lengths), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()

        top1, top5 = evaluate(model, val_loader, k)
        print(f"epoch {epoch + 1}/{EPOCHS}: loss {total / len(train_loader):.3f} val top1 {top1:.3f} top5 {top5:.3f}")
        if top1 > best:
            best = top1
            torch.save({"model": model.state_dict(), "words": words}, "asl_model.pt")

    model.load_state_dict(torch.load("asl_model.pt")["model"])
    top1, top5 = evaluate(model, test_loader, k)
    print(f"TEST top1 {top1:.3f} top5 {top5:.3f}")


if __name__ == "__main__":
    main()