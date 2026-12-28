import torch
from torch.utils.data import DataLoader

from model import SignModel, Signs
from train import evaluate, load_splits

splits, words = load_splits()
checkpoint = torch.load("asl_model.pt", map_location="cpu")
model = SignModel(len(words))
model.load_state_dict(checkpoint["model"])

top1, top5 = evaluate(model, DataLoader(Signs(*splits["test"], False), 32), 5)
print(f"TEST top1 {top1:.1%} top5 {top5:.1%}")