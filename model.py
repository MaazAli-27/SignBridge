import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

MAX_LEN = 64
LIP_ROWS = [
    [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
    [146, 91, 181, 84, 17, 314, 405, 321, 375],
    [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    [95, 88, 178, 87, 14, 317, 402, 318, 324],
]
LIPS = [i for row in LIP_ROWS for i in row]
POSE = [11, 12, 13, 14, 15, 16]
SELECT = (
    list(range(468, 489))
    + list(range(522, 543))
    + [489 + i for i in POSE]
    + LIPS
)
N_POINTS = len(SELECT)


def mirror_permutation():
    perm = list(range(21, 42)) + list(range(0, 21)) + [43, 42, 45, 44, 47, 46]
    start = 48
    for row in LIP_ROWS:
        perm += list(range(start + len(row) - 1, start - 1, -1))
        start += len(row)
    return perm


MIRROR = mirror_permutation()


def preprocess(points):
    has_hand = ~np.isnan(points[:, :42, 0]).all(axis=1)
    if has_hand.sum() >= 4:
        points = points[has_hand]
    if len(points) > MAX_LEN:
        points = points[np.linspace(0, len(points) - 1, MAX_LEN).round().astype(int)]
    shoulders = points[:, 42:44]
    valid = shoulders[~np.isnan(shoulders).any(axis=(1, 2))]
    if len(valid):
        center = valid.mean(axis=(0, 1))
        scale = np.linalg.norm(valid[:, 0] - valid[:, 1], axis=1).mean()
    else:
        center, scale = np.array([0.5, 0.5]), 0.4
    points = (points - center) / max(scale, 1e-3)
    return np.nan_to_num(points).astype(np.float32)


class SignModel(nn.Module):
    def __init__(self, n_classes=100, dim=128, layers=3, heads=4, dropout=0.2):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(N_POINTS * 4, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.position = nn.Parameter(torch.zeros(1, MAX_LEN, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 2, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, n_classes))

    def forward(self, x, lengths):
        x = x.flatten(2)
        velocity = torch.zeros_like(x)
        velocity[:, 1:] = x[:, 1:] - x[:, :-1]
        pad = torch.arange(x.size(1), device=x.device)[None] >= lengths[:, None]
        velocity = velocity.masked_fill(pad[..., None], 0)
        h = self.embed(torch.cat([x, velocity], dim=-1)) + self.position[:, : x.size(1)]
        h = self.encoder(h, src_key_padding_mask=pad)
        h = h.masked_fill(pad[..., None], 0).sum(1) / lengths[:, None]
        return self.head(h)


def augment(x):
    length = int(np.clip(round(len(x) * np.random.uniform(0.7, 1.3)), 1, MAX_LEN))
    x = x[np.linspace(0, len(x) - 1, length).round().astype(int)].copy()
    if np.random.rand() < 0.5:
        x = x[:, MIRROR]
        x[..., 0] *= -1
    present = (x != 0).any(axis=-1, keepdims=True)
    angle = np.random.uniform(-0.25, 0.25)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    x = x @ rotation.T
    x = x * np.random.uniform(0.7, 1.4, size=2) + np.random.uniform(-0.15, 0.15, size=2)
    x = x + np.random.normal(0, 0.01, size=x.shape)
    return (x * present).astype(np.float32)


class Signs(Dataset):
    def __init__(self, sequences, labels, train):
        self.sequences, self.labels, self.train = sequences, labels, train

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        x = self.sequences[i].astype(np.float32)
        if self.train:
            x = augment(x)
        padded = np.zeros((MAX_LEN, N_POINTS, 2), dtype=np.float32)
        padded[: len(x)] = x
        return torch.from_numpy(padded), len(x), self.labels[i]