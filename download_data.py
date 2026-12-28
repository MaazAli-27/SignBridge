import shutil
from pathlib import Path

import kagglehub

cache = Path(kagglehub.dataset_download("risangbaskoro/wlasl-processed"))
source = next(cache.rglob("WLASL_v0.3.json")).parent

target = Path("data")
target.mkdir(exist_ok=True)

for item in source.iterdir():
    if not (target / item.name).exists():
        shutil.move(str(item), str(target / item.name))

print("Data ready in", target.resolve())