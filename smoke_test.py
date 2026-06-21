from pathlib import Path
import shutil
import subprocess
import sys
from PIL import Image
import numpy as np

root = Path("_smoke_data")
if root.exists():
    shutil.rmtree(root)
for class_idx, name in enumerate(["cloudy", "rain", "snow", "sunny"]):
    d = root / name
    d.mkdir(parents=True)
    for i in range(2):
        arr = np.full((96 + i, 112 + i, 3), class_idx * 55 + i, dtype=np.uint8)
        Image.fromarray(arr).save(d / f"{name}_{i}.jpg")

cmd = [sys.executable, "train.py", "--data-dir", str(root), "--model", "resnet18", "--epochs", "1", "--batch-size", "4", "--workers", "0", "--cpu-threads", "1", "--image-size", "64", "--device", "cpu", "--no-pretrained", "--output-dir", "_smoke_output", "--patience", "0"]
subprocess.run(cmd, check=True)
subprocess.run([sys.executable, "predict.py", "--checkpoint", "_smoke_output/best.pt", "--input-dir", str(root), "--output-csv", "_smoke_output/pred.csv", "--batch-size", "4", "--workers", "0", "--threads", "1", "--device", "cpu"], check=True)
print("Smoke test passed.")
