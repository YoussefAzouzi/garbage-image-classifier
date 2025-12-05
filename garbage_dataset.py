from pathlib import Path
from typing import Callable, Optional, List, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image


# index -> class name (1..6 as in one-indexed files)
IDX2CLASS = {
    1: "cardboard",
    2: "glass",
    3: "metal",
    4: "paper",
    5: "plastic",
    6: "trash",
}


class GarbageTxtDataset(Dataset):
    def __init__(
        self,
        images_root: str,
        txt_file: str,
        transform: Optional[Callable] = None,
    ):
        self.images_root = Path(images_root)
        self.txt_file = Path(txt_file)
        self.transform = transform

        self.samples: List[Tuple[Path, int]] = []

        with self.txt_file.open("r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                fname = parts[0]
                try:
                    idx = int(parts[1])  # 1..6
                except ValueError:
                    continue

                label = idx - 1        # convert to 0..5 for PyTorch
                img_path = self.images_root / fname

                if img_path.is_file():
                    self.samples.append((img_path, label))
                else:
                    # show a few missing paths to help debug
                    if len(self.samples) < 5:
                        print(f"[WARN] Missing file for line '{line}': {img_path}")

        print(f"[INFO] {self.txt_file.name}: loaded {len(self.samples)} samples.")

        # classes: 0..5
        self.classes = [IDX2CLASS[i] for i in sorted(IDX2CLASS.keys())]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
