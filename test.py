import os
import json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image
import configargparse

from ConvNet import ConvNet
from garbage_dataset import GarbageTxtDataset, IDX2CLASS


def load_test_list(images_root, txt_file):
    root = Path(images_root)
    txt = Path(txt_file)
    items = []
    with txt.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            fname = parts[0]
            idx = int(parts[1])
            label = idx - 1
            img_path = root / fname
            if img_path.is_file():
                items.append((img_path, label))
    return items


def predict(image_path, transformer, model, device, classes):
    img = Image.open(image_path).convert("RGB")
    x = transformer(img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = nn.Softmax(dim=1)(logits).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return classes[pred_idx], float(probs[pred_idx]), probs.tolist()


if __name__ == "__main__":
    p = configargparse.ArgumentParser()
    p.add_argument('--images_root', type=str, default='Garbage classification')
    p.add_argument('--test_txt', type=str,
                   default='one-indexed-files-notrash_test.txt')
    p.add_argument('--log_dir', type=str,
                   default='garbage_classification_ConvNet_txt')
    p.add_argument('--checkpoint', type=str,
                   default='checkpoint_0_best.pth')
    p.add_argument('--device', type=str, default='gpu')
    opt = p.parse_args()

    # device
    if opt.device == "gpu" and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Device: GPU ({torch.cuda.get_device_name(device)})\n")
    else:
        device = torch.device("cpu")
        print("Device: CPU\n")

    # classes (0..5) ordered by IDX2CLASS keys
    classes = [IDX2CLASS[i] for i in sorted(IDX2CLASS.keys())]

    transformer = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    # load model
    model = ConvNet(num_classes=len(classes)).to(device)
    ckpt_path = Path(opt.log_dir) / "checkpoints" / opt.checkpoint
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)

    # load test list from txt
    items = load_test_list(opt.images_root, opt.test_txt)
    print(f"Loaded {len(items)} test images from txt file.")

    predictions_dict = {
        "image": [],
        "true_class": [],
        "pred_class": [],
        "probability": [],
        "probabilities": []
    }

    for i, (img_path, true_label) in enumerate(items):
        print(f"\rPredicting images... [{i+1}/{len(items)}]", end="")
        pred_class, prob, probs_all = predict(
            img_path, transformer, model, device, classes
        )

        predictions_dict["image"].append(str(img_path.name))
        predictions_dict["true_class"].append(classes[true_label])
        predictions_dict["pred_class"].append(pred_class)
        predictions_dict["probability"].append(str(prob))
        predictions_dict["probabilities"].append(probs_all)

    print()
    out_path = Path(opt.log_dir) / "predictions_test.json"
    with open(out_path, "w") as fp:
        json.dump(predictions_dict, fp, indent=4)

    print(f"Predictions saved to {out_path.resolve()}")
