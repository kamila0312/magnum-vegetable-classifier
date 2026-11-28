"""Классификация овощей по фото.
Запуск: python predict.py --input папка --output preds.csv
Фото ищутся в папке и во всех подпапках."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "weights" / "model.pth"
CLASSES = BASE / "weights" / "classes.json"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SHORT, IMG = 200, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

tf = T.Compose([T.Resize(IMG), T.CenterCrop(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_image(path):
    with Image.open(path) as im:
        im.draft("RGB", (SHORT * 2, SHORT * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = SHORT / min(w, h)
        if s < 1:
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        return im.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="папка с фото")
    ap.add_argument("--output", required=True, help="куда записать preds.csv")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="если confidence ниже порога, метка unknown (по умолчанию выключено)")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    in_dir = Path(args.input)
    if not in_dir.is_dir():
        sys.exit(f"Папка не найдена: {in_dir}")
    files = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS
                   and not p.name.startswith("."))
    if not files:
        sys.exit(f"В папке {in_dir} нет изображений ({', '.join(sorted(EXTS))})")

    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()

    rows = []
    t0 = time.perf_counter()
    for start in range(0, len(files), args.batch_size):
        tensors, ok = [], []
        for p in files[start:start + args.batch_size]:
            try:
                tensors.append(tf(load_image(p)))
                ok.append(p)
            except Exception as e:
                print(f"Не удалось прочитать {p.name}: {e}", file=sys.stderr)
                rows.append((p.name, "unknown", 0.0))
        if tensors:
            with torch.no_grad():
                probs = torch.softmax(model(torch.stack(tensors)), dim=1)
            conf, idx = probs.max(1)
            for p, c, i in zip(ok, conf.tolist(), idx.tolist()):
                label = classes[i] if c >= args.threshold else "unknown"
                rows.append((p.name, label, round(c, 4)))
    elapsed = time.perf_counter() - t0

    rows.sort(key=lambda r: r[0])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "confidence"])
        w.writerows(rows)

    if files:
        print(f"Обработано {len(files)} фото за {elapsed:.1f} с "
              f"({1000 * elapsed / len(files):.0f} мс на фото, без загрузки модели)", file=sys.stderr)


if __name__ == "__main__":
    main()
