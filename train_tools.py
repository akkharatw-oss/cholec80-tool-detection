#!/usr/bin/env python3
"""
Tool-presence classification on Cholec80.

Multi-label: seven instruments, each independently present or absent, so the
loss is binary cross-entropy per tool rather than a softmax over classes.

The split is by OPERATION, never by frame. Adjacent frames of one surgery are
near-identical; a random frame split puts near-duplicates on both sides and
returns a number that means nothing. Whole videos are held out instead.

Usage (Colab):
    !python train_tools.py --data /content/data --epochs 3 --test-videos 4
"""

import argparse, csv, os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


class Frames(Dataset):
    def __init__(self, root, rows, train):
        self.root, self.rows = root, rows
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.ToTensor(), norm])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(224),
                transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        y = torch.tensor([float(r[t]) for t in TOOLS])
        return self.tf(img), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-videos", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    with open(os.path.join(a.data, "labels.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for t in TOOLS:
            r[t] = int(r[t])

    vids = sorted({r["video"] for r in rows})
    random.shuffle(vids)
    test_v = set(vids[: a.test_videos])
    train_rows = [r for r in rows if r["video"] not in test_v]
    test_rows = [r for r in rows if r["video"] in test_v]
    print("held out (never seen in training): %s" % ", ".join(sorted(test_v)))
    print("train %d frames / %d videos   test %d frames / %d videos"
          % (len(train_rows), len(vids) - len(test_v), len(test_rows), len(test_v)))

    tl = DataLoader(Frames(a.data, train_rows, True), batch_size=a.batch,
                    shuffle=True, num_workers=2, pin_memory=True)
    vl = DataLoader(Frames(a.data, test_rows, False), batch_size=a.batch,
                    shuffle=False, num_workers=2, pin_memory=True)

    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, len(TOOLS))
    net = net.to(dev)

    # rare tools get weighted up, or the model learns to always say "absent"
    pos = np.array([sum(r[t] for r in train_rows) for t in TOOLS], dtype=np.float64)
    neg = len(train_rows) - pos
    w = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 20), dtype=torch.float32, device=dev)
    print("positive-class weights:", {t: round(float(x), 2) for t, x in zip(TOOLS, w)})

    crit = nn.BCEWithLogitsLoss(pos_weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl))

    for ep in range(1, a.epochs + 1):
        net.train(); run = 0.0
        for i, (x, y) in enumerate(tl, 1):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward(); opt.step(); sched.step()
            run += loss.item()
            if i % 50 == 0:
                print("  epoch %d  step %d/%d  loss %.4f" % (ep, i, len(tl), run / i), flush=True)
        print("epoch %d done, mean loss %.4f" % (ep, run / max(1, len(tl))), flush=True)

    # the test manifest, in the same order as the predictions, so the failure
    # analysis can get back to the actual frame
    with open("test_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "video"] + TOOLS)
        for r in test_rows:
            w.writerow([r["path"], r["video"]] + [r[t] for t in TOOLS])

    net.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in vl:
            P.append(torch.sigmoid(net(x.to(dev))).cpu().numpy())
            Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    pred = (P > 0.5).astype(int)

    print("\nper-instrument, on held-out operations")
    print("%-13s %7s %7s %7s %8s" % ("tool", "prec", "recall", "F1", "support"))
    f1s = []
    for j, t in enumerate(TOOLS):
        tp = int(((pred[:, j] == 1) & (Y[:, j] == 1)).sum())
        fp = int(((pred[:, j] == 1) & (Y[:, j] == 0)).sum())
        fn = int(((pred[:, j] == 0) & (Y[:, j] == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print("%-13s %7.3f %7.3f %7.3f %8d" % (t, prec, rec, f1, int(Y[:, j].sum())))
    print("\nmacro F1 %.3f   (the average hides the rare tools: read the rows)" % np.mean(f1s))

    torch.save(net.state_dict(), "tool_resnet18.pt")
    np.save("preds.npy", P); np.save("truth.npy", Y)
    print("\nsaved tool_resnet18.pt, preds.npy, truth.npy, test_rows.csv")


if __name__ == "__main__":
    main()
