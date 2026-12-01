#!/usr/bin/env python3
"""用第一冊的標註微調「四元素／含氵五元素／其他」三類模型。

為什麼要重訓：原本的三類模型只看過《五知齋琴譜》的字，第一冊是明代刻本，
字形不同，原模型把大部分四元素字判成「其他」。

做法（訓練設定與原始三類模型相同）：
  - 起點：原本的 5 個三類模型（models/原始/複合字三類_fold0～4.pt），不是從 ImageNet 重新開始
  - 訓練資料：原本的 2,312 張標註（labels/五知齋琴譜_三類標註.json）＋ 第一冊的標註（labels/第一冊標註.json）
  - 5 折交叉驗證只切第一冊的標註：第 k 個模型不看第 k 份，用它來估計在第一冊上的準確度
  - 第一冊的字每輪重複 2 次，讓模型多看新字形
輸出：models/第一冊/第一冊三類_fold0～4.pt、results/第一冊交叉驗證.json

字圖沒有放在 repo 裡（琴曲集成是出版品），重訓時要自己準備：
  --old-tiles   《五知齋琴譜》字圖資料夾（檔名對應 五知齋琴譜_三類標註.json 的鍵）
  --vol1-tiles  第一冊標註用字圖資料夾（檔名對應 第一冊標註.json 的鍵）

用法：python src/訓練第一冊模型.py --old-tiles 五知齋字圖 --vol1-tiles 第一冊標註字圖 [--epochs 8]
"""
import json
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "labels"
OLD_MODELS = REPO / "models/原始"
OUT = REPO / "models/第一冊"
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
CLS = ["N", "P", "X"]


def load(path):
    return np.asarray(Image.open(path).convert("L").resize((160, 160)), dtype=np.uint8)


def aug(x):  # 與 ft.py 相同：旋轉 ±4°、縮放 ±10%、平移 ±4%、墨色 0.8～1.2
    B = x.shape[0]
    ang = (torch.rand(B) - .5) * 2 * 4 * np.pi / 180
    sc = 1 + (torch.rand(B) - .5) * 0.2
    th = torch.zeros(B, 2, 3)
    th[:, 0, 0] = torch.cos(ang) / sc
    th[:, 0, 1] = -torch.sin(ang) / sc
    th[:, 1, 0] = torch.sin(ang) / sc
    th[:, 1, 1] = torch.cos(ang) / sc
    th[:, 0, 2] = (torch.rand(B) - .5) * 0.16
    th[:, 1, 2] = (torch.rand(B) - .5) * 0.16
    g = torch.nn.functional.affine_grid(th, x.shape, align_corners=False)
    x = 1 - torch.nn.functional.grid_sample(1 - x, g, align_corners=False, padding_mode="zeros")
    c = 0.8 + torch.rand(B, 1, 1, 1) * 0.4
    return (1 - (1 - x) * c).clamp(0, 1)


def prep(x):
    return ((x - 0.45) / 0.225).repeat(1, 3, 1, 1)


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 256):
            out.append(torch.softmax(model(prep(X[b:b + 256]).to(DEV)), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description="用第一冊的標註微調三類模型")
    ap.add_argument("--old-tiles", type=Path, required=True)
    ap.add_argument("--vol1-tiles", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    EPOCHS = args.epochs
    torch.manual_seed(0)
    np.random.seed(0)
    # 原本的標註
    old = json.load(open(LABELS / "五知齋琴譜_三類標註.json"))
    old = sorted((f, l) for f, l in old.items() if l in CLS)
    Xo = np.stack([load(args.old_tiles / f) for f, _ in old])
    yo = np.array([CLS.index(l) for _, l in old])
    # 第一冊的標註
    lab = json.load(open(LABELS / "第一冊標註.json"))
    new = sorted((f, l) for f, l in lab["人工判讀"].items() if l in CLS)
    auto = sorted(lab["自動小字"])
    Xn = np.stack([load(args.vol1_tiles / f) for f, _ in new])
    yn = np.array([CLS.index(l) for _, l in new])
    Xa = np.stack([load(args.vol1_tiles / f) for f in auto])
    print(f"原本標註 {len(yo)} 張 {np.bincount(yo, minlength=3)}；"
          f"第一冊人工 {len(yn)} 張 {np.bincount(yn, minlength=3)}；第一冊自動小字 {len(Xa)} 張；裝置 {DEV}")

    T = lambda a: torch.from_numpy(a).float().div(255).unsqueeze(1)
    Xo_t, Xn_t, Xa_t = T(Xo), T(Xn), T(Xa)
    oof = np.zeros((len(yn), 3), np.float32)
    before = np.zeros((len(yn), 3), np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    folds = StratifiedKFold(5, shuffle=True, random_state=1).split(np.zeros(len(yn)), yn)
    for k, (tr, va) in enumerate(folds):
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(512, 3)
        model.load_state_dict(torch.load(OLD_MODELS / f"複合字三類_fold{k}.pt", map_location="cpu")["state_dict"])
        model.to(DEV)
        before[va] = predict(model, Xn_t[va])
        X = torch.cat([Xo_t, Xn_t[tr], Xn_t[tr], Xa_t])           # 第一冊人工標註重複 2 次
        y = np.concatenate([yo, yn[tr], yn[tr], np.zeros(len(Xa), int)])
        steps = EPOCHS * ((len(y) + 31) // 32)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=0.15)
        cnt = np.bincount(y, minlength=3)
        w = torch.tensor((len(y) / (3 * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32, device=DEV)
        lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
        for _ in range(EPOCHS):
            model.train()
            perm = np.random.permutation(len(y))
            for b in range(0, len(perm), 32):
                bi = perm[b:b + 32]
                opt.zero_grad()
                loss = lossf(model(prep(aug(X[bi])).to(DEV)), torch.from_numpy(y[bi]).to(DEV))
                loss.backward()
                opt.step()
                sched.step()
        oof[va] = predict(model, Xn_t[va])
        torch.save({"arch": "resnet18", "classes": CLS,
                    "state_dict": {n: v.cpu() for n, v in model.state_dict().items()}},
                   OUT / f"第一冊三類_fold{k}.pt")
        print(f"第 {k} 折：驗證 {len(va)} 張，正確率 {(oof[va].argmax(1) == yn[va]).mean():.3f}"
              f"（微調前 {(before[va].argmax(1) == yn[va]).mean():.3f}），累計 {time.time() - start:.0f} 秒", flush=True)

    def report(name, proba):
        pred = proba.argmax(1)
        truth, hit = yn == 1, pred == 1
        cm = confusion_matrix(yn, pred, labels=[0, 1, 2])
        print(f"{name}：正確率 {(pred == yn).mean():.3f}，四元素精確率 "
              f"{(truth & hit).sum()}/{hit.sum()}，召回率 {(truth & hit).sum()}/{truth.sum()}")
        print(cm)
        return {"正確率": float((pred == yn).mean()), "混淆矩陣": cm.tolist(),
                "四元素_判對": int((truth & hit).sum()), "四元素_判為": int(hit.sum()), "四元素_實際": int(truth.sum())}

    result = {"微調前": report("微調前（原模型）", before), "微調後": report("微調後（交叉驗證）", oof)}
    result["判錯"] = {new[i][0]: [new[i][1], [round(float(v), 3) for v in oof[i]]]
                    for i in range(len(yn)) if oof[i].argmax() != yn[i]}
    json.dump(result, open(REPO / "results/第一冊交叉驗證.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
