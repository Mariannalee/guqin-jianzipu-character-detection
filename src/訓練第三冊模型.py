#!/usr/bin/env python3
"""用第三冊的人工標註重新微調「四元素／五元素以上／其他」三類模型。

為什麼重訓：第一冊微調用的標註是 AI（Claude）判讀的，四元素的定義和人工標註的不同
（例如多夾一個「上」、上面多一個「木」的字，人工標註算五個元素，第一冊標註當成四元素）。
在第三冊測試集上，舊模型判為四元素的字只有約六成是真的四元素。

四元素的定義（人工標註）：左上一個元素、右上一個元素、下面兩個元素（包圍符號或其他元素＋數字）。
多出任何一個元素（中間夾「上」、上方多「木」、左下「氵」……）就不是四元素。字旁的小圈是雜訊，不算元素。

資料：
  - 原本的 2,312 張標註（labels/五知齋琴譜_三類標註.json，P/X/N）
  - 第三冊訓練用的兩部譜：西麓堂琴統、杏莊太音補遺（人工標註 labels/第三冊測試集標註結果.json，P→P、F→X、N→N；切錯 S、看不清楚 U 不用）
  - 第一冊的 800 張自動小字（一定不是四元素）
  - 第一冊 Claude 的標註不用。
  - 步虛僊琴譜、杏莊太音續譜是測試集，這支程式完全不讀它們的標註。

訓練設定與第一冊相同（從原本 5 個三類模型微調、學習率 1e-4、8 輪），第三冊的標註每輪重複 3 次。
5 折交叉驗證切第三冊訓練用的標註，用來看在這兩部譜上的表現；最後在測試集上的表現由
計算準確度.py 計算。

輸出：models/第三冊/第三冊三類_fold0～4.pt、results/第三冊交叉驗證.json、
      results/第三冊抽樣_新模型.csv（測試集與訓練集每張字的新判定，給 測試集/計算準確度.py 用）

字圖沒有放在 repo 裡，要自己準備：
  --old-tiles   《五知齋琴譜》字圖資料夾
  --vol1-tiles  第一冊標註用字圖資料夾（只用其中 800 張自動小字）
  --vol3-tiles  第三冊抽樣字圖資料夾（測試集/抽樣.py 的輸出 字圖/）

用法：python src/訓練第三冊模型.py --old-tiles 五知齋字圖 --vol1-tiles 第一冊標註字圖 --vol3-tiles 第三冊抽樣字圖
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from 訓練第一冊模型 import DEV, OLD_MODELS, aug, load, predict, prep  # noqa: E402

CLS = ["N", "P", "X"]
TRAIN_BOOKS = {"西麓堂琴統", "杏莊太音補遺"}
TEST_BOOKS = {"步虛僊琴譜", "杏莊太音續譜"}
MAP = {"P": "P", "F": "X", "N": "N"}
EPOCHS, REPEAT = 8, 3
LABELS = REPO / "labels"
OUT = REPO / "models/第三冊"


def main():
    ap = argparse.ArgumentParser(description="用第三冊的人工標註微調三類模型")
    ap.add_argument("--old-tiles", type=Path, required=True)
    ap.add_argument("--vol1-tiles", type=Path, required=True)
    ap.add_argument("--vol3-tiles", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    old = json.load(open(LABELS / "五知齋琴譜_三類標註.json"))
    old = sorted((f, l) for f, l in old.items() if l in CLS)
    Xo = np.stack([load(args.old_tiles / f) for f, _ in old])
    yo = np.array([CLS.index(l) for _, l in old])

    vol1 = json.load(open(LABELS / "第一冊標註.json"))
    Xa = np.stack([load(args.vol1_tiles / f) for f in sorted(vol1["自動小字"])])

    user = json.load(open(LABELS / "第三冊測試集標註結果.json", encoding="utf-8"))["標註"]
    sample = list(csv.DictReader((LABELS / "第三冊抽樣.csv").open(encoding="utf-8-sig")))
    train = [r for r in sample if r["批次"] in TRAIN_BOOKS and user.get(r["輸出檔名"]) in MAP]
    Xn = np.stack([load(args.vol3_tiles / r["輸出檔名"]) for r in train])
    yn = np.array([CLS.index(MAP[user[r["輸出檔名"]]]) for r in train])
    Xall = np.stack([load(args.vol3_tiles / r["輸出檔名"]) for r in sample])
    print(f"原本標註 {len(yo)} 張 {np.bincount(yo, minlength=3)}；第三冊訓練用 {len(yn)} 張 "
          f"{np.bincount(yn, minlength=3)}（N/P/X）；自動小字 {len(Xa)} 張；裝置 {DEV}", flush=True)

    T = lambda a: torch.from_numpy(a).float().div(255).unsqueeze(1)
    Xo_t, Xn_t, Xa_t, Xall_t = T(Xo), T(Xn), T(Xa), T(Xall)
    oof = np.zeros((len(yn), 3), np.float32)
    ens = np.zeros((len(sample), 3), np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    folds = StratifiedKFold(5, shuffle=True, random_state=1).split(np.zeros(len(yn)), yn)
    for k, (tr, va) in enumerate(folds):
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(512, 3)
        model.load_state_dict(torch.load(OLD_MODELS / f"複合字三類_fold{k}.pt", map_location="cpu")["state_dict"])
        model.to(DEV)
        X = torch.cat([Xo_t] + [Xn_t[tr]] * REPEAT + [Xa_t])
        y = np.concatenate([yo] + [yn[tr]] * REPEAT + [np.zeros(len(Xa), int)])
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
        ens += predict(model, Xall_t) / 5
        torch.save({"arch": "resnet18", "classes": CLS,
                    "state_dict": {n: v.cpu() for n, v in model.state_dict().items()}},
                   OUT / f"第三冊三類_fold{k}.pt")
        print(f"第 {k} 折：驗證 {len(va)} 張，正確率 {(oof[va].argmax(1) == yn[va]).mean():.3f}，"
              f"累計 {time.time() - start:.0f} 秒", flush=True)

    pred, truth = oof.argmax(1), yn == 1
    hit = pred == 1
    cv = {"張數": int(len(yn)), "正確率": float((pred == yn).mean()),
          "四元素_判對": int((truth & hit).sum()), "四元素_判為": int(hit.sum()), "四元素_實際": int(truth.sum())}
    print("交叉驗證（第三冊訓練用的兩部譜）：", cv)
    json.dump(cv, open(REPO / "results/第三冊交叉驗證.json", "w"), ensure_ascii=False, indent=1)

    # 測試集用 5 個模型的平均判定；訓練集那兩部譜用交叉驗證的判定（沒看過該張字的模型）
    oof_of = {r["輸出檔名"]: oof[i] for i, r in enumerate(train)}
    keys = list(sample[0].keys())
    with (REPO / "results/第三冊抽樣_新模型.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        for i, r in enumerate(sample):
            p = oof_of.get(r["輸出檔名"], ens[i])  # 切錯、看不清楚和測試集的字都沒參加訓練，用 5 個模型平均
            wr.writerow({**r, "判定": "4種元素" if p.argmax() == 1 else ("5種元素" if p.argmax() == 2 else "其他"),
                         "四元素機率": f"{p[1]:.3f}"})
    print("已存", REPO / "results/第三冊抽樣_新模型.csv")


if __name__ == "__main__":
    main()
