#!/usr/bin/env python3
"""從第三冊抽出要人工標註的字，做成標註頁面要用的檔案。

每部譜抽 PER_BOOK 張，依模型給的「四元素機率」分成 6 個區間，每個區間抽一樣多張，
這樣模型很有把握和沒把握的字都會被抽到。每張字記下它所在區間的總張數，
之後算準確度時用這個數字加權，還原成全書的比例（計算準確度.py）。

產出（放在 --dest，預設是 --root/測試集標註）：
  標註.html             標註頁面（從這個資料夾複製過去），用瀏覽器打開就能標
  字圖/<輸出檔名>        160×160 字圖（和 4種元素/ 裡的圖相同）
  上下文/<輸出檔名>.jpg  這個字在譜上的位置（紅框），上下各多看兩三個字
  抽樣.csv              每張字的來源、區間、區間總張數，以及模型的判定（標註時不顯示）
  清單.js               標註頁面讀的清單（只有檔名和譜名，沒有模型判定）

用法：python src/測試集/抽樣.py --root output/第三冊
（--root 是 判定四元素.py 的 --out，要有 全部字框清單.csv 和 _暫存/）
"""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2

SRC = Path(__file__).resolve().parent
ROOT = HERE = None   # 由 main() 依參數設定
PER_BOOK = 300
EDGES = [0, .05, .25, .5, .75, .95, 1.0001]
SEED = 20261118


def bin_of(p):
    for i in range(len(EDGES) - 1):
        if EDGES[i] <= p < EDGES[i + 1]:
            return i
    raise ValueError(p)


def allocate(sizes, total):
    """每個區間分一樣多；區間不夠的，把剩下的名額平分給其他區間。"""
    take = [0] * len(sizes)
    left = total
    open_bins = [i for i, s in enumerate(sizes) if s > 0]
    while left > 0 and open_bins:
        share = max(1, left // len(open_bins))
        for i in list(open_bins):
            add = min(share, sizes[i] - take[i], left)
            take[i] += add
            left -= add
            if take[i] == sizes[i]:
                open_bins.remove(i)
            if left == 0:
                break
    return take


def context(row):
    panel = cv2.imread(str(ROOT / "_暫存/批次" / row["批次"] / "_input_panels" / f'{int(row["PDF頁碼"])}-{row["張"]}.jpg'))
    x0, y0, x1, y1 = (int(row[k]) for k in ("x0", "y0", "x1", "y1"))
    w, h = x1 - x0, y1 - y0
    H, W = panel.shape[:2]
    cx0, cx1 = max(0, x0 - w), min(W, x1 + w)
    cy0, cy1 = max(0, y0 - int(2.5 * h)), min(H, y1 + int(2.5 * h))
    crop = panel[cy0:cy1, cx0:cx1].copy()
    cv2.rectangle(crop, (x0 - cx0 - 3, y0 - cy0 - 3), (x1 - cx0 + 3, y1 - cy0 + 3), (0, 0, 230), 2)
    scale = 420 / crop.shape[0]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main():
    global ROOT, HERE
    ap = argparse.ArgumentParser(description="抽出要人工標註的字")
    ap.add_argument("--root", type=Path, required=True, help="判定四元素.py 的輸出資料夾")
    ap.add_argument("--dest", type=Path, help="抽樣結果放哪裡，預設 --root/測試集標註")
    args = ap.parse_args()
    ROOT = args.root
    HERE = args.dest or ROOT / "測試集標註"
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "標註.html", HERE / "標註.html")
    rows = list(csv.DictReader((ROOT / "全部字框清單.csv").open(encoding="utf-8-sig")))
    rng = random.Random(SEED)
    picked = []
    for book in dict.fromkeys(r["批次"] for r in rows):
        bins = [[] for _ in EDGES[:-1]]
        for r in rows:
            if r["批次"] == book:
                bins[bin_of(float(r["四元素機率"]))].append(r)
        take = allocate([len(b) for b in bins], PER_BOOK)
        for i, (b, k) in enumerate(zip(bins, take)):
            for r in rng.sample(b, k):
                picked.append({**r, "區間": f"{EDGES[i]:.2f}–{min(EDGES[i + 1], 1):.2f}",
                               "區間總張數": len(b), "區間抽出張數": k})
        print(book, "各區間總數", [len(b) for b in bins], "抽出", take)

    for d in ("字圖", "上下文"):
        (HERE / d).mkdir(exist_ok=True)
    for r in picked:
        shutil.copy(ROOT / "_暫存/字圖" / r["檔名"], HERE / "字圖" / r["輸出檔名"])
        cv2.imwrite(str(HERE / "上下文" / (r["輸出檔名"] + ".jpg")), context(r), [cv2.IMWRITE_JPEG_QUALITY, 88])

    keys = ["輸出檔名", "批次", "PDF頁碼", "張", "字序", "x0", "y0", "x1", "y1",
            "區間", "區間總張數", "區間抽出張數", "判定", "四元素機率"]
    with (HERE / "抽樣.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)

    order = picked[:]
    rng.shuffle(order)  # 各部譜、各區間打散，標註時看不出模型的判斷
    items = [{"f": r["輸出檔名"], "b": r["批次"]} for r in order]
    (HERE / "清單.js").write_text("const ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\n", encoding="utf-8")
    print("共", len(picked), "張")


if __name__ == "__main__":
    main()
