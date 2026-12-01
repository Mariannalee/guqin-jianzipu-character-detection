#!/usr/bin/env python3
"""判定每張字圖是不是四元素字，把四元素字挑出來。

輸出檔名：譜名_PDF頁碼-張-字序.png，張為 01（上面那張譜）或 02（下面那張），
例如 神奇秘譜_200-01-035.png。加 --prefix 時檔名前面再加上前綴，例如
--prefix 琴曲集成3 → 琴曲集成3_西麓堂琴統_100-01-035.png。
清單裡的「檔名」欄是 _暫存/字圖 裡的暫存檔名。

判定規則：三類模型（其他／四元素／含氵五元素，5 個 ResNet18 的機率取平均），
機率最高的是「四元素」就是四元素字。

  --models 指定用哪一組三類模型（models/ 底下的資料夾，從 GitHub Release 下載）：
    models/第一冊  第一冊標註微調（預設；第一冊、第三冊公布的結果都是這一組）
    models/第三冊  第三冊人工標註微調（四元素定義較嚴格，在第三冊測試集上精確率較高）
    models/原始    只用《五知齋琴譜》訓練的原始模型

用法（要用有 PyTorch 的環境執行）：
  python src/判定四元素.py --work output/第一冊/_暫存 --out output/第一冊
  第三冊：python src/判定四元素.py --work output/第三冊/_暫存 --out output/第三冊 --prefix 琴曲集成3
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
NAME = {"4": "4種元素", "5": "5種元素", "N": "其他"}
REVIEW = 0.25   # 待複查的四元素機率下限
SHEET = {"1": "01", "2": "02"}   # 01＝PDF 這一頁上面那張譜，02＝下面那張


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(512, len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(DEV)


def load_image(path):
    """灰階、補白成正方形、縮放到 160×160（切出來的字圖本來就是 160×160）。"""
    im = Image.open(path).convert("L")
    if im.size != (160, 160):
        side = max(im.size)
        bg = Image.new("L", (side, side), 255)
        bg.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
        im = bg.resize((160, 160), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def run(models, arr):
    """每個模型的 softmax 機率取平均。"""
    out = np.zeros((len(arr), models[0].fc.out_features), np.float32)
    with torch.no_grad():
        for b in range(0, len(arr), 256):
            x = torch.from_numpy(arr[b:b + 256]).float().div(255).unsqueeze(1)
            x = ((x - 0.45) / 0.225).repeat(1, 3, 1, 1).to(DEV)   # 與訓練時相同的前處理
            for m in models:
                out[b:b + 256] += torch.softmax(m(x), 1).cpu().numpy() / len(models)
    return out


def output_name(r, prefix: str = "") -> str:
    """輸出檔名：[前綴_]譜名_PDF頁碼-張-字序.png，例如 神奇秘譜_200-01-035.png。"""
    head = f"{prefix}_" if prefix else ""
    return f'{head}{r["批次"]}_{int(r["PDF頁碼"]):03d}-{SHEET[r["張"]]}-{int(r["字序"]):03d}.png'


def classify_files(paths: list[Path], model_dir: Path, batch: int = 2048):
    """回傳 (類別代號, 信心, 四元素機率) 的串列，順序與 paths 相同。"""
    names = sorted(model_dir.glob("*_fold*.pt"))
    if len(names) != 5:
        raise SystemExit(f"{model_dir} 裡應該有 5 個 *_fold0～4.pt，找到 {len(names)} 個（模型請從 GitHub Release 下載）")
    print("三類模型：", ", ".join(n.name for n in names))
    m3 = [load_model(n) for n in names]
    result = []
    for start in range(0, len(paths), batch):
        with ThreadPoolExecutor(8) as pool:
            arr = np.stack(list(pool.map(lambda p: load_image(str(p)), paths[start:start + batch])))
        p3 = run(m3, arr)      # 欄位：其他、四元素、含氵五元素
        for i in range(len(arr)):
            a = int(p3[i].argmax())
            c = {0: "N", 1: "4", 2: "5"}[a]
            result.append((c, float(p3[i, a]), float(p3[i, 1])))
        print(f"  已判定 {min(start + batch, len(paths))}/{len(paths)}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="判定元素數並挑出四元素字")
    ap.add_argument("--work", type=Path, required=True, help="切割整本PDF.py 的 --work 資料夾")
    ap.add_argument("--out", type=Path, required=True, help="輸出資料夾")
    ap.add_argument("--models", type=Path, default=REPO / "models/第一冊", help="三類模型資料夾")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--prefix", default="", help="輸出檔名的前綴，例如 琴曲集成3")
    args = ap.parse_args()

    rows = []
    for path in sorted((args.work / "批次").glob("*/字框.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                r["_run"] = path.parent
                rows.append(r)
    if not rows:
        ap.error(f"找不到任何 字框.csv：{args.work}")
    rows.sort(key=lambda r: (int(r["PDF頁碼"]), int(r["張"]), int(r["字序"])))
    tiles = args.work / "字圖"
    print(f"共 {len(rows)} 張字圖，裝置：{DEV}")
    for r, (c, conf, p4) in zip(rows, classify_files([tiles / r["檔名"] for r in rows], args.models)):
        r["判定"], r["模型信心"], r["四元素機率"] = NAME[c], f"{conf:.3f}", f"{p4:.3f}"

    args.out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["輸出檔名"] = output_name(r, args.prefix)
        r["上下"] = "上" if r["張"] == "1" else "下"
    cols = ["輸出檔名", "批次", "PDF頁碼", "張", "上下", "字序", "欄", "x0", "y0", "x1", "y1",
            "譜框左上x", "譜框左上y", "dpi", "判定", "模型信心", "四元素機率", "檔名"]
    with (args.out / "全部字框清單.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    four = [r for r in rows if r["判定"] == "4種元素"]
    folder = args.out / "4種元素"
    folder.mkdir(exist_ok=True)
    for r in four:
        shutil.copy2(tiles / r["檔名"], folder / r["輸出檔名"])
    with (args.out / "四元素清單.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(four)

    # 待複查：沒有判為四元素，但四元素機率不低（REVIEW 以上）。第二輪標註發現這個區間
    # 裡有不少其實是四元素字，模型偏保守，所以另外放出來給人看。
    review = [r for r in rows if r["判定"] != "4種元素" and float(r["四元素機率"]) >= REVIEW]
    review.sort(key=lambda r: -float(r["四元素機率"]))
    rfolder = args.out / "待複查_可能是四元素"
    if rfolder.exists():
        shutil.rmtree(rfolder)
    rfolder.mkdir()
    for r in review:
        shutil.copy2(tiles / r["檔名"], rfolder / r["輸出檔名"])
    with (args.out / "待複查清單.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(review)

    if not args.no_preview:  # 畫框預覽：四元素綠色粗框、待複查橘框、其他藍色細框
        prev = args.out / "畫框預覽"
        prev.mkdir(exist_ok=True)
        groups = defaultdict(list)
        for r in rows:
            groups[(r["_run"], int(r["PDF頁碼"]), int(r["張"]))].append(r)
        for (run, page, sheet), rs in groups.items():
            im = Image.open(run / "_input_panels" / f"{page}-{sheet}.jpg").convert("RGB")
            d = ImageDraw.Draw(im)
            for r in rs:      # 先畫其他字（藍色細框），再畫待複查（橘框）、四元素字（綠色粗框）蓋在上面
                if r["判定"] != "4種元素":
                    d.rectangle([int(r[k]) for k in ("x0", "y0", "x1", "y1")], outline=(70, 120, 255), width=2)
            for r in rs:
                if r["判定"] != "4種元素" and float(r["四元素機率"]) >= REVIEW:
                    d.rectangle([int(r[k]) for k in ("x0", "y0", "x1", "y1")], outline=(255, 140, 0), width=4)
            for r in rs:
                if r["判定"] == "4種元素":
                    d.rectangle([int(r[k]) for k in ("x0", "y0", "x1", "y1")], outline=(0, 170, 0), width=5)
            head = f"{args.prefix}_" if args.prefix else ""
            im.save(prev / f'{head}{rs[0]["批次"]}_{page:03d}-{sheet:02d}_preview.jpg', quality=85)

    count = defaultdict(int)
    for r in rows:
        count[r["判定"]] += 1
    print("各類張數：", dict(sorted(count.items())))
    print(f"四元素字 {len(four)} 張 → {folder}")
    print(f"待複查 {len(review)} 張 → {rfolder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
