#!/usr/bin/env python3
"""切割完成後的檢查：各部譜的統計、可疑的譜、隨機抽查用的總覽圖。

輸出到 <--out>/抽查/：
  各譜統計.csv          每部譜的頁數、字框數、四元素字數、低信心張數
  可疑的譜.csv          字框太少、或寬框佔比太高（多半是找欄失敗）的譜
  低信心四元素.csv      判為四元素但模型信心低於 0.6 的字圖
  四元素抽查_譜名.jpg    每部譜隨機抽 64 張四元素字
  非四元素抽查_譜名.jpg  每部譜隨機抽 64 張「大小像一般字、但判為不是四元素」的字（看有沒有漏掉）

用法：python src/抽查與統計.py --out output/第一冊
（--out 是 判定四元素.py 的 --out；字圖要在 <--out>/_暫存/字圖）
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = TILES = CHECK = None   # 由 set_out() 依參數設定


def set_out(out: Path):
    global OUT, TILES, CHECK
    OUT, TILES, CHECK = out, out / "_暫存/字圖", out / "抽查"


def sheet(rows, path, font):
    im = Image.new("RGB", (8 * 150, 8 * 168), "white")
    d = ImageDraw.Draw(im)
    for i, r in enumerate(rows):
        rr, c = divmod(i, 8)
        g = Image.open(TILES / r["檔名"]).convert("RGB").resize((144, 144))
        im.paste(g, (c * 150 + 3, rr * 168 + 18))
        d.text((c * 150 + 4, rr * 168 + 2), f'{i} {r["檔名"][:-4]} {r["四元素機率"]}', fill=(200, 0, 0), font=font)
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    set_out(ap.parse_args().out.resolve())
    rows = list(csv.DictReader(open(OUT / "全部字框清單.csv", encoding="utf-8-sig")))
    CHECK.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)   # macOS
    except OSError:
        font = ImageFont.load_default()
    batches = defaultdict(list)
    for r in rows:
        r["w"] = int(r["x1"]) - int(r["x0"]) - 8
        r["h"] = int(r["y1"]) - int(r["y0"]) - 8
        batches[r["批次"]].append(r)

    stats, suspicious, low = [], [], []
    random.seed(7)
    for name, rs in batches.items():
        four = [r for r in rs if r["判定"] == "4種元素"]
        weak = [r for r in four if float(r["模型信心"]) < .6]
        low += weak
        pages = {r["PDF頁碼"] for r in rs}
        panels = defaultdict(list)
        for r in rs:
            panels[(int(r["PDF頁碼"]), int(r["張"]))].append(r)
        stats.append([name, len(pages), len(panels), len(rs), len(four), f"{len(four) / len(rs):.1%}", len(weak)])
        ref = float(np.percentile([r["w"] for r in rs], 75))
        for (page, sh), v in sorted(panels.items()):
            area = sum(r["w"] * r["h"] for r in v)
            wide = sum(r["w"] * r["h"] for r in v if r["w"] > ref * 1.7) / max(area, 1)
            if len(v) < 40 or wide > .15:
                suspicious.append([name, page, sh, len(v), f"{wide:.2f}"])
        sheet(random.sample(four, min(64, len(four))), CHECK / f"四元素抽查_{name}.jpg", font)
        # 大小像一般字、但沒被判為四元素的字
        hw = float(np.percentile([r["w"] for r in four], 25)) if four else ref
        hh = float(np.percentile([r["h"] for r in four], 25)) if four else ref
        full = [r for r in rs if r["判定"] != "4種元素" and r["w"] >= hw and r["h"] >= hh]
        sheet(random.sample(full, min(64, len(full))), CHECK / f"非四元素抽查_{name}.jpg", font)

    with open(CHECK / "各譜統計.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["譜名", "頁數", "譜張數", "字框數", "四元素字數", "四元素比例", "信心低於0.6"])
        w.writerows(stats)
        w.writerow(["合計", sum(s[1] for s in stats), sum(s[2] for s in stats), sum(s[3] for s in stats),
                    sum(s[4] for s in stats), "", sum(s[6] for s in stats)])
    with open(CHECK / "可疑的譜.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["譜名", "PDF頁碼", "張", "字框數", "寬框面積比例"])
        w.writerows(suspicious)
    with open(CHECK / "低信心四元素.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["檔名", "譜名", "模型信心"])
        w.writerows([r["檔名"], r["批次"], r["模型信心"]] for r in low)
    for s in stats:
        print(*s)
    print("合計 字框", sum(s[3] for s in stats), "四元素", sum(s[4] for s in stats), "低信心", len(low))
    print("可疑的譜", len(suspicious), suspicious[:30])


if __name__ == "__main__":
    main()
