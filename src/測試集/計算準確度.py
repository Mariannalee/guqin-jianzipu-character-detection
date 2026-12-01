#!/usr/bin/env python3
"""用人工標註算出模型在第三冊各部譜上的準確度。

讀 抽樣.csv（模型判定、區間）和 標註頁面匯出的 第三冊測試集標註結果.json。
因為抽樣時每個信心區間抽一樣多張，模型沒把握的字被抽得比較多，所以每張字用
「區間總張數 / 區間抽出張數」加權，算出來的才是全書的比例。括號裡是 95% 信賴區間
（在每個區間內重抽 2,000 次）。

用法：python src/測試集/計算準確度.py [結果.json] [--sample results/第三冊抽樣_新模型.csv] \
        [--books 步虛僊琴譜,杏莊太音續譜] [--out 準確度.md]
預設讀 labels/第三冊測試集標註結果.json 和 labels/第三冊抽樣.csv（重訓前的模型判定）。
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAMES = {"P": "四元素", "F": "五元素以上", "N": "不是四元素", "S": "切錯", "U": "看不清楚"}


def metrics(items):
    """items: (權重, 模型判為四元素?, 人工標註)。"""
    def ratio(num, den):
        a = sum(w for w, p, l in items if num(p, l))
        b = sum(w for w, p, l in items if den(p, l))
        return a / b if b else float("nan")
    clean = lambda l: l in "PFN"
    return {
        "切錯比例": ratio(lambda p, l: l == "S", lambda p, l: True),
        "看不清楚比例": ratio(lambda p, l: l == "U", lambda p, l: True),
        "正確率": ratio(lambda p, l: clean(l) and p == (l == "P"), lambda p, l: clean(l)),
        "召回率": ratio(lambda p, l: p and l == "P", lambda p, l: l == "P"),
        "精確率": ratio(lambda p, l: p and l == "P", lambda p, l: p and clean(l)),
        "4種元素資料夾裡真的是完整四元素字的比例": ratio(lambda p, l: p and l == "P", lambda p, l: p),
        "4種元素資料夾裡混入五元素的比例": ratio(lambda p, l: p and l == "F", lambda p, l: p),
    }


def bootstrap(rows, n=2000, seed=0):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in rows:
        strata[r["區間"]].append(r)
    runs = defaultdict(list)
    for _ in range(n):
        sample = [rng.choice(s) for s in strata.values() for _ in s]
        for k, v in metrics([x["item"] for x in sample]).items():
            if v == v:
                runs[k].append(v)
    return {k: (sorted(v)[int(.025 * len(v))], sorted(v)[int(.975 * len(v)) - 1]) for k, v in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", nargs="?", default=str(REPO / "labels/第三冊測試集標註結果.json"))
    ap.add_argument("--sample", default=str(REPO / "labels/第三冊抽樣.csv"),
                    help="模型判定來自哪個檔（labels/第三冊抽樣.csv＝重訓前，results/第三冊抽樣_新模型.csv＝重訓後）")
    ap.add_argument("--books", default="", help="只算這幾部譜，逗號分隔")
    ap.add_argument("--out", default="準確度.md")
    args = ap.parse_args()
    result = Path(args.result)
    books_only = set(filter(None, args.books.split(",")))
    data = json.loads(result.read_text(encoding="utf-8"))
    labels = data.get("標註", data)
    rows = []
    for r in csv.DictReader(Path(args.sample).open(encoding="utf-8-sig")):
        if books_only and r["批次"] not in books_only:
            continue
        lab = labels.get(r["輸出檔名"])
        if lab:
            w = int(r["區間總張數"]) / int(r["區間抽出張數"])
            rows.append({**r, "item": (w, r["判定"] == "4種元素", lab)})

    lines = [f"# 第三冊測試集準確度\n\n標註檔：`{result.name}`，模型判定：`{Path(args.sample).name}`，已標 {len(rows)} 張。"
             "比例都已依信心區間加權，代表全書；括號是 95% 信賴區間。\n"]
    books = list(dict.fromkeys(r["批次"] for r in rows))
    for book in books + ["全部"]:
        sub = [r for r in rows if book == "全部" or r["批次"] == book]
        m, ci = metrics([r["item"] for r in sub]), bootstrap(sub)
        count = defaultdict(int)
        for r in sub:
            count[r["item"][2]] += 1
        lines.append(f"## {book}（{len(sub)} 張：" + "、".join(f"{NAMES[k]} {count[k]}" for k in NAMES) + "）\n")
        lines.append("| 指標 | 數值 |\n|---|---|")
        for k, v in m.items():
            lo, hi = ci.get(k, (float("nan"),) * 2)
            lines.append(f"| {k} | {v:.1%}（{lo:.1%}–{hi:.1%}） |")
        lines.append("")
    lines.append("正確率、召回率、精確率只算人工判為四元素、五元素以上、不是四元素的字（排除切錯和看不清楚）。"
                 "「4種元素資料夾裡……」兩行把切錯和看不清楚也算進去，代表實際輸出的品質。")
    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n已存", out)


if __name__ == "__main__":
    main()
