#!/usr/bin/env python3
"""把整本 PDF 的指定頁面切成一個一個字圖（160×160）。

每頁的流程：
  1. PDF 頁轉成影像，把灰色的紙底調成白色
  2. 找出上、下兩張譜的外框
  3. 用古琴字框偵測模型（PP-OCRv5 微調版）預測字框——只當作輔助提示
  4. 依墨跡切字（墨跡切字.py）：找欄 → 找欄內的空白 → 決定哪些空白是字的分界
  5. 欄由右到左、欄內由上到下編號
  6. 每個框裁下來，等比縮放後置中到 160×160 白底圖

共用函式（譜框、裁切）在 譜面工具.py。

字框不直接採用偵測模型的預測：模型是用《五知齋琴譜》訓練的，在明代刻本上會把兩個字
框在一起、框不完整或漏字（見 墨跡切字.py 的說明）。

需要：
  - 有 PaddleOCR 的 Python 環境，以及 PaddleOCR 原始碼（用它的 tools/infer_det.py）
  - 偵測模型權重 models/偵測/best_accuracy.pdparams（從 GitHub Release 下載）

用法：
  python src/切割整本PDF.py --pdf 琴曲集成第一冊.pdf --pages 170-241 --tag 神奇秘譜 \
      --paddleocr ~/PaddleOCR --work output/第一冊/_暫存
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import 墨跡切字 as inkseg  # noqa: E402
import 譜面工具 as helper  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

model_cut = helper   # contour_panels、make_tile、parse_pages 也在 譜面工具.py
CONFIG = REPO / "configs/guqin_PP-OCRv5_mobile_det.yml"
WEIGHTS = REPO / "models/偵測/best_accuracy"
PAD = 8   # 譜框外留的邊


def good_panels(panels, shape):
    """只留下大小像一張譜的框（寬超過半頁、高在頁高的 20%～50%）。"""
    h, w = shape[:2]
    return [p for p in panels if (p[2] - p[0]) > w * .5 and h * .20 < (p[3] - p[1]) < h * .50]


def projection_panels(rgb):
    """用墨跡分布找譜框：不依賴框線是否完整。

    先看每一直行有多少墨，取最長的一段當作譜的左右範圍（頁邊的譜名、頁碼和譜
    之間隔著空白，會被排除）；再看這個範圍內每一橫列有多少墨，上下兩張譜之間
    的空白會把墨跡分成兩段。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = cv2.morphologyEx((gray < 160).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    h, w = ink.shape

    def segments(active, max_gap, min_len):
        merged = []
        for a, b in helper.runs(active, 1):
            if merged and a - merged[-1][1] < max_gap:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        return [s for s in merged if s[1] - s[0] >= min_len]

    xs = segments(ink.sum(axis=0) > h * .01, w * .02, w * .5)
    if not xs:
        return []
    x0, x1 = max(xs, key=lambda s: s[1] - s[0])
    rows = ink[:, x0:x1].sum(axis=1)
    ys = segments(rows > (x1 - x0) * .01, h * .008, h * .2)
    if len(ys) == 1 and ys[0][1] - ys[0][0] > h * .6:
        # 兩張譜中間的空白有雜點而連在一起：在中段墨最少的地方切開
        a, b = ys[0]
        lo, hi = a + (b - a) * 2 // 5, a + (b - a) * 3 // 5
        smooth = np.convolve(rows, np.ones(15) / 15, mode="same")
        cut = lo + int(np.argmin(smooth[lo:hi]))
        ys = [(a, cut - 4), (cut + 4, b)]
    return [(x0, a, x1, b) for a, b in ys][:2]


def whiten(rgb):
    """把紙的底色調成純白。

    這份掃描的紙底是淺灰（約 238），而兩個模型訓練時看的字圖是純白底。
    做法：取亮部像素的中位數當作紙色，把整張圖等比例調亮，讓紙色變成 255。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paper = float(np.median(gray[gray > 128])) if (gray > 128).any() else 255.0
    scale = 255.0 / max(1.0, paper * .97)
    return np.clip(rgb.astype(np.float32) * scale, 0, 255).astype(np.uint8)


def find_page_panels(rgb):
    """回傳 [(第幾張, (x0, y0, x1, y1)), ...]；找不到就回傳空串列。"""
    h = rgb.shape[0]
    best = []
    for finder in (projection_panels, helper.find_panels, model_cut.contour_panels):
        panels = good_panels(finder(rgb), rgb.shape)
        if len(panels) == 2:
            best = panels
            break
        if len(panels) > len(best):
            best = panels
    best = sorted(best, key=lambda p: p[1])
    if len(best) == 2:
        return list(enumerate(best, 1))
    # 只找到一張：依它在頁面上半或下半決定是第 1 張還是第 2 張
    return [(1 if (p[1] + p[3]) / 2 < h / 2 else 2, p) for p in best]


def cut_and_write(args, run, tiles_dir, prediction, offsets, skipped, n_pages):
    """第 4～6 步，並寫出 字框.csv、跳過頁面.csv。"""
    # 4、5、6：依墨跡切字（模型的框只當提示）、編號、裁切
    rows = []
    for line in prediction.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        path_text, payload = line.split("\t", 1)
        image_path = Path(path_text)
        page_no, sheet = map(int, image_path.stem.split("-"))
        image = cv2.imread(str(run / "_input_panels" / image_path.name))
        hints = []
        for item in json.loads(payload):
            points = np.asarray(item["points"])
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                hints.append(tuple(map(int, (x0, y0, x1, y1))))
        glyphs = inkseg.segment_panel(image, hints)
        ox, oy = offsets[(page_no, sheet)]
        for number, g in enumerate(glyphs, 1):
            box = helper.Box(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0, panel=0, column=g.column - 1)
            filename = f"{page_no:03d}-{sheet}-{number:03d}.png"
            # 裁切範圍內鄰字的筆畫和格線先塗白，裁完再還原
            X0, Y0 = max(0, g.x0 - inkseg.PAD), max(0, g.y0 - inkseg.PAD)
            region = image[Y0:Y0 + g.erase.shape[0], X0:X0 + g.erase.shape[1]]
            saved = region.copy()
            region[g.erase] = 255
            tile, (x0, y0, x1, y1) = model_cut.make_tile(image, box)
            region[:] = saved
            cv2.imwrite(str(tiles_dir / filename), tile)
            rows.append([filename, args.tag, page_no, sheet, number, box.column + 1,
                         x0, y0, x1, y1, ox, oy, args.dpi])

    rows.sort(key=lambda r: (r[2], r[3], r[4]))
    with (run / "字框.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["檔名", "批次", "PDF頁碼", "張", "字序", "欄", "x0", "y0", "x1", "y1",
                         "譜框左上x", "譜框左上y", "dpi"])
        writer.writerows(rows)
    with (run / "跳過頁面.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["PDF頁碼", "原因"])
        writer.writerows(skipped)
    print(f"完成 {args.tag}：{n_pages} 頁，{len(offsets)} 張譜，{len(rows)} 個字框；"
          f"有狀況的頁 {len(skipped)}")


def redo_cutting(args, run, tiles_dir) -> int:
    """沿用舊批次的譜框影像、偵測結果和譜框位置，只重做切字（第 4～6 步）。"""
    old = args.reuse
    shutil.copytree(old / "_input_panels", run / "_input_panels")
    for name in ("_model_prediction.txt", "det_config.yml"):
        shutil.copy2(old / name, run / name)
    offsets = {}
    with (old / "字框.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            offsets[(int(r["PDF頁碼"]), int(r["張"]))] = (int(r["譜框左上x"]), int(r["譜框左上y"]))
    with (old / "跳過頁面.csv").open(encoding="utf-8-sig", newline="") as f:
        skipped = [list(r.values()) for r in csv.DictReader(f)]
    for path in (run / "_input_panels").glob("*.jpg"):      # 沒切出字的譜（例如空白頁）
        page_no, sheet = map(int, path.stem.split("-"))
        offsets.setdefault((page_no, sheet), (0, 0))
    cut_and_write(args, run, tiles_dir, run / "_model_prediction.txt", offsets, skipped,
                  len({p for p, _ in offsets}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="把整本 PDF 的指定頁面切成字圖")
    ap.add_argument("--pdf", type=Path, help="PDF 檔（用 --reuse 時不需要）")
    ap.add_argument("--pages", help="PDF 頁碼，例：170-241 或 78,79,80（用 --reuse 時不需要）")
    ap.add_argument("--tag", required=True, help="這一批的名稱（通常是譜名）")
    ap.add_argument("--work", type=Path, required=True, help="中間檔資料夾，例如 output/第一冊/_暫存")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--limit", type=int, default=1280,
                    help="送進偵測模型前的影像長邊上限（試過 800～1792，1280 最好）")
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="偵測模型權重（不含 .pdparams 副檔名）")
    ap.add_argument("--paddleocr", type=Path, help="PaddleOCR 原始碼資料夾（用 --reuse 時不需要）")
    ap.add_argument("--paddle-python", default=sys.executable, help="有 PaddleOCR 的 Python，預設是目前這個")
    ap.add_argument("--reuse", type=Path,
                    help="沿用另一個批次資料夾的譜框影像和偵測結果，只重做第 4～6 步（改了切字規則時用）")
    args = ap.parse_args()

    run = args.work / "批次" / args.tag
    if run.exists() and any(run.iterdir()):
        ap.error(f"這一批已經存在，為避免覆蓋請換 --tag：{run}")
    tiles_dir = args.work / "字圖"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse:
        return redo_cutting(args, run, tiles_dir)
    if args.pdf is None or args.pages is None:
        ap.error("要指定 --pdf 和 --pages")
    panels_dir = run / "_input_panels"
    panels_dir.mkdir(parents=True)

    doc = pymupdf.open(args.pdf)
    pages = model_cut.parse_pages(args.pages, len(doc))

    # 1、2：轉影像、找譜框
    offsets, skipped = {}, []
    for page_no in pages:
        rgb = whiten(helper.render_rgb(doc[page_no - 1], args.dpi))
        found = find_page_panels(rgb)
        if not found:
            skipped.append([page_no, "找不到譜框"])
            continue
        if len(found) == 1:
            skipped.append([page_no, f"只找到第 {found[0][0]} 張譜"])
        for sheet, (x0, y0, x1, y1) in found:
            ox, oy = max(0, x0 - PAD), max(0, y0 - PAD)
            crop = rgb[oy:min(rgb.shape[0], y1 + PAD), ox:min(rgb.shape[1], x1 + PAD)]
            cv2.imwrite(str(panels_dir / f"{page_no}-{sheet}.jpg"),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            offsets[(page_no, sheet)] = (ox, oy)

    # 3：字框偵測（設定檔只改影像邊長上限）
    config = run / "det_config.yml"
    text = CONFIG.read_text(encoding="utf-8")
    assert "limit_side_len: 1280" in text
    config.write_text(text.replace("limit_side_len: 1280", f"limit_side_len: {args.limit}"), encoding="utf-8")
    prediction = run / "_model_prediction.txt"
    if args.paddleocr is None:
        ap.error("要指定 --paddleocr（PaddleOCR 原始碼資料夾）")
    subprocess.run([
        str(args.paddle_python), "tools/infer_det.py", "-c", str(config.resolve()), "-o",
        f"Global.infer_img={panels_dir.resolve()}",
        f"Global.checkpoints={args.weights.resolve()}",
        f"Global.save_res_path={prediction.resolve()}",
    ], cwd=args.paddleocr, check=True)

    cut_and_write(args, run, tiles_dir, prediction, offsets, skipped, len(pages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
