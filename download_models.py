#!/usr/bin/env python3
"""從 GitHub Release 下載模型，解壓到 models/。

  models/第一冊/  第一冊標註微調的三類模型（判定四元素.py 預設用這組）
  models/第三冊/  第三冊人工標註微調的三類模型
  models/原始/    只用《五知齋琴譜》訓練的三類模型（重訓時的起點）
  models/偵測/    PP-OCRv5 字框偵測模型（切字用）

用法：python download_models.py [vol1 vol3 base detector]（不指定就全部下載）
"""
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/Mariannalee/guqin-jianzipu-character-detection/releases/download/v1.0/{}"
ASSETS = {"vol1": "models-vol1.zip", "vol3": "models-vol3.zip",
          "base": "models-base.zip", "detector": "models-detector.zip"}
DEST = Path(__file__).resolve().parent / "models"


def main():
    names = sys.argv[1:] or list(ASSETS)
    for n in names:
        if n not in ASSETS:
            sys.exit(f"不認得 {n}，可用：{', '.join(ASSETS)}")
    DEST.mkdir(exist_ok=True)
    for n in names:
        url = URL.format(ASSETS[n])
        print("下載", url, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ASSETS[n]
            urllib.request.urlretrieve(url, path)
            with zipfile.ZipFile(path) as z:
                z.extractall(DEST)
                print("  解壓", len(z.namelist()), "個檔案到", DEST)


if __name__ == "__main__":
    main()
