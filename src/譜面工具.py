"""切割整本PDF.py 用到的共用函式。

原本分散在專題的兩支程式裡（`依順序命名PDF切割_新版.py`、`模型切割指定PDF頁面.py`），
這裡只抄出需要的部分，內容沒有改。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    panel: int = -1
    column: int = -1

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


def parse_pages(value: str, total: int) -> list[int]:
    """「170-241」或「78,79,80」→ 頁碼串列（從 1 起算）。"""
    result = []
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            result.extend(range(a, b + 1))
        else:
            result.append(int(part))
    result = sorted(set(result))
    if not result or result[0] < 1 or result[-1] > total:
        raise SystemExit(f"頁碼超出範圍，PDF 共 {total} 頁")
    return result


def render_rgb(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return rgb.copy()


def gray_ink(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 51, 18)


def runs(values: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    """連續為真的區段 [(起, 迄), ...]，長度不到 minimum 的不要。"""
    points = np.flatnonzero(values)
    if not len(points):
        return []
    groups = np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
    return [(int(g[0]), int(g[-1] + 1)) for g in groups if len(g) >= minimum]


def find_panels(original_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """用長的水平框線找上、下兩張譜（備用方法之一）。"""
    ink = gray_ink(original_rgb)
    h, w = ink.shape
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, w // 7), 3)),
    )
    active = (horizontal > 0).sum(axis=1) > w * .38
    rr = runs(active, 2)
    merged: list[tuple[int, int]] = []
    for a, b in rr:
        if merged and a - merged[-1][1] < h * .012:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    panels = []
    for top, bottom in zip(merged[::2], merged[1::2]):
        y1, y2 = top[0], bottom[1]
        if y2 - y1 < h * .20:
            continue
        rows = horizontal[max(0, top[0]-4):min(h, bottom[1]+4)]
        xs = np.flatnonzero((rows > 0).any(axis=0))
        if len(xs):
            panels.append((int(xs[0]), y1, int(xs[-1] + 1), y2))
    # 某些掃描頁的下框底線太淡，只能看見「上框」；以第一張譜的高度推算第二張譜範圍。
    if len(panels) == 1 and len(merged) in (2, 3):
        first = panels[0]
        second_top = merged[-1][0]
        panel_height = first[3] - first[1]
        second_bottom = min(h, second_top + panel_height)
        rows = horizontal[max(0, second_top-5):min(h, merged[-1][1]+6)]
        xs = np.flatnonzero((rows > 0).any(axis=0))
        if len(xs) and second_bottom - second_top > h * .20:
            panels.append((int(xs[0]), second_top, int(xs[-1] + 1), second_bottom))
    return panels[:2]


def contour_panels(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """格線斷裂時的備用譜框偵測：找很大的外輪廓。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    candidates = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw > w * .70 and bh > h * .30:
            candidates.append((x, y, x + bw, y + bh))
    candidates.sort(key=lambda b: b[1])
    panels = []
    for box in candidates:
        if not any(abs(box[1] - old[1]) < h * .03 for old in panels):
            panels.append(box)
    # 只找到一張時，兩張譜在版面上的垂直間距固定，可由完整的那張推算另一張範圍。
    if len(panels) == 1:
        x0, y0, x1, y1 = panels[0]
        offset = round(h * .42)
        if (y0 + y1) / 2 < h / 2:
            panels.append((x0, y0 + offset, x1, min(h, y1 + offset)))
        else:
            panels.insert(0, (x0, max(0, y0 - offset), x1, y1 - offset))
        panels.sort(key=lambda b: b[1])
    return panels[:2]


def make_tile(image: np.ndarray, box, size=160, padding=10):
    """字框外多留 4 像素裁下，等比縮放後置中貼到 size×size 白底（四邊各留 padding）。"""
    h, w = image.shape[:2]
    extra = 4
    x0, y0 = max(0, box.x-extra), max(0, box.y-extra)
    x1, y1 = min(w, box.x+box.w+extra), min(h, box.y+box.h+extra)
    crop = image[y0:y1, x0:x1]
    available = size - padding * 2
    scale = min(available / crop.shape[1], available / crop.shape[0])
    nw, nh = max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (nw, nh), interpolation=method)
    tile = np.full((size, size, 3), 255, np.uint8)
    ox, oy = (size-nw)//2, (size-nh)//2
    tile[oy:oy+nh, ox:ox+nw] = resized
    return tile, (x0, y0, x1, y1)
