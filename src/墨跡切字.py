#!/usr/bin/env python3
"""依墨跡把一張譜切成一個一個字（不直接採用偵測模型的框）。

為什麼需要：字框偵測模型是用有直格線的《五知齋琴譜》訓練的，在新書上會把相鄰
兩個字框在一起、框不完整、或整個字沒框到。這裡改用版面本身的規律來切：

  1. 取出墨跡，去掉外框和直格線
  2. 找欄：每一直行的墨量加總，墨量接近零的地方（或格線的位置）就是欄與欄的分界
  3. 找空白：每一欄裡，每一橫列的墨量加總，墨量為零的橫列是「空白」，
     空白把這一欄分成許多小段
  4. 併段成字：一個字裡面也會有空白（例如「三」的三橫之間），所以不能見空白就切。
     用動態規劃決定哪些空白要切，依據有三項：
       - 空白越大越可能是字與字的分界
       - 偵測模型的框的上下緣落在這個空白 → 支持切；有框跨過這個空白 → 反對切
       - 切出來的字不能比一般字高太多
  5. 每個字取墨跡的最小外接矩形當作字框

segment_panel() 回傳的框已經依閱讀順序排好：欄由右到左，欄內由上到下。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Glyph:
    x0: int
    y0: int
    x1: int
    y1: int
    column: int   # 第幾欄（由右到左，從 1 開始）
    erase: np.ndarray | None = None   # 裁切範圍（框外擴 PAD）內要塗白的像素：鄰字的筆畫、格線

PAD = 4   # 與 make_tile 的外擴相同


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """布林陣列中連續為 True 的區段 [(起, 迄), ...]，迄不含。"""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def clean_ink(bgr: np.ndarray):
    """回傳（去掉框線與格線的墨跡, 直格線遮罩）。

    格線常常印得比字淡，所以找格線時用比較寬鬆的門檻（灰階 < 205），
    取墨跡時用比較嚴格的門檻（灰階 < 150）。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ink = (gray < 150).astype(np.uint8)
    faint = (gray < 205).astype(np.uint8)
    # 長度超過譜高 15% 的直線、超過譜寬 15% 的橫線，都不是字的筆畫（一個字約佔譜高 9%）
    tall = np.ones((max(8, int(h * .15)), 1), np.uint8)
    wide = np.ones((1, max(8, int(w * .15))), np.uint8)
    faint_lines = cv2.morphologyEx(faint, cv2.MORPH_OPEN, tall) | dashed_lines(faint, tall)
    lines = (cv2.morphologyEx(ink, cv2.MORPH_OPEN, tall) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, wide)
             | (faint_lines & ink))
    removed = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    clean = ink & (1 - removed)
    # 去掉面積很小的雜點
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 6)
    clean[np.isin(labels, small)] = 0
    return clean, faint_lines, removed & faint


def dashed_lines(faint: np.ndarray, tall: np.ndarray) -> np.ndarray:
    """虛線（斷斷續續）的直格線。

    浙音釋字琴譜等譜的直格線是虛線，每一段都比譜高的 15% 短，直接找長直線會漏掉，
    殘段就被當成字的筆畫（字圖旁多一條直線，或自成一個細長的框）。
    做法：先把直向不超過譜高 2.5% 的斷口補起來，再找長直線。但這樣一欄字裡上下對齊的
    直筆畫也會連成一條，所以再用兩個條件排除：
      - 平均寬度超過 8 像素的不是格線（格線約 4～7 像素）
      - 格線兩側通常至少有一邊是空的；字裡的直筆畫常有橫畫穿過，兩側同時有墨。
        兩側（線外 4～9 像素處）同時有墨的橫列超過 12% 的不算格線
        （在浙音釋字琴譜 285 頁量到：格線 0.01～0.08，歌詞欄的直筆畫 0.29～0.41）
    """
    h, w = faint.shape
    gap = max(9, int(h * .025))
    closed = cv2.morphologyEx(faint, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    found = cv2.morphologyEx(closed, cv2.MORPH_OPEN, tall)
    n, labels, stats, cent = cv2.connectedComponentsWithStats(found, connectivity=8)
    keep = np.zeros(n, bool)
    for c in range(1, n):
        top, height = int(stats[c, cv2.CC_STAT_TOP]), int(stats[c, cv2.CC_STAT_HEIGHT])
        if stats[c, cv2.CC_STAT_AREA] / max(height, 1) > 8:
            continue
        x = int(round(cent[c][0]))
        rows = slice(top, top + height)
        left = faint[rows, max(0, x - 9):max(0, x - 4)].any(axis=1)
        right = faint[rows, min(w, x + 5):min(w, x + 10)].any(axis=1)
        keep[c] = float((left & right).mean()) <= .12
    # 開運算只留下線上完全連續的那幾行像素，左右各補 2 像素才蓋得住整條線
    line = cv2.dilate(keep[labels].astype(np.uint8), np.ones((1, 5), np.uint8))
    return line & faint


def split_wide(cost: np.ndarray, a: int, b: int, pitch: float, lo: int, hi: int) -> list[int]:
    """把黏在一起的寬欄 [a, b) 切開：動態規劃找一組分界線，每條落在墨量少的地方
    （有格線更好），相鄰分界線的距離在 lo～hi 之間、並盡量接近欄距 pitch。
    回傳含頭尾的分界位置。"""
    n = b - a
    best = np.full(n + 1, np.inf)
    back = np.zeros(n + 1, np.int32)
    best[0] = 0.0
    for x in range(lo, n + 1):
        prev = np.arange(max(0, x - hi), x - lo + 1)
        if not len(prev):
            continue
        here = cost[a + x] if x < n else 0.0
        values = best[prev] + here + .1 + .15 * np.abs((x - prev) - pitch) / pitch
        k = int(np.argmin(values))
        best[x], back[x] = values[k], prev[k]
    if not np.isfinite(best[n]):
        return [a, b]
    cuts, x = [n], n
    while x > 0:
        x = int(back[x])
        cuts.append(x)
    return [a + c for c in cuts[::-1]]


def column_pitch(amount: np.ndarray) -> float:
    """欄距（一欄的寬度加上欄間空白）：每一直行墨量的自相關的第一個明顯高峰。

    欄是等距排列的，所以把墨量曲線平移一個欄距後會和自己重合，自相關出現高峰。
    即使欄與欄的字碰在一起、找不到空白，這個週期仍然看得出來。
    """
    w = len(amount)
    signal = amount - amount.mean()
    lo, hi = max(30, w // 40), max(60, w // 6)
    corr = np.array([float((signal[:-lag] * signal[lag:]).mean()) for lag in range(lo, hi)])
    top = float(corr.max())
    for i in range(1, len(corr) - 1):
        if corr[i] >= corr[i - 1] and corr[i] >= corr[i + 1] and corr[i] >= top * .25:
            return float(lo + i)
    return float(lo + int(np.argmax(corr)))


def find_columns(clean: np.ndarray, faint_lines: np.ndarray) -> list[tuple[int, int]]:
    """回傳每一欄的 x 範圍，由左到右。

    第一步：每一直行的墨量加總，墨量接近零的地方、或有直格線的地方是欄的分界。
    第二步：格線斷掉或兩欄的字碰在一起時，會得到比一般欄寬很多的「寬欄」，
            這種再用 split_wide() 依欄距切開。
    """
    h, w = clean.shape
    amount = np.convolve(clean.sum(axis=0).astype(np.float32), np.ones(3) / 3, mode="same")
    if not (amount > 0).any():
        return []
    level = float(np.percentile(amount[amount > 0], 75))
    line = np.clip(faint_lines.sum(axis=0) / (h * .3), 0, 1)
    separator = (amount <= max(3.0, .06 * level)) | (line >= 1)
    spans = [r for r in runs(~separator) if r[1] - r[0] >= 12]
    if not spans:
        return []
    # 一般欄寬：先排除零星窄段（< 30）和明顯黏在一起的寬段，再看剩下的分布。
    # 有些譜是「譜字欄寬、歌詞欄窄」交錯排列，所以用一個範圍（narrow～broad）而不是單一數值。
    # 欄距 pitch 用來判斷哪些段是「好幾欄黏在一起」：寬度超過 1.35 個欄距的不算一般欄。
    # 如果整張譜幾乎沒有一般欄（欄與欄大多黏在一起），就直接用欄距來切。
    pitch = column_pitch(amount)
    widths = np.array([b - a for a, b in spans if b - a >= 30], np.float32)
    if not len(widths):
        return []
    normal = widths[widths <= pitch * 1.35]
    if len(normal) >= 4 and normal.sum() >= widths.sum() * .4:
        typical = float(np.median(normal))
        narrow, broad = float(np.percentile(normal, 25)), float(np.percentile(normal, 75))
    else:
        typical, narrow, broad = pitch, pitch * .8, pitch
    cost = amount / max(level, 1.0) - .5 * line       # 越低越適合當分界

    columns = []
    for a, b in spans:
        if b - a < typical * .3:            # 太窄：格線殘跡或零星墨點
            continue
        if b - a > broad * 1.5:
            edges = split_wide(cost, a, b, typical, max(1, int(narrow * .55)), int(broad * 1.35))
        else:
            edges = [a, b]
        for p, q in zip(edges, edges[1:]):
            xs = np.flatnonzero(clean[:, p:q].any(axis=0))
            if len(xs) and int(clean[:, p:q].sum()) >= 40:
                columns.append((p + int(xs[0]), p + int(xs[-1]) + 1))
    return columns



def column_atoms(strip: np.ndarray) -> list[tuple[int, int]]:
    """一欄裡被空白橫列分開的小段 [(y0, y1), ...]。

    墨量不超過欄寬 5% 的橫列視為空白：格線的殘跡每列只有一兩個像素，
    而字的筆畫再細也有五六個像素寬。
    """
    amount = strip.sum(axis=1)
    blank = max(1.0, strip.shape[1] * .05)
    return [(a, b) for a, b in runs(amount > blank) if int(amount[a:b].sum()) >= 8]


def typical_height(all_atoms: list[list[tuple[int, int]]], col_width: float) -> float:
    """估計一般字的高度：只在大空白處切開時，最常見的那個高度。"""
    heights = []
    for atoms in all_atoms:
        if not atoms:
            continue
        top, bottom = atoms[0]
        for a, b in atoms[1:]:
            if a - bottom >= col_width * .10:
                heights.append(bottom - top)
                top = a
            bottom = b
        heights.append(bottom - top)
    heights = [v for v in heights if col_width * .55 <= v <= col_width * 1.7]
    return float(np.median(heights)) if len(heights) >= 10 else col_width * 1.1


def split_tall_atoms(atoms, amount, height, hints, strokes=None):
    """比一般字高的小段（上下兩字的筆畫相連，中間沒有空白）：列出可以切開的位置。

    候選位置有兩種：偵測模型的框的上下緣（移到附近墨量最少的橫列）、
    以及墨量明顯變少的「細腰」。這裡只是列出候選，要不要切由 group_atoms 決定。

    比一般字高 1.3 倍以上的段，兩種候選都列。0.9～1.3 倍的段也可能是兩個字：字排得很密時，
    下一個字的上半部（例如「夕九」「亻九」）會和上一個字的「勹」黏在一起，而一般字高在這種
    欄裡又估不準。所以這種段只列「偵測框邊緣、而且那裡墨量不到中位數一半」的位置，
    而且切點不能切斷一筆連著的筆畫：strokes 是這一欄連通墨跡的上下範圍 [(上, 下)]，
    上下各超出切點字高 15% 以上的筆畫穿過切點時不切（偵測模型有時只框住「勹」的鉤，
    沿框邊切會把鉤切掉）。

    回傳 [(y0, y1, 細腰程度)]：細腰程度是上緣切點的 1 − 墨量/中位數（0～1），
    上緣不是這裡切出來的則為 0。
    """
    result = []
    smooth = np.convolve(amount.astype(np.float32), np.ones(5) / 5, mode="same")
    near, margin = max(2, int(height * .10)), height * .3
    for a, b in atoms:
        if b - a <= height * .9:
            result.append((a, b, 0.0))
            continue
        level = float(np.median(smooth[a:b]))
        candidates = []
        # 0.9～1.3 倍的段裡，被併進來的多半是下一字的上半部，只有約 0.3 倍字高，所以離兩端的距離放寬
        edge = margin if b - a > height * 1.3 else height * .25
        for y0, y1 in hints:
            for y in (y0, y1):
                if a + edge < y < b - edge:
                    lo, hi = max(a, y - near), min(b, y + near + 1)
                    candidates.append(lo + int(np.argmin(smooth[lo:hi])))
        if b - a <= height * 1.3:
            reach = height * .15
            candidates = [y for y in candidates if smooth[y] <= level * .5
                          and not any(s < y - reach and e > y + reach for s, e in strokes or [])]
        else:
            window = max(3, int(height * .15))
            for y in range(int(a + margin), int(b - margin)):
                lo, hi = max(a, y - window), min(b, y + window + 1)
                if smooth[y] <= level * .5 and smooth[y] <= smooth[lo:hi].min():
                    candidates.append(y)
        cuts = []
        for y in sorted(set(candidates)):
            if cuts and y - cuts[-1] < height * .2:      # 太近的兩個候選只留墨量較少的
                if smooth[y] < smooth[cuts[-1]]:
                    cuts[-1] = y
            else:
                cuts.append(y)
        edges = [a] + cuts + [b]
        for i, (p, q) in enumerate(zip(edges, edges[1:])):
            waist = float(np.clip(1 - smooth[p] / max(level, 1e-6), 0, 1)) if i > 0 else 0.0
            result.append((p, q, waist))
    return result


def group_atoms(atoms, hints, height, strokes=None):
    """動態規劃：決定哪些空白要切。回傳每個字的 (y0, y1)。

    atoms: [(y0, y1, 細腰程度)]（見 split_tall_atoms）；hints: 這一欄內偵測模型的框 [(y0, y1)]。
    """
    n = len(atoms)
    if n == 0:
        return []
    tol = height * .06

    def cut_score(k):  # 在第 k-1 段和第 k 段之間切開的證據
        top, bottom = atoms[k - 1][1], atoms[k][0]
        gap = bottom - top
        score = min(gap / (height * .12), 1.0)
        # 硬切點是從框邊附近 ±10% 字高內移到墨最少的那一列（split_tall_atoms），容許距離跟著放寬
        t = height * .10 if atoms[k][2] > 0 else tol
        # 比 0.45 倍字高還矮的偵測框多半只框到字的一個部件（例如只框「中大」），分量減半
        support = sum(1.0 if y1 - y0 >= height * .45 else .5 for y0, y1 in hints
                      if top - t <= y1 <= bottom + t or top - t <= y0 <= bottom + t)
        middle = (top + bottom) / 2
        across = any(y0 + (y1 - y0) * .25 < middle < y1 - (y1 - y0) * .25 and y1 - y0 <= height * 1.5
                     for y0, y1 in hints)
        # 上下兩段都是扁平的橫畫、而且離得近：多半是「三」「二」的筆畫，不是兩個字
        flat = (atoms[k - 1][1] - atoms[k - 1][0] < height * .2 and atoms[k][1] - atoms[k][0] < height * .2
                and gap < height * .3)
        # 沒有空白的硬切點：墨越少（越像兩字之間的細腰）越支持切
        waist = .4 * atoms[k][2]
        return score + waist + .4 * min(support, 2) - (.8 if across else 0) - (.9 if flat else 0)

    def tall_penalty(h):
        return 0.0 if h <= height * 1.15 else 3.0 * (h / height - 1.15)

    def fragment_penalty(i, h):
        # 硬切（沒有空白）之後的段如果很矮就單獨成字，多半是下一個字的上半部（例如「亻九」），
        # 應該和下面合併。有空白隔開的小字（單獨的「三」「下」）不受影響。
        return .5 if i > 0 and atoms[i][2] > 0 and h < height * .45 else 0.0

    threshold = .55
    scores = [0.0] + [cut_score(k) for k in range(1, n)]
    best = [-1e9] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            h = atoms[j - 1][1] - atoms[i][0]
            if h > height * 3 and i < j - 1:
                break
            value = best[i] - tall_penalty(h) - fragment_penalty(i, h) + ((scores[i] - threshold) if i > 0 else 0.0)
            if value > best[j]:
                best[j], back[j] = value, i
    spans, j = [], n           # 每個字由第 i～j-1 段組成
    while j > 0:
        spans.append([back[j], j])
        j = back[j]
    spans = move_top_fragments(spans[::-1], atoms, height, strokes or [])
    return [(atoms[i][0], atoms[j - 1][1]) for i, j in spans]


def move_top_fragments(spans, atoms, height, strokes):
    """下一個字的上半部被併進上一個字時，移回下一個字。

    字排得很密時，下一個字的左上、右上部件（例如「亻九」）會和上一個字的「勹」黏在一起，
    中間沒有空白，而和自己下面的包圍符號之間只有很小的空白。偵測模型也常把它單獨框起來，
    所以動態規劃有時把它歸給上一個字、有時讓它單獨成字。這裡的規則是：一個字的最後一段
    （或整個字）如果從細腰硬切點開始、不到 0.45 倍字高，而且和下一個字之間的空白不到
    0.2 倍字高，就把它移給下一個字（移完的字不能超過 1.3 倍字高）。
    但如果有一筆連著的筆畫跨過切點（上下各超出 0.15 倍字高，例如「勻」的鉤），
    這一小段是上一個字自己的筆畫，不移。
    """
    k = 0
    while k + 1 < len(spans):
        i, j = spans[k]
        ni, nj = spans[k + 1]
        for m in range(j - 1, i - 1, -1):          # 從這個字的最後一段往上找細腰硬切點
            if atoms[m][2] < .3:
                continue
            short = atoms[j - 1][1] - atoms[m][0] < height * .45
            close = atoms[ni][0] - atoms[j - 1][1] < height * .2
            fits = atoms[nj - 1][1] - atoms[m][0] <= height * 1.3
            y, reach = atoms[m][0], height * .15
            torn = any(top < y - reach and bottom > y + reach for top, bottom in strokes)
            if short and close and fits and not torn:
                if m == i:                         # 整個字就是這一小段：併進下一個字
                    spans[k + 1][0] = i
                    del spans[k]
                else:
                    spans[k][1] = m
                    spans[k + 1][0] = m
            break
        k += 1
    return spans


def assign_strokes(strip: np.ndarray, pieces: list[tuple[int, int]], height: float) -> np.ndarray:
    """決定欄內每個墨跡像素屬於哪一個字（-1 表示不屬於任何字）。

    pieces 是 group_atoms 切出的橫列範圍。上下兩字之間沒有空白時，切線是一條橫線，
    會把跨過切線的筆畫切斷（例如「勹」的鉤尖比下一個字的頂端還低，鉤尖就被分給下一個字）。
    所以先按橫列分，再看每一筆（連通的墨跡）：跨過切線、而且不比一般字的 0.9 倍高的筆畫，
    整筆歸給它佔最多橫列的那個字。用橫列數而不用像素數，是因為「乚」這類筆畫的長橫
    像素很多：長橫若單獨落在下一段，按像素數會把整個「乚」錯分過去。
    比 0.9 倍字高更高的連通墨跡表示上下兩字的筆畫真的連在一起，仍照橫列切。
    """
    row_owner = np.full(strip.shape[0], -1, np.int32)
    for i, (y0, y1) in enumerate(pieces):
        row_owner[y0:y1] = i
    own = np.where(strip > 0, row_owner[:, None], -1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(strip.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        y, hh = int(stats[c, cv2.CC_STAT_TOP]), int(stats[c, cv2.CC_STAT_HEIGHT])
        owners = row_owner[y:y + hh]
        if owners.min() == owners.max() or hh > height * .9:
            continue
        part = labels[y:y + hh] == c
        weight = np.bincount(owners + 1, weights=part.any(axis=1), minlength=len(pieces) + 1)
        weight[0] = 0                       # 落在不屬於任何字的橫列
        own[y:y + hh][part] = int(np.argmax(weight)) - 1
    return own


def segment_panel(bgr: np.ndarray, det_boxes: list[tuple[int, int, int, int]]) -> list[Glyph]:
    """把一張譜切成字。det_boxes 是偵測模型的框 (x0, y0, x1, y1)，只當輔助。"""
    clean, vline, removed = clean_ink(bgr)
    columns = find_columns(clean, vline)
    if not columns:
        return []
    widths = [b - a for a, b in columns]
    atoms_per_col = [column_atoms(clean[:, a:b]) for a, b in columns]

    def height_for(ci: int) -> float:
        # 一般字高要分欄估計：有些譜是寬的譜字欄和窄的歌詞欄交錯，歌詞字小得多，
        # 全譜共用一個字高會把譜字當成「太高」而切開。只用寬度相近（±25%）的欄來估。
        # 另外，按空白分段估的字高會偏小（「三」「二」這種字裡有空白的字很多時），
        # 而減字譜的字大致是方的，所以字高至少取欄寬的 0.9 倍。
        w = widths[ci]
        peers = [atoms_per_col[j] for j in range(len(columns)) if abs(widths[j] - w) <= w * .25]
        return max(typical_height(peers, w), w * .9)

    H, W = clean.shape
    owner = np.full((H, W), -1, np.int32)      # 整張譜：每個墨跡像素屬於第幾個字

    glyphs = []
    order = sorted(range(len(columns)), key=lambda i: -columns[i][0])   # 右到左
    for number, ci in enumerate(order, 1):
        a, b = columns[ci]
        strip = clean[:, a:b]
        amount = strip.sum(axis=1)
        hints = [(y0, y1) for x0, y0, x1, y1 in det_boxes
                 if min(x1, b) - max(x0, a) >= (x1 - x0) * .5]
        height = height_for(ci)
        n, _, st, _ = cv2.connectedComponentsWithStats(strip.astype(np.uint8), connectivity=8)
        strokes = [(int(st[c, cv2.CC_STAT_TOP]), int(st[c, cv2.CC_STAT_TOP] + st[c, cv2.CC_STAT_HEIGHT]))
                   for c in range(1, n)]
        atoms = split_tall_atoms(atoms_per_col[ci], amount, height, hints, strokes)
        pieces = group_atoms(atoms, hints, height, strokes)
        own = assign_strokes(strip, pieces, height)
        for i, (p0, p1) in enumerate(pieces):
            mine = own == i
            ys, xs = np.flatnonzero(mine.any(axis=1)), np.flatnonzero(mine.any(axis=0))
            if not len(xs):
                continue
            x0, x1 = a + int(xs[0]), a + int(xs[-1]) + 1
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            if (x1 - x0 < 10 and y1 - y0 < 10) or int(mine.sum()) < 25:
                continue                    # 雜點
            # 外框殘跡用這一段的橫列範圍判斷（不含跨出去的筆畫），和改版前相同
            if p1 < H * .045 or p0 > H * .955:
                continue                    # 整個落在上下外框的範圍內：外框的殘跡
            if (p0 < H * .05 or p1 > H * .95) and p1 - p0 < height * .2:
                continue                    # 貼著上下外框的扁平殘線
            owner[:, a:b][mine] = len(glyphs)
            glyphs.append(Glyph(x0, y0, x1, y1, number))

    # 裁切範圍內不屬於這個字的筆畫（鄰字的鉤尖、旁欄的筆畫）和格線要塗白，
    # 否則矩形裁切會把它們一起裁進字圖。屬於這個字的筆畫附近 1 像素保留。
    k3 = np.ones((3, 3), np.uint8)
    for k, g in enumerate(glyphs):
        X0, Y0 = max(0, g.x0 - PAD), max(0, g.y0 - PAD)
        X1, Y1 = min(W, g.x1 + PAD), min(H, g.y1 + PAD)
        region = owner[Y0:Y1, X0:X1]
        mine = (region == k).astype(np.uint8)
        other = ((region >= 0) & (region != k)).astype(np.uint8)
        erase = cv2.dilate(other, k3, iterations=2) | removed[Y0:Y1, X0:X1]
        g.erase = (erase > 0) & (cv2.dilate(mine, k3) == 0)
    return glyphs
