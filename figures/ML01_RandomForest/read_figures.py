"""Breiman (2001) 그림 1 ~ 3 의 점 값을 픽셀로 읽는다.

원문 PDF 의 그림은 래스터 이미지(쪽마다 1 장, 약 1,430 ~ 1,550 x 1,940 ~ 2,020 px)라
벡터 좌표가 없다. 눈금 표시의 픽셀 자리로 축을 맞추고, 점 모양(원 · 네모)의
틀을 만들어 x 칸마다 가장 잘 맞는 자리를 찾는다.

실행: python read_figures.py <원문 PDF 경로>
결과: figures_rf.json (같은 폴더)
필요: pymupdf, numpy, scipy, Pillow
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent

# 쪽 번호(0 부터) -> 위 · 아래 판의 축 맞춤.
# x0: x = 0 눈금의 픽셀, x1: x = xmax 눈금의 픽셀, y0: y = 0 눈금, y1: y = ymax 눈금.
# 눈금 자리는 축 바깥쪽 짧은 선(길이 6 px 넘는 것)의 가운데를 잡아 정했다.
PANELS = {
    "fig1": {"page": 12, "n": 50, "panels": [
        {"name": "strength_correlation", "x0": 193.5, "x1": 1447.5, "xmax": 50,
         "y0": 824.0, "y1": 70.5, "ymax": 0.6, "series": ("strength", "correlation")},
        {"name": "test_ob_error", "x0": 181.5, "x1": 1435.5, "xmax": 50,
         "y0": 1826.5, "y1": 1075.5, "ymax": 25.0, "series": ("test_error", "ob_error")},
    ]},
    "fig2": {"page": 13, "n": 24, "panels": [
        {"name": "strength_correlation", "x0": 124.5, "x1": 1378.5, "xmax": 25,
         "y0": 827.0, "y1": 77.5, "ymax": 1.2, "series": ("strength", "correlation")},
        {"name": "test_ob_error", "x0": 148.0, "x1": 1402.5, "xmax": 25,
         "y0": 1852.5, "y1": 1104.0, "ymax": 5.0, "series": ("test_error", "ob_error")},
    ]},
    "fig3": {"page": 14, "n": 24, "panels": [
        {"name": "strength_correlation", "x0": 105.5, "x1": 1360.5, "xmax": 25,
         "y0": 846.0, "y1": 94.0, "ymax": 1.0, "series": ("strength", "correlation")},
        {"name": "test_ob_error", "x0": 139.5, "x1": 1393.5, "xmax": 25,
         "y0": 1904.5, "y1": 1153.0, "ymax": 15.0, "series": ("test_error", "ob_error")},
    ]},
}

SIZE = 21  # 점 지름 · 네모 변 (px). 그림 1 의 F = 1 점에서 쟀다.


def ring(size, thick=3):
    r = (size - 1) / 2
    yy, xx = np.mgrid[:size + 4, :size + 4] - (size + 3) / 2
    d = np.hypot(yy, xx)
    return (np.abs(d - r) <= thick / 2).astype(float)


def square(size, thick=3):
    t = np.zeros((size + 4, size + 4))
    lo, hi = 2, size + 1
    t[lo:hi + 1, lo:lo + thick] = 1
    t[lo:hi + 1, hi - thick + 1:hi + 1] = 1
    t[lo:lo + thick, lo:hi + 1] = 1
    t[hi - thick + 1:hi + 1, lo:hi + 1] = 1
    return t


def load_image(doc, page):
    xref = doc[page].get_images(full=True)[0][0]
    raw = doc.extract_image(xref)["image"]
    gray = np.array(Image.open(io.BytesIO(raw)).convert("L"))
    return gray < 128


# 범례 칸(점 모양 견본과 글자)을 가린다. 쪽을 110 dpi 로 띄운 그림에서 범례 자리를
# pt 로 읽고, 이미지 자리(쪽 위 사각형)와 배율(4.17 px / pt)로 옮긴 뒤 위아래 · 좌우로 여유를 둔 값.
LEGENDS = {
    "fig1": [(880, 540, 1240, 670), (880, 1510, 1240, 1640)],
    "fig2": [(860, 400, 1190, 530), (910, 1545, 1270, 1680)],
    "fig3": [(850, 650, 1160, 785), (850, 1600, 1140, 1725)],
}


def peaks(col, min_gap):
    """한 줄 점수에서 서로 min_gap 넘게 떨어진 봉우리 둘을 큰 순서로."""
    order = np.argsort(col)[::-1]
    first = int(order[0])
    for i in order[1:]:
        if abs(int(i) - first) >= min_gap:
            return first, int(i)
    return first, None


def read_panel(dark, p, n):
    """x 칸마다 원 · 네모 틀 점수의 합에서 봉우리 둘을 찾고, 원 점수 − 네모 점수로 어느 계열인지 가른다.
    봉우리가 하나뿐이면(두 점이 겹침) 두 계열에 같은 값을 주고 overlap 으로 표시한다."""
    dil = ndimage.binary_dilation(dark, iterations=1).astype(float)
    tmpl = {"circle": ring(SIZE), "square": square(SIZE)}
    scores = {k: ndimage.correlate(dil, t / t.sum(), mode="constant") for k, t in tmpl.items()}
    px_x = (p["x1"] - p["x0"]) / p["xmax"]
    px_y = (p["y0"] - p["y1"]) / p["ymax"]
    top = int(min(p["y0"], p["y1"])) - 5
    bot = int(max(p["y0"], p["y1"])) + 5
    out = {s: [] for s in p["series"]}
    both = np.maximum(scores["circle"], scores["square"])
    for f in range(1, n + 1):
        xc = int(round(p["x0"] + f * px_x))
        col = both[top:bot, xc - 6:xc + 7].max(axis=1)
        a, b = peaks(col, SIZE // 2)
        found = []
        for iy in (a, b):
            if iy is None or col[iy] < 0.5:
                continue
            row = top + iy
            c = scores["circle"][row, xc - 6:xc + 7].max()
            q = scores["square"][row, xc - 6:xc + 7].max()
            found.append({"y_px": row, "circle_minus_square": round(float(c - q), 3),
                          "score": round(float(col[iy]), 3)})
        val = lambda r: round(float((p["y0"] - r) / px_y), 4)
        if len(found) == 2:
            found.sort(key=lambda d: d["circle_minus_square"], reverse=True)
            circ, sq = found
            out[p["series"][0]].append({"F": f, "value": val(circ["y_px"]), "overlap": False, **circ})
            out[p["series"][1]].append({"F": f, "value": val(sq["y_px"]), "overlap": False, **sq})
        elif not found:
            for s_ in p["series"]:
                out[s_].append({"F": f, "value": None, "overlap": None})
        else:
            for s_ in p["series"]:
                out[s_].append({"F": f, "value": val(found[0]["y_px"]), "overlap": True, **found[0]})
    return out


# 그림 4 ~ 6 (변수 중요도). 회색 마름모 점이 변수마다 하나다. 왼쪽 축의 맨 위 · 맨 아래 눈금을
# 축 값의 끝으로 두고 그 사이를 고르게 나눈다(가운데 눈금 몇은 JPEG 이라 잡히지 않았다).
IMPORTANCE = {
    "fig4": {"page": 19, "index": 0, "ymax": 40.0, "ymin": -10.0, "nvar": 8},
    "fig5": {"page": 20, "index": 0, "ymax": 30.0, "ymin": -10.0, "nvar": 8},
    "fig6": {"page": 20, "index": 1, "ymax": 400.0, "ymin": -100.0, "nvar": 16},
}


def read_importance(doc, spec):
    xref = doc[spec["page"]].get_images(full=True)[spec["index"]][0]
    g = np.array(Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("L")).astype(int)
    h, w = g.shape
    axis_x = [x for x in range(w) if (g[:, x] < 150).sum() > 0.6 * h][0]
    left = (g[:, axis_x - 8:axis_x - 1] < 150).sum(axis=1)
    ticks = [y for y in range(h) if left[y] >= 4]
    y_top, y_bot = min(ticks), max(ticks)
    per_px = (spec["ymax"] - spec["ymin"]) / (y_bot - y_top)
    lab, _ = ndimage.label((g > 120) & (g < 225))
    blobs = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        size = int((lab[sl] == i + 1).sum())
        if 80 <= size <= 300:
            cy, cx = ndimage.center_of_mass(lab == i + 1)
            if cy < y_bot - 3:  # 아래 틀 선(맨 아래 눈금 높이)의 회색 조각은 뺀다
                blobs.append((cx, cy, size))
    xs = sorted(b[0] for b in blobs)
    x_first, x_last = xs[0], xs[-1]
    step = (x_last - x_first) / (spec["nvar"] - 1)
    out = []
    for cx, cy, size in sorted(blobs):
        k = int(round((cx - x_first) / step)) + 1
        cut = bool(cx - axis_x < 10)  # 변수 1 은 점이 세로축에 반쯤 덮여 값을 믿지 않는다
        out.append({"variable": k,
                    "value": None if cut else round(float(spec["ymax"] - (cy - y_top) * per_px), 1),
                    "blob_px": size, "cut_by_axis": cut})
    return {"axis_x": axis_x, "tick_rows": ticks, "one_px": round(per_px, 3), "points": out}


def main(pdf_path):
    doc = pymupdf.open(pdf_path)
    result = {"source": Path(pdf_path).name, "marker_px": SIZE,
              "note": "circle = 위 판 strength / 아래 판 test set error, square = correlation / OB error"}
    for fig, spec in PANELS.items():
        dark = load_image(doc, spec["page"])
        for (x0, y0, x1, y1) in LEGENDS[fig]:
            dark[y0:y1, x0:x1] = False
        result[fig] = {}
        for p in spec["panels"]:
            px_y = (p["y0"] - p["y1"]) / p["ymax"]
            result[fig][p["name"]] = {
                "calibration": {k: p[k] for k in ("x0", "x1", "xmax", "y0", "y1", "ymax")},
                "one_px_in_y_units": round(1 / px_y, 5),
                "series": read_panel(dark, p, spec["n"]),
            }
    for fig, spec in IMPORTANCE.items():
        result[fig] = read_importance(doc, spec)
    (HERE / "figures_rf.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
