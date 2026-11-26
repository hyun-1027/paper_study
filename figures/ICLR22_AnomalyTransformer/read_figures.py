"""Anomaly Transformer (ICLR 2022) 원문 그림 3 · 7 의 값을 PDF 벡터 좌표에서 읽는다.

PyMuPDF 가 필요하다. 두 그림 모두 PDF 안에 벡터 경로로 그려져 있다.

- 그림 3 (7 쪽): ROC 곡선 다섯 판. 곡선 하나는 선분 여러 개가 이어진 꺾은선이다.
  판마다 축 사각형(검은 선)의 왼쪽 아래를 (0, 0), 오른쪽 위 눈금을 (1, 1) 로 두고 꼭짓점을 FPR · TPR 로 바꾼다.
  꼭짓점을 이은 사다리꼴 넓이를 세어 범례의 AUC 와 견준다.
- 그림 7 (13 쪽): 창 크기 · 손실 무게 λ 에 따른 F1 꺾은선 둘. 눈금 짧은 선의 자리와 눈금 글자를 짝지어 값으로 바꾼다.
  이 쪽에는 보이는 그림 밖(쪽 위쪽, y < 200 pt)에 같은 색 꺾은선 한 벌이 더 들어 있다. 보이는 자리(y 240 ~ 350 pt)의 것만 읽는다.

    python read_figures.py <arXiv v5 PDF 경로>

결과는 figures_anomaly_transformer.json 에 쓴다.
"""
import json
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent

# 그림 3 범례 순서와 선 색 (범례 짧은 선의 색을 손으로 짝지었다: 위에서부터 Ours, BeatGAN, Deep-SVDD, LSTM-VAE)
ROC_COLORS = {
    (0.69, 0.14, 0.73): "Ours",
    (0.34, 0.74, 0.75): "BeatGAN",
    (0.91, 0.2, 0.14): "Deep-SVDD",
    (0.22, 0.49, 0.13): "LSTM-VAE",
}
ROC_PANELS = ["SMD", "MSL", "SMAP", "SWaT", "PSM"]

FIG7_COLORS = {
    (0.8, 0.0, 0.0): "SMD",
    (0.5, 0.0, 0.5): "MSL",
    (1.0, 0.5, 0.0): "SMAP",
    (0.0, 0.4, 0.0): "SWaT",
    (0.0, 0.0, 0.6): "PSM",
}


def rgb(c):
    return tuple(round(v, 2) for v in c) if c else None


def polyline(g):
    """선분만으로 된 경로의 꼭짓점 목록. 곡선 조각이 있으면 None."""
    pts = []
    for it in g["items"]:
        if it[0] != "l":
            return None
        a, b = it[1], it[2]
        if not pts:
            pts.append((a.x, a.y))
        pts.append((b.x, b.y))
    return pts


def read_fig3(doc):
    page = doc[6]
    # 축 사각형: 길이 65 pt 남짓의 검은 가로선 중 아래 변(눈금 0)
    frames = []
    for g in page.get_drawings():
        if rgb(g["color"]) != (0.0, 0.0, 0.0):
            continue
        for it in g["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 0.01 and 60 < abs(a.x - b.x) < 70 and 130 < a.y < 145:
                    frames.append((min(a.x, b.x), max(a.x, b.x), a.y))
    frames = sorted(set((round(x0, 2), round(x1, 2), round(y, 2)) for x0, x1, y in frames))
    assert len(frames) == 5, frames
    # 세로 1.0 눈금: 판마다 y0 에서 51.72 pt 위 (첫 판의 0 · 1.0 눈금 짧은 선 139.41 · 87.69 에서 잼)
    out = {}
    for name, (x0, x1, y0) in zip(ROC_PANELS, frames):
        y1 = y0 - (139.41 - 87.69)
        curves = {}
        for g in page.get_drawings():
            col = rgb(g["color"])
            if col not in ROC_COLORS or len(g["items"]) < 3:
                continue
            pts = polyline(g)
            if pts is None:
                continue
            if not (x0 - 1 <= pts[0][0] <= x0 + 1 and abs(pts[0][1] - y0) < 1.5):
                continue  # 원점에서 시작하지 않는 것은 뺀다
            if pts[-1][0] < x0 + 0.9 * (x1 - x0):
                continue  # 오른쪽 끝까지 가지 않는 것(원점의 표지 모양)은 뺀다
            vs = [((x - x0) / (x1 - x0), (y0 - y) / (y0 - y1)) for x, y in pts]
            auc = sum((vs[i + 1][0] - vs[i][0]) * (vs[i + 1][1] + vs[i][1]) / 2 for i in range(len(vs) - 1))
            curves[ROC_COLORS[col]] = {
                "vertices": [[round(a, 4), round(b, 4)] for a, b in vs],
                "n_vertices": len(vs),
                "trapezoid_auc": round(auc, 4),
            }
        out[name] = curves
    # 범례 글자 (보이는 층과 다른 층이 둘 다 글자로 들어 있다)
    import re
    legend = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            t = "".join(sp["text"] for sp in line["spans"])
            m = re.search(r"^(\S+) \(AUC ?= ?([0-9.]+)\)", t)
            if m and line["bbox"][1] < 200:
                legend.append([m.group(1), float(m.group(2)), round(line["bbox"][0], 1), round(line["bbox"][1], 1),
                               round(line["spans"][0]["size"], 2)])
    return out, legend


def axis_map(ticks):
    """[(pt, 값), ...] 두 끝으로 직선을 맞춘다."""
    ticks = sorted(ticks)
    (p0, v0), (p1, v1) = ticks[0], ticks[-1]
    return lambda p: v0 + (p - p0) * (v1 - v0) / (p1 - p0)


def read_fig7(doc):
    page = doc[12]
    # 보이는 그림의 눈금(글자 자리와 짧은 선 자리를 확인해 적었다)
    # 오른쪽 판: 가로 0 ~ 6 = x 335.84 ~ 499.68, 세로 65 ~ 100 = y 345.77 ~ 245.86
    # 왼쪽 판: 가로 50 ~ 300, 세로 85 ~ 100. 왼쪽 판의 눈금 짧은 선은 아래 함수에서 찾는다.
    left_ticks_y = []
    left_ticks_x = []
    for g in page.get_drawings():
        if rgb(g["color"]) != (0.15, 0.15, 0.15):
            continue
        for it in g["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            if abs(a.y - b.y) < 0.01 and abs(a.x - b.x) < 2.5 and a.x < 140 and 240 < a.y < 350:
                left_ticks_y.append(round(a.y, 2))
            if abs(a.x - b.x) < 0.01 and abs(a.y - b.y) < 2.5 and 120 < a.x < 300 and a.y > 340:
                left_ticks_x.append(round(a.x, 2))
    left_ticks_y = sorted(set(left_ticks_y))
    left_ticks_x = sorted(set(left_ticks_x))
    ly = axis_map([(left_ticks_y[0], 100.0), (left_ticks_y[-1], 85.0)])
    lx = axis_map([(left_ticks_x[0], 50.0), (left_ticks_x[-1], 300.0)])
    ry = axis_map([(245.86, 100.0), (345.77, 65.0)])
    rx = axis_map([(335.84, 0.0), (499.68, 6.0)])
    window, lam = {}, {}
    for g in page.get_drawings():
        col = rgb(g["color"])
        if col not in FIG7_COLORS:
            continue
        pts = polyline(g)
        if pts is None or len(pts) < 6 or not all(240 < y < 350 for _, y in pts):
            continue
        name = FIG7_COLORS[col]
        if pts[0][0] < 200:
            window[name] = [[round(lx(x)), round(ly(y), 2)] for x, y in pts]
        else:
            lam[name] = [[round(rx(x), 2), round(ry(y), 2)] for x, y in pts]
    return {"left_ticks_y": left_ticks_y, "left_ticks_x": left_ticks_x, "window": window, "lambda": lam}


def main(pdf_path):
    doc = pymupdf.open(pdf_path)
    fig3, legend = read_fig3(doc)
    fig7 = read_fig7(doc)
    out = {"fig3_roc": fig3, "fig3_legend_words": legend, "fig7": fig7}
    (HERE / "figures_anomaly_transformer.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for panel, curves in fig3.items():
        for k, v in curves.items():
            print("fig3", panel, k, v["n_vertices"], v["trapezoid_auc"])
    for k, v in fig7["window"].items():
        print("fig7 window", k, v)
    for k, v in fig7["lambda"].items():
        print("fig7 lambda", k, v)


if __name__ == "__main__":
    main(sys.argv[1])
