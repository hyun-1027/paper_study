"""XGBoost(KDD 2016) 게재판 PDF 의 벡터 그림(그림 3 · 5 · 7 · 9 · 10 · 11 · 12 · 13)을 좌표로 읽는다.

그림은 matplotlib 벡터라 선 · 표지의 좌표가 PDF 안에 그대로 있다.
축은 눈금 글자의 가운데 위치와 값으로 맞춘다(값이 2 배씩 늘면 로그 2 눈금).
결과는 같은 폴더의 figures_xgb.json 에 쓴다.

실행: python read_figures.py <게재판 PDF 경로>
"""
import json
import math
import re
import sys
from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("figures_xgb.json")

# (쪽 번호(1부터), 그림 이름, 칸 이름들) - 칸은 쪽 안에서 위 -> 아래, 왼쪽 -> 오른쪽 차례
PANELS = {
    4: ["fig3"],
    5: ["fig5"],
    6: ["fig7a", "fig7b", "fig7c", "fig7d", "fig9a", "fig9b"],
    8: ["fig10"],
    9: ["fig11", "fig12a", "fig12b"],
    10: ["fig13"],
}

NUM = re.compile(r"^-?\d+(\.\d+)?$")


def inner_axes(page):
    """흰 바탕 사각형 가운데, 다른 흰 사각형 안에 든 것이 축의 틀이다."""
    rects = [
        x["rect"]
        for x in page.get_drawings()
        if x.get("fill") == (1.0, 1.0, 1.0) and len(x["items"]) == 1 and x["items"][0][0] == "re"
    ]
    inner = [r for r in rects if any(o != r and o.contains(r) for o in rects)]
    inner.sort(key=lambda r: (round(r.y0 / 50), r.x0))
    return inner


def number_spans(page):
    spans = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            # 한 줄의 조각을 잇는다: 「0」 「.」 「75」 가 따로 찍힌 글자도 0.75 로 읽힌다
            t = "".join(s["text"] for s in line["spans"]).strip()
            if NUM.match(t):
                r = pymupdf.Rect(line["bbox"])
                spans.append((float(t), (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r))
    return spans


def fit_axis(pairs):
    """pairs = [(화면 좌표, 값)]. 값이 등비면 log2, 아니면 선형으로 맞춘다."""
    pairs = sorted(pairs)
    vals = [v for _, v in pairs]
    is_log = all(v > 0 for v in vals) and len(vals) >= 3 and all(
        abs(vals[i + 1] / vals[i] - vals[1] / vals[0]) < 1e-9 for i in range(len(vals) - 1)
    ) and abs(vals[1] / vals[0] - 1) > 1e-9 and abs((vals[2] - vals[1]) - (vals[1] - vals[0])) > 1e-9
    ys = [math.log2(v) if is_log else v for v in vals]
    xs = [c for c, _ in pairs]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - a * mx
    resid = max(abs(a * x + b - y) for x, y in zip(xs, ys))
    def f(c):
        u = a * c + b
        return 2 ** u if is_log else u
    return f, is_log, resid


def read_panel(page, ax, spans):
    # 눈금 글자: 왼쪽 바깥(세로축) · 아래 바깥(가로축)
    ylab = [(cy, v) for v, cx, cy, r in spans if r.x1 <= ax.x0 + 1 and ax.x0 - r.x1 < 25 and ax.y0 - 4 <= cy <= ax.y1 + 4]
    xlab = [(cx, v) for v, cx, cy, r in spans if r.y0 >= ax.y1 - 1 and r.y0 - ax.y1 < 12 and ax.x0 - 6 <= cx <= ax.x1 + 6]
    fy, ylog, ry = fit_axis(ylab)
    fx, xlog, rx = fit_axis(xlab)
    dr = page.get_drawings()
    legend = [x["rect"] for x in dr if any(it[0] == "qu" for it in x["items"]) and ax.contains(x["rect"])]
    def in_legend(r):
        return any(L.intersects(r) for L in legend)
    series = {}
    markers = {}
    for x in dr:
        r = x["rect"]
        c = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        # 축 끝에 걸친 표지도 읽도록 가운데가 틀 안(0.5 pt 여유)이면 받는다
        if not (ax.x0 - 0.5 <= c.x <= ax.x1 + 0.5 and ax.y0 - 0.5 <= c.y <= ax.y1 + 0.5) or in_legend(r):
            continue
        col = x.get("color")
        fill = x.get("fill")
        items = x["items"]
        # 이어진 선(시리즈): 칠하지 않고 색이 있는 선 조각
        if fill is None and col is not None and col != (0.0, 0.0, 0.0) and all(it[0] == "l" for it in items):
            pts = [items[0][1]] + [it[2] for it in items]
            key = f"line{tuple(round(c, 2) for c in col)}|dash={x.get('dashes')}"
            series.setdefault(key, []).append([(round(fx(p.x), 6), round(fy(p.y), 6)) for p in pts])
        # 표지: 칠한 작은 도형
        elif fill is not None and fill not in ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)) and r.width < 6 and r.height < 6:
            shape = "".join(it[0] for it in items)
            key = f"mark{tuple(round(c, 2) for c in fill)}|{shape}"
            markers.setdefault(key, []).append((round(fx((r.x0 + r.x1) / 2), 6), round(fy((r.y0 + r.y1) / 2), 6)))
    for k in markers:
        markers[k].sort()
    return {
        "axes_pt": [round(ax.x0, 2), round(ax.y0, 2), round(ax.x1, 2), round(ax.y1, 2)],
        "x_log2": xlog,
        "y_log2": ylog,
        "x_ticks": sorted(v for _, v in xlab),
        "y_ticks": sorted(v for _, v in ylab),
        "fit_max_resid": [rx, ry],
        "lines": series,
        "markers": markers,
    }


def main(pdf):
    doc = pymupdf.open(pdf)
    out = {}
    for pno, names in PANELS.items():
        page = doc[pno - 1]
        axes = inner_axes(page)
        spans = number_spans(page)
        assert len(axes) == len(names), (pno, len(axes), names)
        for name, ax in zip(names, axes):
            out[name] = read_panel(page, ax, spans)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 원문 자른 그림: 그림 2(잎 이름 · 목적 함수 꼴)와 그림 7 네 칸((c) · (d) 가 같다)
    doc[2].get_pixmap(clip=pymupdf.Rect(72.9, 53.8, 273.8, 145.7), dpi=200).save(OUT.with_name("paper_fig2.png"))
    doc[5].get_pixmap(clip=pymupdf.Rect(58, 56, 552, 172), dpi=200).save(OUT.with_name("paper_fig7.png"))
    for k, v in out.items():
        print(k, "xlog" if v["x_log2"] else "xlin", "ylog" if v["y_log2"] else "ylin", v["fit_max_resid"])
        for s, pts in v["markers"].items():
            print("   ", s, [(round(a, 3), round(b, 4)) for a, b in pts])
        for s, segs in v["lines"].items():
            print("   ", s, [[(round(a, 3), round(b, 4)) for a, b in seg] for seg in segs])


if __name__ == "__main__":
    main(sys.argv[1])
