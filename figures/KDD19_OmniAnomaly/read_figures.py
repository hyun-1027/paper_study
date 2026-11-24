"""OmniAnomaly (KDD 2019) 원문 그림 4 · 5 · 7 의 값을 PDF 벡터 좌표에서 읽는다.

PyMuPDF 가 필요하다. 세 그림은 모두 PDF 안에 벡터 경로로 그려져 있다.
막대는 테두리 사각형(stroke 're')이고 위쪽 변의 y 가 값이다. 그림 7 의 점은 표지 경로의 중심이다.
세로축은 왼쪽 눈금 짧은 선의 y 와 그 왼쪽 눈금 글자를 짝지어 값으로 바꾼다.
범례의 작은 색 사각형과 그 오른쪽 글자를 짝지어 색을 이름에 잇는다.

    python read_figures.py <camera-ready PDF 경로>

결과는 figures_omnianomaly.json 에 쓴다.
"""
import json
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent

# (그림 이름, 쪽(1 부터), 축 사각형 대략 범위 x0, y0, x1, y1, 가로 갈래 이름)
BAR_FIGS = [
    ("fig4", 6, (344, 384, 541, 440), ["SMAP", "MSL", "SMD", "Total"]),
    ("fig5", 7, (344, 609, 541, 666), ["SMAP", "MSL", "SMD"]),
]
LINE_FIG = ("fig7", 10, (358, 224, 533, 290))


def rgb(c):
    return tuple(round(v, 2) for v in c) if c else None


def words_in(page, box):
    x0, y0, x1, y1 = box
    return [w for w in page.get_text("words") if w[0] >= x0 and w[2] <= x1 and w[1] >= y0 and w[3] <= y1]


def y_axis(page, ax):
    """왼쪽 눈금 짧은 선(가로)과 그 왼쪽 글자를 짝짓는다. 선형 맞춤 (기울기, 절편) 을 돌려준다."""
    x0, y0, x1, y1 = ax
    ticks = []
    for g in page.get_drawings():
        r = g["rect"]
        if len(g["items"]) == 1 and g["items"][0][0] == "l" and abs(r.y1 - r.y0) < 0.01 and r.width < 2 \
                and abs(r.x1 - x0) < 2 and y0 - 2 <= r.y0 <= y1 + 2:
            ticks.append(r.y0)
    labels = []
    for w in words_in(page, (x0 - 20, y0 - 8, x0, y1 + 8)):
        try:
            labels.append((float(w[4]), (w[1] + w[3]) / 2))
        except ValueError:
            pass
    pairs = []
    for v, yc in labels:
        t = min(ticks, key=lambda t: abs(t - yc))
        pairs.append((v, t))
    pairs.sort()
    (v0, t0), (v1, t1) = pairs[0], pairs[-1]
    slope = (v1 - v0) / (t1 - t0)  # 값 / pt (음수)
    # 모든 눈금이 이 직선 위에 있는지 확인
    resid = max(abs(v - (v0 + slope * (t - t0))) for v, t in pairs)
    return slope, v0 - slope * t0, pairs, resid


def legend(page, ax, above=40):
    """축 위쪽의 작은 색 사각형과 바로 오른쪽 글자를 짝짓는다."""
    x0, y0, x1, y1 = ax
    boxes = []
    for g in page.get_drawings():
        r = g["rect"]
        if g["type"] == "s" and g["items"][0][0] in ("re", "l") and r.width < 13 and r.height < 4 \
                and y0 - above < r.y0 < y0 and r.x0 > x0 - 2:
            boxes.append((rgb(g["color"]), r))
    words = words_in(page, (x0 - 5, y0 - above, x1 + 5, y0))
    out = {}
    for col, r in boxes:
        cy = (r.y0 + r.y1) / 2
        line = sorted([w for w in words if abs((w[1] + w[3]) / 2 - cy) < 2.5 and w[0] > r.x1 - 1], key=lambda w: w[0])
        name, last = [], r.x1
        for w in line:
            if w[0] - last > 6:
                break
            name.append(w[4])
            last = w[2]
        out[col] = " ".join(name)
    return out


def read_bars(doc, name, pno, ax, groups):
    page = doc[pno - 1]
    slope, icpt, pairs, resid = y_axis(page, ax)
    names = legend(page, ax)
    x0, y0, x1, y1 = ax
    bars = []
    for g in page.get_drawings():
        r = g["rect"]
        col = rgb(g.get("color"))
        if g["type"] == "s" and g["items"][0][0] == "re" and col in names and r.y0 > y0 - 1 and r.y1 > y1 \
                and x0 < r.x0 < x1:
            bars.append(dict(series=names[col], x=(r.x0 + r.x1) / 2, top=r.y0, value=slope * r.y0 + icpt))
    # x 로 묶음 나누기: 갈래 수만큼 같은 수의 막대
    bars.sort(key=lambda b: b["x"])
    per = len(bars) // len(groups)
    out = {}
    for gi, gname in enumerate(groups):
        for b in bars[gi * per:(gi + 1) * per]:
            out.setdefault(b["series"], {})[gname] = round(b["value"], 4)
    return dict(page=pno, value_per_pt=round(-slope, 6), tick_pairs=pairs, tick_fit_max_resid=resid,
                legend=list(names.values()), bars_per_group=per, values=out)


def read_lines(doc, name, pno, ax):
    page = doc[pno - 1]
    slope, icpt, pairs, resid = y_axis(page, ax)
    names = legend(page, ax, above=14)
    x0, y0, x1, y1 = ax
    # 가로 눈금: 아래쪽 짧은 세로선과 그 아래 글자
    xt = []
    for g in page.get_drawings():
        r = g["rect"]
        if len(g["items"]) == 1 and g["items"][0][0] == "l" and abs(r.x1 - r.x0) < 0.01 and r.height < 2 \
                and abs(r.y0 - y1) < 3:
            xt.append(r.x0)
    xlab = []
    for w in words_in(page, (x0, y1, x1, y1 + 10)):
        try:
            xlab.append((float(w[4]), (w[0] + w[2]) / 2))
        except ValueError:
            pass
    xmap = {}
    for v, xc in xlab:
        xmap[round(min(xt, key=lambda t: abs(t - xc)), 2)] = v
    # 값은 꺾은선(stroke 's', 선분 12 개)의 꼭짓점에서 읽는다. 표지 경로의 중심은 모양 때문에 0.0007 쯤 어긋난다.
    series = {}
    for g in page.get_drawings():
        col = rgb(g.get("color"))
        if g["type"] == "s" and col in names and len(g["items"]) > 3:
            pts = [g["items"][0][1]] + [it[2] for it in g["items"]]
            for pt in pts:
                k = min(xmap, key=lambda t: abs(t - pt.x))
                if abs(k - pt.x) < 0.5:
                    series.setdefault(names[col], {})[int(xmap[k])] = round(slope * pt.y + icpt, 4)
    return dict(page=pno, value_per_pt=round(-slope, 6), tick_pairs=pairs, tick_fit_max_resid=resid,
                legend=list(names.values()), values={s: dict(sorted(v.items())) for s, v in series.items()})


def main(pdf):
    doc = pymupdf.open(pdf)
    res = {}
    for name, pno, ax, groups in BAR_FIGS:
        res[name] = read_bars(doc, name, pno, ax, groups)
    name, pno, ax = LINE_FIG
    res[name] = read_lines(doc, name, pno, ax)
    (HERE / "figures_omnianomaly.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, "page", v["page"], "legend", v["legend"], "resid", v["tick_fit_max_resid"])
        for s, d in v["values"].items():
            print("  ", s, d)


if __name__ == "__main__":
    main(sys.argv[1])
