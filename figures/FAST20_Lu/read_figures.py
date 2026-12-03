"""Lu 외 (FAST 2020) 원문 PDF 에서 그림 값을 읽고 원문 그림을 잘라 둔다.

python read_figures.py <원문 PDF 경로>
- 그림 12(지평별 MCC)와 그림 7(b)(지평별 MSE)는 PDF 벡터 경로다. 표지(marker) 도형의 중심을 눈금 글자의 위치로 값에 옮긴다.
- 그림 10(방 x 랙 격자)은 칸마다 채운 사각형의 벡터 그림이다. 경로가 1,600 개 넘게라 300 dpi 로 띄워 칸마다 가운데 색을 본다.
- 그림 8 · 9 · 11 · 13 의 숫자는 그림 안에 적힌 값이라 make_figures.py 에 상수로 옮겼다(그림 8 · 13 은 글자 층, 그림 9 · 11 은 이미지 안 글자를 300 dpi 로 눈으로 읽음).
결과는 figures_lu.json 에 쓴다. pymupdf 가 필요하다.
"""
import json
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent


def centers(page, clip, max_wh=6.0):
    """clip 안의 작은 도형(표지)을 채움 색별로 모아 중심 좌표를 돌려준다."""
    out = {}
    for dr in page.get_drawings():
        r = dr["rect"]
        if not r.intersects(clip) or r.width > max_wh or r.height > max_wh:
            continue
        col = dr.get("fill") or dr.get("color")
        if col is None:
            continue
        key = tuple(round(c, 3) for c in col)
        out.setdefault(key, []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return out


def fig12(doc):
    """그림 12: 쪽 163(PDF 13 쪽). 가로 눈금 2 ~ 14, 세로 눈금 0.2 ~ 1.0 은 회색 눈금 막대의 위치에서 잡았다."""
    page = doc[12]
    clip = pymupdf.Rect(88, 85, 282, 128)
    # 세로 눈금 막대(회색 re) 가운데: 0.2 -> 126.10, 1.0 -> 87.40 (아래 출력에서 확인)
    y02, y10 = 126.10, 87.40
    # 가로 눈금 막대: 2 -> 90.85, 14 -> 263.65
    x2, x14 = 90.85, 263.65

    def val(y):
        return 0.2 + (y02 - y) / (y02 - y10) * 0.8

    def day(x):
        return 2 + (x - x2) / (x14 - x2) * 12

    names = {(0.329, 0.51, 0.208): "Bayes", (0.573, 0.816, 0.314): "RF", (0.647, 0.647, 0.647): "GBDT",
             (0.0, 0.125, 0.376): "LSTM", (1.0, 0.0, 0.0): "CNN-LSTM"}
    # 표지는 원(두 반쪽 경로)이라 같은 가로 자리끼리 묶어 평균한다
    raw = {}
    for dr in page.get_drawings():
        r = dr["rect"]
        if not r.intersects(clip) or r.width > 4 or r.height > 4 or r.y0 < 86:
            continue
        col = tuple(round(c, 3) for c in (dr.get("fill") or (0, 0, 0)))
        if col not in names:
            continue
        raw.setdefault(names[col], []).append(r)
    out = {}
    for m, rs in raw.items():
        groups = {}
        for r in rs:
            k = round(day((r.x0 + r.x1) / 2))
            groups.setdefault(k, []).append(r)
        pts = []
        for k in sorted(groups):
            u = groups[k][0]
            for r in groups[k][1:]:
                u |= r
            cx, cy = (u.x0 + u.x1) / 2, (u.y0 + u.y1) / 2
            pts.append(dict(day=round(day(cx), 2), mcc=round(val(cy), 3)))
        out[m] = pts
    return dict(axis=dict(y02=y02, y10=y10, x2=x2, x14=x14, pt_per_0_1_mcc=round((y02 - y10) / 8, 3)), lines=out)


def fig7b(doc):
    """그림 7(b): 쪽 159(PDF 10 쪽). 세로 눈금 글자 0.000 ~ 0.015 의 가운데 높이로 눈금을 잡는다."""
    page = doc[9]
    clip = pymupdf.Rect(200, 168, 300, 222)
    ticks = {}
    for w in page.get_text("words"):
        if 185 < w[0] < 200 and 180 < w[1] < 222 and w[4].startswith("0.0"):
            ticks[float(w[4])] = (w[1] + w[3]) / 2
    ys = sorted(ticks.items())
    (v0, y0), (v1, y1) = ys[0], ys[-1]

    def val(y):
        return v0 + (y0 - y) / (y0 - y1) * (v1 - v0)
    xs = {}
    for w in page.get_text("words"):
        if 205 < w[0] < 290 and 216 < w[1] < 222 and w[4].isdigit():
            xs[int(w[4])] = (w[0] + w[2]) / 2
    (d0, xa), (d1, xb) = min(xs.items()), max(xs.items())

    def day(x):
        return d0 + (x - xa) / (xb - xa) * (d1 - d0)
    c = centers(page, clip, max_wh=4)
    out = {}
    for col, pts in c.items():
        name = "MSE" if col[1] < 0.3 else "derivative"
        # 범례 표지(가로 220 ~ 240, 세로 190 위)는 뺀다. 자료 표지는 정수 날짜 자리에만 있다
        pts = [(x, y) for x, y in pts if not (220 < x < 240 and y < 190)]
        out[name] = [dict(day=round(day(x), 2), value=round(val(y), 5)) for x, y in sorted(pts)]
    return dict(y_ticks=ticks, x_ticks=xs, series=out)


def fig10(doc):
    """그림 10: 쪽 161(PDF 12 쪽). 바탕(연한 파랑) 사각형을 49 열 x 30 행으로 나눠 칸 가운데 색을 본다."""
    page = doc[11]
    zoom = 300 / 72
    clip = pymupdf.Rect(80, 85, 300, 200)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
    W, H, n = pix.width, pix.height, pix.n
    s = pix.samples

    def px(x, y):
        i = (y * W + x) * n
        return s[i], s[i + 1], s[i + 2]

    def is_bg(c):
        return abs(c[0] - 220) < 20 and abs(c[1] - 233) < 20 and c[2] > 235

    # 격자 글자: . = 바탕(고장 0 으로 읽음), o = 주황 · 빨강(고장 몫 칸), B = 파랑(잘못 맞힌 고장)
    # 바탕 사각형의 경계: 바탕 색 화소가 있는 행 · 열의 범위
    rows = [y for y in range(H) if sum(is_bg(px(x, y)) for x in range(0, W, 3)) > W // 12]
    cols = [x for x in range(W) if sum(is_bg(px(x, y)) for y in range(0, H, 3)) > H // 12]
    top, bot, left, right = min(rows), max(rows), min(cols), max(cols)
    nc, nr = 49, 30
    cw, ch = (right - left + 1) / nc, (bot - top + 1) / nr
    grid = []
    counts = dict(background=0, blue=0, warm=0)
    warm_cells, blue_cells = [], []
    for i in range(nr):
        row = []
        for j in range(nc):
            x = int(left + (j + 0.5) * cw)
            y = int(top + (i + 0.5) * ch)
            c = px(x, y)
            if is_bg(c):
                k = "background"
            elif c[2] > 120 and c[0] < 90:
                k = "blue"
                blue_cells.append(dict(room=i + 1, rack=j + 1, rgb=c))
            else:
                k = "warm"
                warm_cells.append(dict(room=i + 1, rack=j + 1, rgb=c))
            counts[k] += 1
            row.append({"background": ".", "blue": "B", "warm": "o"}[k])
        grid.append("".join(row))
    return dict(bbox_px=[left, top, right, bot], cell_px=[round(cw, 2), round(ch, 2)], counts=counts,
                grid_rows=grid, blue_cells=blue_cells, warm_cells=warm_cells)


CROPS = {  # (쪽 번호 1 부터, 자를 사각형 pt) -> 파일 이름
    "paper_fig1_2.png": (2, (316, 68, 560, 378)),
    "paper_fig3.png": (3, (52, 66, 300, 272)),
    "paper_fig4.png": (7, (52, 85, 300, 274)),
    "paper_fig5.png": (8, (52, 70, 300, 258)),
    "paper_fig8.png": (11, (54, 72, 558, 284)),
    "paper_fig9.png": (11, (54, 292, 558, 384)),
    "paper_fig10.png": (12, (54, 70, 300, 250)),
    "paper_fig11.png": (12, (312, 70, 560, 192)),
    "paper_fig12_13.png": (13, (54, 66, 300, 250)),
}


def crops(doc):
    for name, (p, rect) in CROPS.items():
        doc[p - 1].get_pixmap(dpi=200, clip=pymupdf.Rect(*rect)).save(str(HERE / name))


def main():
    doc = pymupdf.open(sys.argv[1])
    out = dict(fig12=fig12(doc), fig7b=fig7b(doc), fig10=fig10(doc))
    (HERE / "figures_lu.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    crops(doc)
    print(json.dumps({k: (v if k != "fig10" else {kk: vv for kk, vv in v.items() if kk not in ("warm_cells",)})
                      for k, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
