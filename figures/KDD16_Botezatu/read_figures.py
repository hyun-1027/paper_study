"""Botezatu 외 (KDD 2016) 노트의 그림 읽기.

원문의 그림 4(변화점이 교체 며칠 전에 나왔는지의 막대그림 여섯 판)와 그림 6(교체 1 · 3 · 10 · 30 일 전
스냅샷에서 맞힌 교체 디스크 몫)은 PDF 안에 래스터 이미지(950 x 400, 500 x 200)로 들어 있다.
이 스크립트는 그 이미지를 꺼내
- 그림 4: 판마다 y 축 눈금 · x 축 눈금을 픽셀로 찾아 1 차 식으로 맞추고, 막대 채움 색(32,178,170)의
  맨 위 줄 바로 위(검은 테두리 줄)를 막대 윗변으로 읽어 막대마다 (구간 왼쪽 끝, 오른쪽 끝, 높이)를 낸다.
- 그림 6: y 축 눈금 이름이 같은 간격의 범주 눈금이라(98 · 97 · 92 · 84 · 81 · 75 · 73), 점의 세로 자리를
  가장 가까운 격자선(229 회색)에 붙여 그 줄의 이름을 값으로 쓰고, x 는 격자선 · 눈금으로 일 수를 낸다.
을 figures_botezatu.json 에 쓰고, 노트가 싣는 원문 그림 둘을 png 로 저장한다.

실행: python read_figures.py <원문 PDF 경로>
필요한 것: pymupdf, pillow
"""
import json
import sys
from pathlib import Path

import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parent
FILL = (32, 178, 170)

# 그림 4 판 여섯: (이름, 이미지 안 x 범위, y 범위, y 눈금 값 아래에서 위로, x 눈금 값 왼쪽에서 오른쪽으로)
# 눈금 값은 그림의 눈금 이름을 눈으로 읽은 것. 이름이 없는 눈금(반 칸 눈금 · 맨 위 눈금)도 축에 그려진 표시를 센다.
FIG4_PANELS = [
    ("SMART_1_RAW", (0, 316), (0, 200), [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [4, 6, 8, 10, 12]),
    ("SMART_5_RAW", (316, 633), (0, 200), [0, 2, 4, 6, 8], [0, 10, 20, 30, 40]),
    ("SMART_7_RAW", (633, 950), (0, 200), [0, 5, 10, 15], [0, 10, 20, 30, 40, 50, 60, 70]),
    ("SMART_187_RAW", (0, 316), (200, 400), [0, 2, 4, 6, 8, 10], [0, 20, 40, 60, 80, 100]),
    ("SMART_197_RAW", (316, 633), (200, 400), [0, 5, 10, 15, 20, 25], [0, 20, 40, 60, 80, 100, 120]),
    ("SMART_240_RAW", (633, 950), (200, 400), [0, 5, 10, 15], [0, 20, 40, 60, 80, 100]),
]


def dark(c, lim=300):
    return sum(c) < lim


def fit(px_list, values):
    """눈금 픽셀 자리 -> 값 1 차 식(최소 제곱). 잔차의 절댓값 최대도 낸다."""
    n = len(px_list)
    mx = sum(px_list) / n
    my = sum(values) / n
    sxx = sum((p - mx) ** 2 for p in px_list)
    a = sum((p - mx) * (v - my) for p, v in zip(px_list, values)) / sxx
    b = my - a * mx
    res = max(abs(a * p + b - v) for p, v in zip(px_list, values))
    return a, b, res


def bars_in(px, x0, x1, y0, y1):
    """채움 색이 있는 세로 줄마다 채움 구간의 (위, 아래)를 찾고, 위가 같은 이웃 줄을 막대 하나로 묶는다.
    빨간 점선(밀도 곡선)이 막대 위를 지나면 채움이 끊기므로, 빨간 픽셀도 채움으로 이어 붙인다."""
    def fillish(c):
        return c == FILL or (c[0] > 200 and c[1] < 130 and c[2] < 130)
    cols = []
    for x in range(x0, x1):
        ys = [y for y in range(y0, y1) if px[x, y] == FILL]
        if not ys:
            continue
        bot = max(ys)
        top = bot
        while top - 1 >= y0 and fillish(px[x, top - 1]):
            top -= 1
        cols.append((x, top, bot))
    groups = []
    for c in cols:
        if groups and c[0] == groups[-1][-1][0] + 1:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def y_axis(px, x0, x1, y0, y1):
    """판 왼쪽의 세로 축 선(가장 긴 어두운 세로 구간)과 그 왼쪽으로 튀어나온 눈금 줄."""
    best = None
    for x in range(x0, x1):
        run = mx = 0
        end = None
        for y in range(y0, y1):
            if dark(px[x, y]):
                run += 1
            else:
                if run > mx:
                    mx, end = run, y - 1
                run = 0
        if run > mx:
            mx, end = run, y1 - 1
        if best is None or mx > best[1]:
            best = (x, mx, end)
    ax, length, end = best
    ticks = [y for y in range(end - length + 1, end + 1) if dark(px[ax - 3, y]) and dark(px[ax - 5, y])]
    return ax, ticks


def x_axis(px, x0, x1, y0, y1):
    """막대 아래의 가로 축 선(가장 긴 어두운 가로 구간)과 그 아래로 튀어나온 눈금 열."""
    best = None
    for y in range(y0, y1):
        run = mx = 0
        end = None
        for x in range(x0, x1):
            if dark(px[x, y]):
                run += 1
            else:
                if run > mx:
                    mx, end = run, x - 1
                run = 0
        if run > mx:
            mx, end = run, x1 - 1
        if best is None or mx > best[1]:
            best = (y, mx, end)
    ay, length, end = best
    ticks = [x for x in range(end - length + 1, end + 1) if dark(px[x, ay + 3]) and dark(px[x, ay + 5])]
    return ay, ticks


def read_fig4(img):
    px = img.load()
    out = {}
    for name, (x0, x1), (y0, y1), yv, xv in FIG4_PANELS:
        groups = bars_in(px, x0, x1, y0, y1)
        first_bar = min(g[0][0] for g in groups if len(g) >= 3)
        ax, yt = y_axis(px, max(x0, first_bar - 45), first_bar - 3, y0, y1)
        bar_bottom = max(g[0][2] for g in groups if len(g) >= 3)
        ay, xt = x_axis(px, x0, x1, bar_bottom + 2, min(y1, bar_bottom + 20))
        assert len(yt) == len(yv), (name, yt)
        assert len(xt) == len(xv), (name, xt)
        ya, yb, yres = fit(yt, list(reversed(yv)))  # 픽셀 줄은 위에서 아래로, 값은 아래에서 위로
        xa, xb, xres = fit(xt, xv)
        bars = []
        # 막대 사이 테두리(검은 한 줄)로 갈린 묶음을 막대 하나로 본다. 빨간 점선이 지나며 한 막대가
        # 둘 셋으로 끊긴 묶음은 위가 1 픽셀 안이고 이어져 있으면 붙인다.
        merged = []
        for g in groups:
            if merged and g[0][0] <= merged[-1][-1][0] + 4 and abs(g[0][1] - merged[-1][0][1]) <= 3 \
                    and not dark(px[g[0][0] - 1, g[0][2] - 1]):
                merged[-1].extend(g)
            else:
                merged.append(list(g))
        for g in merged:
            if len(g) < 3:
                continue
            left, right = g[0][0], g[-1][0]
            top = min(c[1] for c in g if px[c[0], c[1]] == FILL or True)
            # 막대 윗변 = 채움 맨 위 줄 바로 위의 테두리 줄. 가장 많이 나온 위 줄을 쓴다(빨간 점선이 덮은 열 빼고).
            tops = sorted(c[1] for c in g)
            mode = max(set(tops), key=tops.count)
            h = ya * (mode - 1) + yb
            bars.append({
                "x_left_px": left - 1, "x_right_px": right + 1,
                "bin_left": round(xa * (left - 1) + xb, 2), "bin_right": round(xa * (right + 1) + xb, 2),
                "top_px": mode - 1, "height": round(h, 3), "count": round(h),
            })
        # 빨간 점선이 한 막대를 둘로 끊은 경우: 막대 폭(첫 막대 폭)으로 구간을 맞춰 같은 구간이면 하나로 둔다.
        width = round(bars[0]["bin_right"] - bars[0]["bin_left"])
        snapped = {}
        for bar in bars:
            k = round(((bar["bin_left"] + bar["bin_right"]) / 2 - width / 2) / width)
            snapped.setdefault(k, bar)
            snapped[k]["bin"] = [k * width, (k + 1) * width]
        bars = [snapped[k] for k in sorted(snapped)]
        out[name] = {
            "y_axis_x": ax, "y_ticks_px": yt, "y_tick_values": yv, "y_fit_max_residual": round(yres, 4),
            "x_axis_y": ay, "x_ticks_px": xt, "x_tick_values": xv, "x_fit_max_residual": round(xres, 4),
            "units_per_px_y": round(-ya, 4), "days_per_px_x": round(xa, 4),
            "bars": bars, "n": sum(b["count"] for b in bars),
        }
    return out


def read_fig6(img):
    px = img.load()
    W, H = img.size
    grid = (229, 229, 229)
    teal = (23, 179, 183)
    red = (243, 94, 90)
    panels = {"left": ((40, 245), [98, 97, 92, 84, 81, 75, 73], {"SgtA": teal, "HitA": red}),
              "right": ((290, 495), [90, 88, 82, 79, 77, 75, 70, 65], {"SgtB": teal, "HitB": red})}
    out = {}
    for side, ((a, b), labels, series) in panels.items():
        # 눈금 이름의 세로 자리 = 판 왼쪽 밖 눈금 표시 줄. 축 선 바로 왼쪽의 짧은 가로 표시를 찾는다.
        frame_x = min(x for x in range(a - 10, b) if sum(dark(px[x, y], 400) for y in range(H)) > 100)
        bottom_frame = max(y for y in range(H) if sum(dark(px[x, y], 400) for x in range(a, b)) > 100)
        tick_rows = [y for y in range(bottom_frame) if dark(px[frame_x - 2, y], 500)]
        # 이웃 줄 묶기
        rows = []
        for y in tick_rows:
            if rows and y - rows[-1][-1] <= 1:
                rows[-1].append(y)
            else:
                rows.append([y])
        ycent = [sum(r) / len(r) for r in rows]
        assert len(ycent) == len(labels), (side, ycent)
        gaps = [round(ycent[i + 1] - ycent[i], 2) for i in range(len(ycent) - 1)]
        # x: 아래 눈금(0 · 10 · 20 · 30)
        xt = [x for x in range(a - 10, b) if dark(px[x, bottom_frame + 1], 500) and dark(px[x, bottom_frame + 2], 500)]
        xs = []
        for x in xt:
            if xs and x - xs[-1][-1] <= 1:
                xs[-1].append(x)
            else:
                xs.append([x])
        xcent = [sum(r) / len(r) for r in xs]
        xa, xb, xres = fit(xcent, [0, 10, 20, 30][:len(xcent)])
        res = {"tick_rows_px": [round(v, 2) for v in ycent], "tick_labels": labels, "tick_gaps_px": gaps,
               "x_ticks_px": xcent, "x_fit_max_residual": round(xres, 4), "series": {}}
        for sname, col in series.items():
            # 표지(원 + 가위표)는 테두리가 흐려 순색 픽셀이 적다. 원문 본문이 적은 스냅샷 날(1 · 3 · 10 · 30)의
            # x 자리 두 픽셀 폭에서 계열 색과 가까운(각 채널 차의 합 90 아래) 픽셀의 세로 가운데를 읽는다.
            marks = []
            for day in (1, 3, 10, 30):
                xc = round((day - xb) / xa)
                ys = [y for x in (xc - 1, xc, xc + 1) for y in range(H)
                      if sum(abs(px[x, y][i] - col[i]) for i in range(3)) < 90]
                ys = [y for y in ys if abs(y - sorted(ys)[len(ys) // 2]) <= 8]
                cy = sum(ys) / len(ys)
                k = min(range(len(ycent)), key=lambda i: abs(ycent[i] - cy))
                marks.append({"day": day, "x_px": xc, "y_px": round(cy, 1),
                              "nearest_label": labels[k], "off_px": round(cy - ycent[k], 1)})
            res["series"][sname] = marks
        out[side] = res
    return out


def main(pdf):
    doc = pymupdf.open(pdf)
    imgs = {}
    for name, page in (("fig4", 6), ("fig6", 8)):
        xref = doc[page - 1].get_images()[0][0]
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        png = HERE / f"paper_{name}.png"
        pix.save(png)
        imgs[name] = Image.open(png).convert("RGB")
    data = {"fig4": read_fig4(imgs["fig4"]), "fig6": read_fig6(imgs["fig6"])}
    (HERE / "figures_botezatu.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in data["fig4"].items():
        print(k, "n", v["n"], [(b["bin"], b["count"], b["height"]) for b in v["bars"]])
    for side, v in data["fig6"].items():
        print(side, v["tick_gaps_px"])
        for s, m in v["series"].items():
            print(" ", s, [(p["day"], p["nearest_label"], p["off_px"]) for p in m])


if __name__ == "__main__":
    main(sys.argv[1])
