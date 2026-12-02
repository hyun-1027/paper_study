"""Xu 외 (USENIX ATC 2018) 노트의 그림 읽기.

원문의 그림은 모두 PDF 안의 래스터 이미지다.
- 그림 4 · 5 · 7(막대그림, 658 x 360 · 736 x 390 · 750 x 450): 왼쪽 여백의 y 눈금 이름 글자 덩이의
  세로 가운데를 찾아 눈금 값과 1 차 식으로 맞추고, 막대마다 맨 윗줄(테두리 포함)을 막대 윗변으로 읽는다.
- 그림 2(꺾은선 두 판, 3840 x 2880): 표지 색(초록 F_train, 빨강 F_test, 파랑 G_train, 주황 G_test)의
  덩이를 x 눈금 자리마다 찾아 덩이 가운데를 값으로 읽는다.
- 그림 3 · 6(ROC, 3840 x 2880): 곡선 색 픽셀을 FPR 몇 자리에서 세로로 읽는다(곡선이 굵어 위 끝을 쓴다).
을 figures_xu.json 에 쓰고, 노트가 싣는 원문 그림을 png 로 저장한다.

실행: python read_figures.py <원문 PDF 경로>
필요한 것: pymupdf, pillow
"""
import json
import sys
from pathlib import Path

import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parent

# (쪽 번호 0 부터, 이미지 xref) — 원문 PDF 안의 자리. 노트에 싣는 이름.
IMAGES = {
    "fig2a": (6, 90), "fig2b": (6, 91),
    "fig3a": (8, 97), "fig3b": (8, 98), "fig3c": (8, 99),
    "fig4": (8, 100), "fig5": (8, 101),
    "fig6a": (10, 107), "fig6b": (10, 108), "fig6c": (10, 109),
    "fig7": (10, 110),
}

# 막대그림: y 눈금 값(위에서 아래로), 막대 색 판정, 막대 이름(왼쪽에서 오른쪽으로)
BARS = {
    "fig4": {
        "ticks": [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        "label_x": (45, 72),
        "names": [f"D{d}_{s}" for d in (1, 2, 3) for s in ("S", "S+A", "S+A+F")],
    },
    "fig5": {
        "ticks": [0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        "label_x": (58, 90),
        "names": [f"D{d}_{s}" for d in (1, 2, 3) for s in ("Proposed", "ChiSquare", "MutualInfo", "RandomForest")],
    },
    "fig7": {
        "ticks": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        "label_x": (70, 104),
        "names": [f"D{d}_{s}" for d in (1, 2, 3) for s in ("CrossValidation", "Prediction")],
    },
}


def extract(pdf):
    doc = pymupdf.open(pdf)
    out = {}
    for name, (pno, xref) in IMAGES.items():
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        img = Image.frombytes("RGB" if pix.alpha == 0 else "RGBA", (pix.width, pix.height), pix.samples).convert("RGB")
        out[name] = img
    return out


def fit(px_list, values):
    n = len(px_list)
    mx = sum(px_list) / n
    my = sum(values) / n
    sxx = sum((p - mx) ** 2 for p in px_list)
    a = sum((p - mx) * (v - my) for p, v in zip(px_list, values)) / sxx
    b = my - a * mx
    res = max(abs(a * p + b - v) for p, v in zip(px_list, values))
    return a, b, res


def runs(flags):
    """참인 자리의 이어진 구간 [(시작, 끝)]."""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def is_white(c):
    return c[0] > 245 and c[1] > 245 and c[2] > 245


def is_gray_line(c):
    # 격자선 · 축선 회색(221, 208 등)과 흰색은 막대가 아니다
    return c[0] == c[1] == c[2] and c[0] >= 200


def read_bars(img, spec):
    w, h = img.size
    px = img.load()
    # 1) y 축 눈금 이름: 눈금 이름 글자가 있는 열(label_x, 세로 축 제목 열은 뺀다)에서 어두운 글자 줄 덩이
    lx0, lx1 = spec["label_x"]
    left = lx1
    text_rows = [any(sum(px[x, y]) < 300 for x in range(lx0, lx1)) for y in range(h)]
    centers = [(g[0] + g[1]) / 2 for g in runs(text_rows)]
    ticks = spec["ticks"]
    assert len(centers) == len(ticks), (len(centers), centers)
    a, b, res = fit(centers, ticks)
    base_y = round((0 - b) / a)
    # 2) 막대: 바닥선 위 열 줄(base_y - 12 ~ base_y - 3) 가운데 한 곳이라도 흰색 · 회색 선이 아닌 열의 이어진 구간
    #    (빗금 막대는 한 줄만 보면 빗금 사이 흰 틈에 걸린다)
    def ink(c):
        return not is_white(c) and not is_gray_line(c)
    cols = [x > left + 5 and any(ink(px[x, y]) for y in range(base_y - 12, base_y - 2)) for x in range(w)]
    bars = [r for r in runs(cols) if r[1] - r[0] >= 8]
    out = []
    for (x0, x1) in bars:
        xs = list(range(x0 + 1, x1))
        # 바닥에서 위로 줄마다 잉크 몫을 센다. 잉크 몫 0.7 이상인 가장 높은 줄이 윗변(테두리)이고,
        # 잉크 몫 0.1 아래 줄이 6 줄 이어지면 막대 위 빈자리로 보고 멈춘다(범례 글자까지 올라가지 않게).
        top, empty = None, 0
        # 판 테두리(맨 위 눈금 줄)는 막대 색과 같은 파랑이라 그 줄 아래 3 픽셀에서 멈춘다
        stop = round(min(centers)) + 3
        for y in range(base_y - 2, stop, -1):
            share = sum(ink(px[x, y]) for x in xs) / len(xs)
            if share >= 0.7:
                top, empty = y, 0
            elif share < 0.1:
                empty += 1
                if empty >= 6:
                    break
        out.append({"x0": x0, "x1": x1, "top_px": top, "value": round(a * top + b, 4)})
    assert len(out) == len(spec["names"]), (len(out), [(o["x0"], o["x1"]) for o in out])
    for o, n in zip(out, spec["names"]):
        o["name"] = n
    return {
        "tick_centers_px": centers,
        "tick_values": ticks,
        "per_px": round(abs(a), 6),
        "fit_max_residual": round(res, 6),
        "baseline_px": base_y,
        "bars": out,
    }


def axis_from_grid(img):
    """ROC · 꺾은선 판의 축: 검은 테두리 상자를 찾는다(가장 긴 검은 가로 · 세로 줄)."""
    w, h = img.size
    px = img.load()
    def black(c):
        return sum(c) < 60
    row_counts = [sum(black(px[x, y]) for x in range(0, w, 2)) for y in range(h)]
    col_counts = [sum(black(px[x, y]) for y in range(0, h, 2)) for x in range(w)]
    top = max(range(h // 2), key=lambda y: row_counts[y])
    bot = max(range(h // 2, h), key=lambda y: row_counts[y])
    lft = max(range(w // 2), key=lambda x: col_counts[x])
    rgt = max(range(w // 2, w), key=lambda x: col_counts[x])
    return lft, rgt, top, bot


def roc_reads(img, color_test, fprs, y0_px, y1_px):
    """ROC 판에서 FPR 값마다 곡선 색 픽셀의 위 끝 · 아래 끝을 TPR 로. y0_px = TPR 0, y1_px = TPR 1 줄."""
    w, h = img.size
    px = img.load()
    lft, rgt, top, bot = axis_from_grid(img)
    out = {}
    for f in fprs:
        x = round(lft + f * (rgt - lft))
        ys = [y for y in range(top, bot) if color_test(px[x, y])]
        if not ys:
            out[str(f)] = None
            continue
        t = lambda y: (y0_px - y) / (y0_px - y1_px)
        out[str(f)] = {"x_px": x, "tpr_top": round(t(min(ys)), 4), "tpr_bottom": round(t(max(ys)), 4)}
    return {"axis_box": [lft, rgt, top, bot], "reads": out}


def gridline_rows(img, lft, rgt, top, bot):
    """판 안의 회색 격자선(176 근방 회색) 가로 줄."""
    px = img.load()
    rows = []
    for y in range(top + 3, bot - 3):
        n = sum(1 for x in range(lft + 5, rgt - 5, 7) if px[x, y][0] == px[x, y][1] == px[x, y][2] and 160 <= px[x, y][0] <= 190)
        if n > (rgt - lft) / 7 * 0.5:
            rows.append(y)
    return [(g[0] + g[1]) / 2 for g in runs([y in rows for y in range(img.size[1])])]


def main():
    pdf = sys.argv[1]
    imgs = extract(pdf)
    result = {}
    for k, spec in BARS.items():
        result[k] = read_bars(imgs[k], spec)

    # ROC: 격자선(TPR 0.2 ~ 1.0 다섯 줄) + 아래 축(TPR 0)으로 세로 눈금을 맞춘다
    green = lambda c: c[1] > 180 and c[0] < 90 and c[2] < 90
    blue = lambda c: c[2] > 200 and c[0] < 40 and c[1] < 40
    for k, test in (("fig3a", green), ("fig3b", green), ("fig3c", green),
                    ("fig6a", blue), ("fig6b", blue), ("fig6c", blue)):
        img = imgs[k]
        lft, rgt, top, bot = axis_from_grid(img)
        grid = gridline_rows(img, lft, rgt, top, bot)
        # 격자선은 TPR 0.2 간격이다. 범례 상자가 0.2 격자선을 가리는 판(그림 6)이 있어,
        # 격자선마다 아래 축에서 몇 칸 위인지로 값을 붙인다(칸 = 격자선 사이 간격의 가운데값).
        grid = sorted(grid, reverse=True)
        gaps = sorted(grid[i] - grid[i + 1] for i in range(len(grid) - 1))
        step = gaps[len(gaps) // 2]
        vals = [round((bot - g) / step) * 0.2 for g in grid]
        a, b, res = fit(grid + [bot], vals + [0.0])
        y0 = (0 - b) / a
        y1 = (1 - b) / a
        r = roc_reads(img, test, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], y0, y1)
        r["grid_rows_px"] = grid
        r["tpr_fit_max_residual"] = round(res, 5)
        r["fpr_per_px"] = round(1 / (r["axis_box"][1] - r["axis_box"][0]), 7)
        result[k] = r

    # 그림 2: x 눈금(0 ~ 30) · y 눈금 표시를 축 밖의 짧은 검은 줄로 찾고, x 눈금 0 ~ 28 자리마다
    # 표지 색 픽셀(± 20 픽셀 열)의 세로 가운데값을 그 날의 값으로 읽는다(표지가 점선보다 굵어 가운데값이 표지에 앉는다).
    fig2_yticks = {"fig2a": [0, 100, 200, 300, 400, 500, 600], "fig2b": [141.3, 141.4, 141.5, 141.6, 141.7]}
    colors = {
        "G_train": lambda c: abs(c[0] - 31) < 30 and abs(c[1] - 119) < 30 and abs(c[2] - 180) < 30,
        "G_test": lambda c: abs(c[0] - 255) < 20 and abs(c[1] - 127) < 30 and abs(c[2] - 14) < 40,
        "F_train": lambda c: abs(c[0] - 44) < 25 and abs(c[1] - 160) < 30 and abs(c[2] - 44) < 30,
        "F_test": lambda c: abs(c[0] - 214) < 25 and abs(c[1] - 39) < 30 and abs(c[2] - 40) < 30,
    }
    for k in ("fig2a", "fig2b"):
        img = imgs[k]
        px = img.load()
        lft, rgt, top, bot = axis_from_grid(img)
        black = lambda c: sum(c) < 60
        xt = [(g[0] + g[1]) / 2 for g in runs([any(black(px[x, y]) for y in range(bot + 8, bot + 20)) for x in range(img.size[0])])]
        yt = [(g[0] + g[1]) / 2 for g in runs([any(black(px[x, y]) for x in range(lft - 20, lft - 8)) for y in range(img.size[1])])]
        yvals = fig2_yticks[k]
        yt = sorted(yt, reverse=True)  # 아래(작은 값)부터
        ax_, bx_, rx = fit(xt, [5 * i for i in range(len(xt))])
        ay_, by_, ry = fit(yt, yvals[: len(yt)])
        series = {}
        for name, test in colors.items():
            vals = []
            for d in range(0, 29):
                xc = round((d - bx_) / ax_)
                ys = sorted(y for x in range(xc - 20, xc + 21) for y in range(top + 2, bot - 2) if test(px[x, y]))
                vals.append(round(ay_ * ys[len(ys) // 2] + by_, 3) if ys else None)
            series[name] = vals
        result[k] = {"axis_box": [lft, rgt, top, bot], "x_ticks_px": xt, "y_ticks_px": yt,
                     "x_fit_max_residual": round(rx, 4), "y_fit_max_residual": round(ry, 5),
                     "y_per_px": round(abs(ay_), 6), "series": series}

    (HERE / "figures_xu.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    # 노트에 싣는 원문 그림: 막대그림은 그대로, 큰 그림은 1/4 로 줄여서
    for k in ("fig4", "fig5", "fig7"):
        imgs[k].save(HERE / f"paper_{k}.png")
    for k in ("fig2a", "fig2b", "fig3b", "fig6b"):
        im = imgs[k]
        im.resize((im.width // 4, im.height // 4), Image.LANCZOS).save(HERE / f"paper_{k}.png")
    print(json.dumps({k: v for k, v in result.items() if k in BARS}, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
